"""수집기: schema 1+2 혼합, v2 metadata 보존, 다른 protocol/subset 비짝짓기, 정확한 복사 vs 충돌, audit replicate."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import v2_fixtures as F
import v2_records as R


def run_tool(name, *args):
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    return subprocess.run([sys.executable, os.path.join(F.ROOT, "tools", f"{name}.py"), *args],
                          capture_output=True, text=True, env=env, encoding="utf-8")


class CollectV2(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.res = os.path.join(self.tmp, "results")
        F.copy_legacy_results(self.res)  # 저장소의 legacy 결과만 (실제 v2 run은 빼고)
        r, d = self.collect()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.n_legacy = len(d["runs"])
        self.assertEqual(d["v2"]["runs"], [])
        R.write_evaluated(self.res, R.base_record(), 0.8, 1)
        R.write_evaluated(self.res, R.base_record(k=4), 0.9, 2)
        R.write_evaluated(self.res, R.base_record(protocol="P2-cos"), 0.7, 3)
        R.write_run(self.res, R.base_record(seed=22))  # 평가 대기

    def collect(self):
        out = os.path.join(self.tmp, "runs.json")
        r = run_tool("collect", self.res, out)
        return r, (json.load(open(out, encoding="utf-8")) if r.returncode == 0 else None)

    def test_mixed_schema(self):
        r, d = self.collect()
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertGreater(self.n_legacy, 0)
        self.assertEqual(len(d["runs"]), self.n_legacy)  # v2를 더해도 legacy 수 그대로
        self.assertTrue(all(x["era"] == "legacy" and "result_source" in x for x in d["runs"]))
        v2 = d["v2"]["runs"]
        self.assertEqual(len(v2), 4)
        x = next(r for r in v2 if r["treatment"] == "B_x4")
        for k in ("data_version", "subset_id", "protocol_id", "protocol_hash", "sample_source", "exposure", "run_uid"):
            self.assertIn(k, x)
        self.assertEqual({r["status"] for r in v2}, {"trained", "evaluated"})
        self.assertNotIn("provenance", json.dumps(d))
        v = run_tool("validate", self.res)
        self.assertEqual(v.returncode, 0, v.stdout)

    def test_exact_copy_dedup_and_conflict_fail(self):
        src = next(os.path.join(dp, f) for dp, _, fs in os.walk(os.path.join(self.res, "hyeona")) for f in fs
                   if f == "run.json" and "_B_x4_" in dp)
        dup = os.path.join(self.res, "bomin", "ce", "copy", "run.json")
        os.makedirs(os.path.dirname(dup))
        shutil.copyfile(src, dup)
        r, d = self.collect()
        self.assertEqual(r.returncode, 0)
        self.assertEqual(len(d["v2"]["runs"]), 4)
        rec = json.load(open(dup))
        rec["assessments"][0]["metrics"]["tum_recall"] = 0.1
        json.dump(rec, open(dup, "w"))
        r, _ = self.collect()
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("copy", r.stdout)

    def test_audit_replicate_flag(self):
        R.write_evaluated(self.res, R.base_record(code="c2"), 0.8, 4)
        _, d = self.collect()
        reps = [r for r in d["v2"]["runs"] if r["treatment"] == "A" and r["protocol_id"] == "P2" and r["seed"] == 11]
        self.assertEqual(len(reps), 2)
        self.assertTrue(all(r["audit_replicate"] and not r["counted"] for r in reps))


if __name__ == "__main__":
    unittest.main()
