"""대시보드: legacy 유지, v2 묶음 표시, checkpoint별 viz 이름, 공개 payload에 비공개 정보 금지, 기존 snapshot build."""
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


class Dashboard(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def build(self, results):
        runs = os.path.join(self.tmp, "runs.json")
        site = os.path.join(self.tmp, "site", "index.html")
        c = run_tool("collect", results, runs)
        self.assertEqual(c.returncode, 0, c.stdout + c.stderr)
        b = run_tool("build_dashboard", runs, site, results)
        return b, site, runs

    def test_existing_snapshot_builds(self):
        b, site, _ = self.build(os.path.join(F.ROOT, "results"))
        self.assertEqual(b.returncode, 0, b.stdout + b.stderr)
        html = open(site, encoding="utf-8").read()
        self.assertIn("baseline v2", html)
        self.assertIn('"era":"legacy"', html.replace(" ", ""))

    def test_rotation_payload_is_public_safe(self):
        """희소 클래스 돌리기 평가가 payload에 들어가고, 해시·경로는 들어가지 않는다."""
        _, site, runs = self.build(os.path.join(F.ROOT, "results"))
        d = json.load(open(runs, encoding="utf-8"))
        self.assertGreater(len(d["rotation"]), 0)
        for r in d["rotation"]:
            self.assertNotIn("ext_val_hash", r)
            self.assertIn(r["cls"], ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"])
        self.assertIn("희소 클래스 돌리기", open(site, encoding="utf-8").read())

    def test_confusion_payload_is_numbers_only(self):
        """혼동행렬(rconf)은 장수와 비율 숫자만 담고, 행마다 합이 100%에 가깝다."""
        _, _, runs = self.build(os.path.join(F.ROOT, "results"))
        d = json.load(open(runs, encoding="utf-8"))
        self.assertGreater(len(d["rconf"]), 0)
        for r in d["rconf"]:
            self.assertEqual(set(r), {"method", "protocol", "cond", "true", "n", "v"})
            self.assertEqual(len(r["v"]), 9)
            self.assertAlmostEqual(sum(r["v"]), 100.0, delta=0.5)

    def test_example_photos_are_ext_val_thumbnails_only(self):
        """헷갈린 사진(rex)은 jpg 썸네일 data URI와 번호·숫자만 담고, 경로·해시는 담지 않는다."""
        _, site, runs = self.build(os.path.join(F.ROOT, "results"))
        d = json.load(open(runs, encoding="utf-8"))
        self.assertGreater(len(d["rex"]), 0)
        for r in d["rex"]:
            self.assertEqual(set(r), {"method", "protocol", "true", "pred", "k", "si", "sw", "ns", "nc", "img"})
            self.assertTrue(r["img"].startswith("data:image/jpeg;base64,"))
            self.assertLess(len(r["img"]), 40000)           # 112px 썸네일 하나는 수십 KB를 넘지 않는다
            self.assertEqual(r["sw"], r["ns"])             # 시드 모두가 틀린 사진만
        html = open(site, encoding="utf-8").read()
        self.assertIn("CC BY 4.0", html)

    def test_reference_photos_are_ext_val_thumbnails_only(self):
        """클래스별 기준 사진(rref)은 번호·클래스·썸네일 data URI만 담는다."""
        _, site, runs = self.build(os.path.join(F.ROOT, "results"))
        d = json.load(open(runs, encoding="utf-8"))
        self.assertEqual(len(d["rref"]), 27)
        for r in d["rref"]:
            self.assertEqual(set(r), {"cls", "k", "si", "img"})
            self.assertTrue(r["img"].startswith("data:image/jpeg;base64,"))
            self.assertLess(len(r["img"]), 40000)

    def test_mixed_build_and_viz_names(self):
        res = os.path.join(self.tmp, "results")
        F.copy_legacy_results(res)  # 저장소의 legacy 결과만 (실제 v2 run은 빼고)
        _, _, runs0 = self.build(res)
        n_legacy = len(json.load(open(runs0, encoding="utf-8"))["runs"])
        path, rec = R.write_evaluated(res, R.base_record(), 0.8, 1)
        from v2.results import write_viz
        v = write_viz(path, rec, rec["assessments"][0])
        vj = json.load(open(v))
        vj.update(xy=[[0, 0]] * len(vj["confusion"]), y=[0] * 9, p=[0] * 9)
        vj["xy"] = [[0, 0]] * 9
        json.dump(vj, open(v, "w"))
        b, site, runs = self.build(res)
        self.assertEqual(b.returncode, 0, b.stdout + b.stderr)
        names = os.listdir(os.path.join(os.path.dirname(site), "viz"))
        self.assertIn(f"hyeona__{rec['run_id']}__last_raw.json", names)
        d = json.load(open(runs, encoding="utf-8"))
        self.assertGreater(n_legacy, 0)
        self.assertEqual(len(d["runs"]), n_legacy)
        self.assertEqual(len(d["v2"]["runs"]), 1)

    def test_private_payload_rejected(self):
        runs = os.path.join(self.tmp, "runs.json")
        json.dump(dict(reference={}, runs=[], v2=dict(runs=[dict(private_artifact=dict(name="x"))])), open(runs, "w"))
        b = run_tool("build_dashboard", runs, os.path.join(self.tmp, "s", "index.html"))
        self.assertNotEqual(b.returncode, 0)
        json.dump(dict(reference={}, runs=[dict(result_source="/local_datasets/u/x")], v2={}), open(runs, "w"))
        b = run_tool("build_dashboard", runs, os.path.join(self.tmp, "s", "index.html"))
        self.assertNotEqual(b.returncode, 0)


if __name__ == "__main__":
    unittest.main()
