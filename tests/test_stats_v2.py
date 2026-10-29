"""통계: 쌍 유지 bootstrap, Holm 단조성, 비열등성 방향, 퇴화 입력, 가족 축소 금지, 비교 명세 짝짓기, McNemar ID 정렬."""
import json
import os
import shutil
import tempfile
import unittest

import numpy as np
import v2_fixtures as F
import v2_records as R

from v2 import stats as S

stats_tool = F.load_tool("stats_v2")
COMP = os.path.join(F.ROOT, "configs", "comparisons_v2.json")


class PureStats(unittest.TestCase):
    def test_bootstrap_resamples_pairs(self):
        d = np.array([0.01, 0.02, 0.03, -0.01, 0.0])
        lo, hi = S.bootstrap_ci(d, 2000, 7)
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(7)))
        idx = rng.integers(0, 5, size=(2000, 5))
        means = d[idx].mean(1)
        self.assertAlmostEqual(lo, float(np.quantile(means, 0.025)))
        self.assertAlmostEqual(hi, float(np.quantile(means, 0.975)))

    def test_holm(self):
        adj = S.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005})
        self.assertAlmostEqual(adj["d"], 0.02)
        self.assertAlmostEqual(adj["a"], 0.03)
        self.assertAlmostEqual(adj["c"], 0.06)
        self.assertAlmostEqual(adj["b"], 0.06)  # 단조: 뒤 순위가 앞보다 작아지지 않음
        self.assertEqual(S.holm({"a": 0.01, "b": None}), {"a": None, "b": None})  # 가족 축소 금지

    def test_noninferiority_direction(self):
        rng = np.random.default_rng(0)
        near = -0.003 + rng.normal(0, 0.002, 10)
        far = -0.03 + rng.normal(0, 0.002, 10)
        a = S.metric_stats(near, "noninferiority", 0.01, 2000, 1)
        b = S.metric_stats(far, "noninferiority", 0.01, 2000, 1)
        self.assertLess(a["p"], 0.05)
        self.assertGreater(b["p"], 0.5)
        sup = S.metric_stats(near, "superiority", 0.0, 2000, 1)
        self.assertGreater(sup["p"], 0.5)

    def test_degenerate_inputs(self):
        z = S.metric_stats(np.zeros(10), "superiority", 0.0, 100, 1)
        self.assertEqual((z["p"], z["p_status"]), (1.0, "zero_difference"))
        c = S.metric_stats(np.full(10, 0.02), "superiority", 0.0, 100, 1)
        self.assertEqual(c["p_status"], "degenerate_zero_variance")
        self.assertIsNone(c["p"])
        one = S.metric_stats(np.array([0.1]), "superiority", 0.0, 100, 1)
        self.assertEqual(one["p_status"], "insufficient_n")
        self.assertEqual(S.decide("superiority", {"m": c}, None, 0.05, {}), "pending")

    def test_iut_claim(self):
        ms = {"a": dict(p=0.01), "b": dict(p=0.2)}
        self.assertEqual(S.claim_p("noninferiority", ms), 0.2)


class Registry(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.res = os.path.join(self.tmp, "results")
        self.art = os.path.join(self.tmp, "art")
        seeds = json.load(open(COMP, encoding="utf-8"))["seeds"]["confirmatory"]
        for i, s in enumerate(seeds):
            R.write_evaluated(self.res, R.base_record(seed=s), 0.70 + 0.005 * (i % 3), 100 + s, self.art)
            R.write_evaluated(self.res, R.base_record(seed=s, k=4), 0.80 + 0.005 * (i % 2), 200 + s, self.art)
            R.write_evaluated(self.res, R.base_record(seed=s, k=4, source="gen"), 0.85 + 0.01 * (i % 2), 300 + s, self.art)
            R.write_evaluated(self.res, R.base_record(seed=s, cond="balanced_1000"), 0.86, 400 + s, self.art)
        lock = dict(schema=2, record_kind="selection_lock", status="locked", selected=dict(exposure=4))
        self.klock = os.path.join(self.tmp, "k.json")
        json.dump(lock, open(self.klock, "w"))

    def run_stats(self, **kw):
        out = os.path.join(self.tmp, "an")
        args = ["--comparisons", COMP, "--results", self.res, "--k-star-lock", self.klock, "--out", out]
        if kw.get("art"):
            args += ["--artifacts-root", self.art]
        return stats_tool.main(args)

    def test_family_pairs_and_pending(self):
        an = self.run_stats(art=True)
        fam = {c["id"]: c for c in an["family"]}
        self.assertEqual(fam["J3"]["status"], "complete")
        self.assertEqual(fam["J3"]["n_pairs"], 10)
        self.assertGreater(fam["J3"]["metrics"]["tum_f1"]["mean"], 0)
        self.assertEqual(fam["J2"]["status"], "complete")
        self.assertIn("mcnemar_tum", fam["J2"])
        self.assertEqual(fam["J4"]["status"], "pending")  # final 잠금이 없으면 가족 전체가 pending
        self.assertEqual(an["family_status"], "pending")
        self.assertTrue(all(c["holm_p"] is None for c in an["family"]))
        self.assertTrue(os.path.exists(os.path.join(self.tmp, "an.md")))

    def test_different_protocol_not_paired(self):
        for f in os.listdir(os.path.join(self.res, "hyeona", "ce")):
            if "_C_x4_" in f and "_s11_" in f:
                shutil.rmtree(os.path.join(self.res, "hyeona", "ce", f))
        R.write_evaluated(self.res, R.base_record(seed=11, k=4, source="gen", protocol="P2-cos"), 0.9, 999, self.art)
        an = self.run_stats()
        j3 = next(c for c in an["family"] if c["id"] == "J3")
        self.assertEqual(j3["status"], "pending")  # P2-cos run은 P2 B와 짝지어지지 않음
        self.assertTrue(any(p["seed"] == 11 for p in j3["problems"]))

    def test_mcnemar_aligns_by_sample_id(self):
        an = self.run_stats(art=True)
        base = {m["seed"]: m for m in next(c for c in an["family"] if c["id"] == "J2")["mcnemar_tum"]}
        # 한 run의 예측 순서를 섞어 저장해도 결과가 같아야 한다
        rec_dir = next(os.path.join(self.art, d) for d in os.listdir(self.art) if "_B_x4_" in d and "_s11_" in d)
        p = os.path.join(rec_dir, "eval_last_raw.npz")
        z = dict(np.load(p))
        perm = np.random.default_rng(3).permutation(len(z["labels"]))
        np.savez(p, **{k: v[perm] for k, v in z.items()})
        from v2.ids import sha256_file
        run_path = next(os.path.join(dp, "run.json") for dp, _, fs in os.walk(self.res) if os.path.basename(rec_dir) in dp)
        rec = json.load(open(run_path))
        rec["assessments"][0]["private_artifact"]["sha256"] = sha256_file(p)
        json.dump(rec, open(run_path, "w"))
        an2 = self.run_stats(art=True)
        again = {m["seed"]: m for m in next(c for c in an2["family"] if c["id"] == "J2")["mcnemar_tum"]}
        self.assertEqual(base[11], again[11])


if __name__ == "__main__":
    unittest.main()
