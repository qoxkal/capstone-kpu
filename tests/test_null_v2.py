"""CPU null test: A ≡ B×1, B ≡ C(원본 복사), 그리고 train(test 미접근) -> evaluate -> 레코드 전이."""
import json
import os
import tempfile
import unittest

import v2_fixtures as F

try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False
needs_torch = unittest.skipUnless(HAVE_TORCH or os.environ.get("REQUIRE_TORCH") == "1", "torch not installed")


@needs_torch
class NullTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from v2 import train
        cls.train = train
        cls.tmp, cls.deliv, cls.man = F.fixture()
        cls.proto = F.fixture_protocol(cls.tmp)
        cls.res = tempfile.mkdtemp(dir=cls.tmp)

    def run_smoke(self, tag, **kw):
        return self.train.main(F.train_args(self.tmp, self.man, self.deliv, self.proto, self.res, smoke_updates=12,
                                            artifacts_root=os.path.join(self.res, tag), **kw))

    def same(self, a, b):
        self.assertEqual(a["model_hash"], b["model_hash"])
        for k in ("items", "aug", "mix", "count"):
            self.assertEqual(a["trace"][k], b["trace"][k], k)
        self.assertEqual(a["st"]["lrs"], b["st"]["lrs"])
        self.assertEqual(a["st"]["best_update"], b["st"]["best_update"])
        self.assertEqual(a["sampler"]["discarded_digest"], b["sampler"]["discarded_digest"])
        self.assertEqual([h["val_select"] for h in a["st"]["history"]], [h["val_select"] for h in b["st"]["history"]])

    def test_A_equals_B_x1(self):
        kw = dict(method="ce", cond="tum_0050", subset="r101", seed=22)
        self.same(self.run_smoke("a1", **kw), self.run_smoke("a2", exposure=1, sample_source="orig", **kw))

    def test_B_equals_C_with_copied_images(self):
        gen_root, gm, gb, _, _ = F.write_copy_generated(self.tmp, self.man, "r101", "tum_0050", 4, name="gencopy_null")
        kw = dict(method="ce", cond="tum_0050", subset="r101", seed=11, exposure=4)
        b = self.run_smoke("b", **kw)
        c = self.run_smoke("c", sample_source="gen", gen_root=gen_root, gen_manifest=gm, gen_binding=gb,
                           fixture_mode=True, **kw)
        self.same(b, c)
        with self.assertRaises((SystemExit, ValueError)):  # 복사 생성본은 fixture_mode 없이는 거부
            self.run_smoke("c2", sample_source="gen", gen_root=gen_root, gen_manifest=gm, gen_binding=gb, **kw)

    def test_mixup_D_changes_only_mixup_stream(self):
        kw = dict(method="ce", cond="tum_0050", subset="r101", seed=44, exposure=2)
        b = self.run_smoke("db", **kw)
        d = self.run_smoke("dd", mixup=True, **kw)
        self.assertEqual(b["trace"]["items"], d["trace"]["items"])
        self.assertEqual(b["trace"]["aug"], d["trace"]["aug"])
        self.assertNotEqual(b["trace"]["mix"], d["trace"]["mix"])
        for oid, n in d["trace"]["count"].items():  # 원본별 label 기여량 = 같은 B의 노출 횟수
            self.assertAlmostEqual(d["trace"]["contrib"][oid], b["trace"]["count"][oid], places=9)

    def test_guards(self):
        kw = dict(cond="tum_0050", subset="r101", seed=11)
        with self.assertRaises(SystemExit):
            self.run_smoke("g1", method="wce", exposure=4, **kw)  # weight basis 명시 필요
        with self.assertRaises((SystemExit, ValueError)):
            self.run_smoke("g2", method="cb", mixup=True, exposure=2, weight_basis="unique", **kw)
        with self.assertRaises(SystemExit):
            self.run_smoke("g3", method="ce", cond="balanced_1000", subset="r101", seed=11, exposure=2)
        with self.assertRaises(SystemExit):  # FIXTURE 결과를 저장소 results/에 쓰지 않음
            self.train.main(F.train_args(self.tmp, self.man, self.deliv, self.proto, os.path.join(F.ROOT, "results"),
                                         method="ce", **kw))

    def test_train_then_evaluate_lifecycle(self):
        from v2 import evaluate
        from v2.results import validate_run
        res = tempfile.mkdtemp(dir=self.tmp)
        art = os.path.join(res, "art")
        rec = self.train.main(F.train_args(self.tmp, self.man, self.deliv, self.proto, res, method="ce",
                                           cond="tum_0050", subset="r101", seed=55, artifacts_root=art))
        self.assertEqual(rec["status"], "trained")
        self.assertEqual(rec["assessments"], [])
        self.assertNotIn("epochs", rec["config"])
        caches = [f for f in os.listdir(os.path.join(self.tmp, "cache")) if f.endswith(".json")]
        test_fp_used = any(json.load(open(os.path.join(self.tmp, "cache", f)))["n"] == 72 for f in caches)
        run_json = os.path.join(res, "hyeona", "ce", rec["run_id"], "run.json")
        lock = os.path.join(res, "lock.json")
        json.dump(dict(record_kind="selection_lock", status="locked", data_version="pm224_v2_p11",
                       protocol_hashes=[], selection_id="fixture"), open(lock, "w"))
        common = ["--run", run_json, "--protocol", self.proto, "--manifests", self.man, "--pool-root", self.deliv,
                  "--cache-root", os.path.join(self.tmp, "cache"), "--artifacts-root", art, "--lock", lock,
                  "--comparisons", os.path.join(F.ROOT, "configs", "comparisons_v2.json"), "--device", "cpu"]
        evaluate.main(common + ["--checkpoint", "last", "--postprocess", "raw"])
        r2 = evaluate.main(common + ["--checkpoint", "best", "--postprocess", "ts"])
        r3 = evaluate.main(common + ["--checkpoint", "last", "--postprocess", "la"])
        self.assertEqual(r3["status"], "evaluated")
        self.assertEqual(len(r3["assessments"]), 3)
        self.assertEqual(validate_run(r3), [])
        ts = [a for a in r2["assessments"] if a["postprocess"] == "ts"][0]
        self.assertGreater(ts["calibration"]["T"], 0)
        with self.assertRaises(ValueError):  # 같은 checkpoint·후처리 두 번 평가 금지
            evaluate.main(common + ["--checkpoint", "last", "--postprocess", "raw"])
        self.assertTrue(os.path.exists(os.path.join(os.path.dirname(run_json), "last_raw.viz.json")))
        self.assertFalse(test_fp_used, "train must not have cached the test split")


if __name__ == "__main__":
    unittest.main()
