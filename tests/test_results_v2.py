"""schema 2 저장: epochs 없이 저장, schema 1 호출 유지, run_uid 규칙, 중복·충돌·덮어쓰기, NaN, 상태 전이."""
import copy
import json
import os
import shutil
import tempfile
import unittest

import numpy as np
import v2_fixtures as F
import v2_records as R

from save_run import save_run
from v2.results import add_assessment, validate_run, write_run


class ResultsV2(unittest.TestCase):
    def test_balanced_softmax_registration_and_label(self):
        from v2.ids import METHODS
        import importlib.util
        spec = importlib.util.spec_from_file_location("bs_collect", os.path.join(F.ROOT, "tools", "collect.py"))
        collector = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(collector)
        self.assertIn("balanced_softmax", METHODS)
        self.assertEqual(collector.method_label("balanced_softmax", 0, 0), "Balanced Softmax")
        rec = R.base_record(method="balanced_softmax", protocol="P2-cos")
        self.assertEqual(validate_run(rec), [])

    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_schema2_without_epochs_via_save_run(self):
        rec = R.base_record()
        d = save_run(self.tmp, schema=2, record=copy.deepcopy(rec))
        saved = json.load(open(os.path.join(d, "run.json")))
        self.assertEqual(saved["status"], "trained")
        self.assertNotIn("epochs", saved["config"])
        self.assertEqual(validate_run(saved), [])
        with self.assertRaises(ValueError):  # test 지표를 writer에 넣는 길은 없다
            save_run(self.tmp, schema=2, record=rec, test_logits=np.zeros((2, 9)))

    def test_schema1_call_unchanged(self):
        y = np.arange(9).repeat(3)
        z = np.eye(9)[y] * 3
        d = save_run("x" and self.tmp, "hyeona", "ce", "tum_0050", 11,
                     dict(opt="adamw", lr=3e-4, wd=1e-4, sched="cosine_warmup", aug="flip_rot", batch_size=64,
                          epochs=30, ckpt_rule="best_val_macro_f1"), z, y)
        r = json.load(open(os.path.join(d, "run.json")))
        self.assertEqual(r["schema"], 1)
        self.assertEqual(r["run_id"], "ce_tum_0050_s11")
        with self.assertRaises(ValueError):  # schema 1은 여전히 epochs(또는 REQUIRED)를 요구
            save_run(self.tmp, "hyeona", "ce", "tum_0050", 12, dict(opt="adamw"), z, y)

    def test_uid_changes_with_semantics_not_owner(self):
        a = R.base_record()
        self.assertNotEqual(a["run_uid"], R.base_record(seed=22)["run_uid"])
        self.assertNotEqual(a["run_uid"], R.base_record(k=2)["run_uid"])
        self.assertNotEqual(a["run_uid"], R.base_record(subset="r102")["run_uid"])
        self.assertNotEqual(a["run_uid"], R.base_record(protocol="P2-cos")["run_uid"])
        self.assertEqual(a["run_uid"], R.base_record(owner="bomin")["run_uid"])
        c = R.base_record(code="c2")
        self.assertNotEqual(a["run_uid"], c["run_uid"])
        self.assertEqual(a["experiment_key"], c["experiment_key"])  # 코드만 다르면 audit replicate
        self.assertEqual(R.base_record(cond="balanced_1000", subset="r101")["run_uid"],
                         R.base_record(cond="balanced_1000", subset="r105")["run_uid"])  # pool1000 공통 참조선

    def test_duplicate_conflict_and_overwrite_rules(self):
        rec = R.base_record()
        p = write_run(self.tmp, copy.deepcopy(rec))
        write_run(self.tmp, copy.deepcopy(rec))  # 완전히 같은 내용은 통과
        changed = copy.deepcopy(rec)
        changed["validation"]["history"][0]["val_select"]["tum_f1"] = 0.1
        with self.assertRaises(ValueError):
            write_run(self.tmp, changed)  # 같은 run, 다른 내용 -> --resume 없이는 실패
        z, y = R.test_logits(0.8, 1)
        from v2.metrics import compute_metrics
        m = compute_metrics(z, y, sample_ids=[str(i) for i in range(len(y))])
        a = dict(checkpoint="last", postprocess="raw", split="test", eval_manifest_hash="4" * 64,
                 sample_order_hash=m["sample_order_hash"], metrics=m, calibration=None, lock={}, private_artifact=None,
                 created="t")
        add_assessment(p, a)
        with self.assertRaises(ValueError):
            add_assessment(p, a)
        with self.assertRaises(ValueError):
            write_run(self.tmp, copy.deepcopy(rec), resume=True)  # evaluated는 덮어쓰지 않음

    def test_invalid_records(self):
        rec = R.base_record()
        rec["validation"]["history"][0]["val_select"]["tum_f1"] = float("nan")
        self.assertTrue(validate_run(rec))
        rec = R.base_record()
        rec["config"]["epochs"] = 30
        self.assertTrue(any("epochs" in e for e in validate_run(rec)))
        rec = R.base_record()
        rec["seed"] = 99  # 정체성 필드를 바꾸고 run_uid를 안 바꿈
        self.assertTrue(any("run_uid" in e for e in validate_run(rec)))
        rec = R.base_record()
        rec["provenance"]["pool_root"] = "/local_datasets/someone/x"
        self.assertTrue(any("absolute" in e for e in validate_run(rec)))

    def test_validate_tool_accepts_trained_only_and_rejects_nan(self):
        vt = F.load_tool("validate")
        root = os.path.join(self.tmp, "results")
        write_run(root, R.base_record())
        vt.errors.clear()
        vt.main(root)  # 통과하면 SystemExit 없음
        bad = os.path.join(root, "hyeona", "ce", "x", "run.json")
        os.makedirs(os.path.dirname(bad))
        open(bad, "w").write('{"schema": 2, "x": NaN}')
        vt.errors.clear()
        with self.assertRaises(SystemExit):
            vt.main(root)

    def test_validate_tool_checks_pretrained_weights(self):
        vt = F.load_tool("validate")
        good = R.base_record(seed=31)
        good["config"]["pretrained"] = True
        good["provenance"]["weights_sha256"] = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
        root = os.path.join(self.tmp, "w_ok")
        write_run(root, good)
        vt.errors.clear()
        vt.main(root)
        bad = R.base_record(seed=32)
        bad["config"]["pretrained"] = True
        bad["provenance"]["weights_sha256"] = "0" * 64
        root = os.path.join(self.tmp, "w_bad")
        write_run(root, bad)
        vt.errors.clear()
        with self.assertRaises(SystemExit):
            vt.main(root)
        self.assertTrue(any("verified_weights" in e for e in vt.errors))


if __name__ == "__main__":
    unittest.main()
