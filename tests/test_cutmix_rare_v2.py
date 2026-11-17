"""희소 클래스 붙이기(CMO 방식, --cutmix --cutmix-source rare)와 --cutmix-prob: 추출, 표시 이름, 학습기 연결, 이어 학습,
평가 도구의 run_id 읽기."""
import os
import sys
import unittest

import numpy as np
import v2_fixtures as F

from v2.augment import sample_cutmix, sample_cutmix_rare
from v2.ids import treatment_label
from v2.rng import numpy_stream

try:
    import torch
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False
needs_torch = unittest.skipUnless(HAVE_TORCH or os.environ.get("REQUIRE_TORCH") == "1", "torch not installed")

STAIN = {"method": "hed", "sigma": 0.1, "bias": 0.0, "p": 1.0}


class Draws(unittest.TestCase):
    def test_label(self):
        self.assertEqual(treatment_label("orig", 1, False, True, "rare"), "CMO_x1")
        self.assertEqual(treatment_label("orig", 1, False, True, "batch"), "CM_x1")
        self.assertEqual(treatment_label("orig", 1, False, True), "CM_x1")

    def test_rare_draw_ranges(self):
        src, fr, st = sample_cutmix_rare(numpy_stream(11, "mixup"), 64, 50, STAIN)
        self.assertTrue(((src >= 0) & (src < 50)).all())
        self.assertEqual(len(fr), 3)
        self.assertEqual(st[1].shape, (64, 3))
        self.assertIsNone(sample_cutmix_rare(numpy_stream(11, "mixup"), 8, 5, None)[2])
        with self.assertRaises(ValueError):
            sample_cutmix_rare(numpy_stream(11, "mixup"), 8, 0)

    def test_fixed_number_of_draws(self):
        # 다음 배치가 흔들리지 않게, 뽑는 난수 개수는 값과 상관없이 같다
        g1, g2 = numpy_stream(5, "mixup"), numpy_stream(5, "mixup")
        sample_cutmix(g1, 8, 1.0); sample_cutmix_rare(g1, 8, 3, STAIN)
        sample_cutmix(g2, 8, 1.0); sample_cutmix_rare(g2, 8, 40, STAIN)
        self.assertEqual(g1.random(), g2.random())


class Tools(unittest.TestCase):
    def test_confusion_reads_cutmix_run_ids(self):
        sys.path.insert(0, os.path.join(F.ROOT, "code", "bomin", "ext_val"))
        from confusion import parse_run_id
        d = parse_run_id("balanced_softmax_str_0050_s11_r101_CMO_x1_P2-cos-sj-strong_a1b2c3d4e5")
        self.assertEqual((d["method"], d["cond"], d["label"], d["protocol"]),
                         ("balanced_softmax", "str_0050", "CMO_x1", "P2-cos-sj-strong"))
        self.assertEqual(parse_run_id("ce_tum_0050_s22_r101_A_P2-cos_0123456789")["label"], "A")


def stain_protocol(tmp, head="cosine"):
    import json
    q = F.jload(F.fixture_protocol(tmp, head=head))
    q["protocol_id"] = f"FIXTURE-tiny-{head}-sj"
    q["augment"]["stain"] = dict(STAIN)
    q["seed_policy"]["streams"] = q["seed_policy"]["streams"] + ["stain"]
    path = os.path.join(tmp, f"protocol_sj_{len(os.listdir(tmp))}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(q, f)
    return path


@needs_torch
class PasteAndTraining(unittest.TestCase):
    def test_paste_box(self):
        from v2.augment import paste_box
        x = torch.zeros(2, 3, 8, 8)
        src = torch.ones(2, 3, 8, 8)
        oh, soh = torch.eye(9)[[0, 1]], torch.eye(9)[[5, 5]]
        out, s = paste_box(x, oh, 0.75, (2, 6, 0, 4), src, soh)
        self.assertEqual(float(out.sum()), 2 * 3 * 16)
        torch.testing.assert_close(s[0], 0.75 * oh[0] + 0.25 * soh[0])
        self.assertEqual(float(x.sum()), 0.0)

    def test_rare_paste_on_rotation_condition(self):
        import tempfile
        from test_rare_class_v2 import with_rare_orders
        from v2 import train
        from v2.results import validate_run
        tmp, deliv, man = with_rare_orders()
        res = tempfile.mkdtemp(dir=tmp)
        proto = stain_protocol(tmp)
        rec = train.main(F.train_args(tmp, man, deliv, proto, res, owner="bomin", method="balanced_softmax",
                                      cond="str_0050", subset="r101", seed=11, cutmix=True, cutmix_source="rare"))
        self.assertEqual(rec["status"], "trained")
        self.assertEqual(validate_run(rec), [])
        self.assertEqual(rec["treatment"]["label"], "CMO_x1")
        self.assertEqual(rec["treatment"]["mixup"]["source"], "rare_class_originals")
        self.assertEqual(rec["exposure"]["cutmix"]["applied_batches"], rec["protocol"]["attempted_steps"])
        with self.assertRaises(SystemExit):  # --cutmix 없이 source/prob만 주면 거부
            train.main(F.train_args(tmp, man, deliv, proto, res, method="balanced_softmax", cond="str_0050",
                                    subset="r101", seed=22, cutmix_source="rare"))

    def test_prob_keeps_batches_and_resumes(self):
        import tempfile
        from v2 import train
        tmp, deliv, man = F.fixture()
        res = tempfile.mkdtemp(dir=tmp)
        proto = stain_protocol(tmp)
        kw = dict(method="ce", cond="tum_0050", subset="r101", seed=33)
        base = train.main(F.train_args(tmp, man, deliv, proto, res, smoke_updates=12,
                                       artifacts_root=os.path.join(res, "b"), **kw))
        full = train.main(F.train_args(tmp, man, deliv, proto, res, smoke_updates=12, cutmix=True, cutmix_source="rare",
                                       cutmix_prob=0.5, artifacts_root=os.path.join(res, "f"), **kw))
        self.assertEqual(base["trace"]["items"], full["trace"]["items"])  # 배치 구성·뒤집기·회전은 기준과 같다
        self.assertEqual(base["trace"]["aug"], full["trace"]["aug"])
        self.assertNotEqual(base["model_hash"], full["model_hash"])
        train.main(F.train_args(tmp, man, deliv, proto, res, smoke_updates=8, cutmix=True, cutmix_source="rare",
                                cutmix_prob=0.5, artifacts_root=os.path.join(res, "p"), **kw))
        part = train.main(F.train_args(tmp, man, deliv, proto, res, smoke_updates=12, resume=True, cutmix=True,
                                       cutmix_source="rare", cutmix_prob=0.5, artifacts_root=os.path.join(res, "p"), **kw))
        self.assertEqual(full["model_hash"], part["model_hash"])
        self.assertEqual(full["trace"]["mix"], part["trace"]["mix"])


if __name__ == "__main__":
    unittest.main()
