"""같은 클래스 붙이기(CMS, --cutmix --cutmix-source same): 추출, 표시 이름, 학습기 연결."""
import os
import unittest

import numpy as np
import v2_fixtures as F

from v2.augment import sample_cutmix_same
from v2.ids import treatment_label
from v2.rng import numpy_stream

try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False
needs_torch = unittest.skipUnless(HAVE_TORCH or os.environ.get("REQUIRE_TORCH") == "1", "torch not installed")

STAIN = {"method": "hed", "sigma": 0.1, "bias": 0.0, "p": 1.0}


class Draws(unittest.TestCase):
    def test_label(self):
        self.assertEqual(treatment_label("orig", 1, False, True, "same"), "CMS_x1")
        self.assertEqual(treatment_label("orig", 1, False, True, "rare"), "CMO_x1")

    def test_positions_stay_inside_each_class(self):
        sizes = [1000] * 9
        sizes[7] = 50
        labels = np.array([7, 0, 7, 3] * 16)
        pos, fr, st = sample_cutmix_same(numpy_stream(11, "mixup"), labels, sizes, STAIN)
        self.assertEqual(pos.shape, (64,))
        self.assertTrue((pos[labels == 7] < 50).all() and (pos >= 0).all() and (pos < 1000).all())
        self.assertEqual(len(fr), 3)
        self.assertEqual(st[1].shape, (64, 3))
        with self.assertRaises(ValueError):
            sample_cutmix_same(numpy_stream(11, "mixup"), [2], [5, 5, 0, 5, 5, 5, 5, 5, 5])

    def test_fixed_number_of_draws(self):
        g1, g2 = numpy_stream(5, "mixup"), numpy_stream(5, "mixup")
        sample_cutmix_same(g1, [0, 1, 2], [3] * 9, STAIN)
        sample_cutmix_same(g2, [8, 8, 8], [900] * 9, STAIN)
        self.assertEqual(g1.random(), g2.random())


@needs_torch
class Training(unittest.TestCase):
    def test_same_class_paste_on_rotation_condition(self):
        import tempfile
        from test_cutmix_rare_v2 import stain_protocol
        from test_rare_class_v2 import with_rare_orders
        from v2 import train
        from v2.results import validate_run
        tmp, deliv, man = with_rare_orders()
        res = tempfile.mkdtemp(dir=tmp)
        proto = stain_protocol(tmp)
        kw = dict(owner="bomin", method="balanced_softmax", cond="str_0050", subset="r101", seed=11)
        rec = train.main(F.train_args(tmp, man, deliv, proto, res, cutmix=True, cutmix_source="same",
                                      cutmix_prob=0.5, **kw))  # 전체 학습: 기록 검사
        self.assertEqual(rec["status"], "trained")
        self.assertEqual(validate_run(rec), [])
        self.assertEqual(rec["treatment"]["label"], "CMS_x1")
        self.assertEqual(rec["treatment"]["mixup"]["source"], "same_class_plan_items")
        self.assertEqual(rec["treatment"]["loss_params"]["count_basis"], "unique")  # 정답이 안 섞이므로 보정 장수 그대로
        # smoke(기록 없이 trace만 돌려줌): 배치 구성은 기준과 같고 모델은 달라진다
        base = train.main(F.train_args(tmp, man, deliv, proto, res, smoke_updates=12,
                                       artifacts_root=os.path.join(res, "b"), **kw))
        sm = train.main(F.train_args(tmp, man, deliv, proto, res, smoke_updates=12, cutmix=True, cutmix_source="same",
                                     cutmix_prob=0.5, artifacts_root=os.path.join(res, "s"), **kw))
        self.assertEqual(base["trace"]["items"], sm["trace"]["items"])
        self.assertNotEqual(base["model_hash"], sm["model_hash"])
        with self.assertRaises(SystemExit):  # 보정 장수 조정은 rare 전용
            train.main(F.train_args(tmp, man, deliv, proto, res, cutmix=True, cutmix_source="same",
                                    cutmix_bs_counts="effective", **kw))


if __name__ == "__main__":
    unittest.main()
