"""CMOadj (--cutmix-bs-counts effective): 희소 클래스 붙이기 + Balanced Softmax 보정 장수를 실제 정답 양으로 바꾼 것.
기대 면적, 보정 장수 식, 표시 이름, 옵션 거부, 학습기 기록."""
import os
import unittest

import numpy as np
import v2_fixtures as F

from v2.augment import cmo_effective_counts, expected_cutmix_paste
from v2.ids import treatment_label

try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False
needs_torch = unittest.skipUnless(HAVE_TORCH or os.environ.get("REQUIRE_TORCH") == "1", "torch not installed")


class Counts(unittest.TestCase):
    def test_expected_paste_is_fixed_and_below_half(self):
        a = expected_cutmix_paste(1.0, 224, draws=20000)
        self.assertEqual(a, expected_cutmix_paste(1.0, 224, draws=20000))  # 고정 시드: 같은 값
        self.assertTrue(0.30 < a < 0.34)  # 경계에서 잘리므로 0.5보다 작다 (20만 번 기준 약 0.319)

    def test_effective_counts_formula(self):
        n = [1000.0] * 9
        n[7] = 50.0  # STR 50장
        out = cmo_effective_counts(n, 7, 0.5, 0.32)
        self.assertAlmostEqual(out.sum(), sum(n))  # 정답 양의 합은 그대로
        self.assertAlmostEqual(out[0], 1000 * (1 - 0.16))
        self.assertAlmostEqual(out[7], 50 * (1 - 0.16) + 8050 * 0.16)
        self.assertTrue(out[7] > out[0])  # 붙인 만큼 희소 클래스 정답이 가장 많아진다
        with self.assertRaises(ValueError):
            cmo_effective_counts(n, 7, 0.0, 0.32)

    def test_label(self):
        self.assertEqual(treatment_label("orig", 1, False, True, "rare", "effective"), "CMOadj_x1")
        self.assertEqual(treatment_label("orig", 1, False, True, "rare"), "CMO_x1")
        self.assertEqual(treatment_label("orig", 1, False, True, "batch"), "CM_x1")


@needs_torch
class Training(unittest.TestCase):
    def test_records_effective_counts(self):
        import tempfile
        from test_cutmix_rare_v2 import stain_protocol
        from test_rare_class_v2 import with_rare_orders
        from v2 import train
        from v2.results import validate_run
        tmp, deliv, man = with_rare_orders()
        res = tempfile.mkdtemp(dir=tmp)
        proto = stain_protocol(tmp)
        kw = dict(owner="bomin", method="balanced_softmax", cond="str_0050", subset="r101", seed=11,
                  cutmix=True, cutmix_source="rare", cutmix_prob=0.5)
        rec = train.main(F.train_args(tmp, man, deliv, proto, res, cutmix_bs_counts="effective", **kw))
        self.assertEqual(rec["status"], "trained")
        self.assertEqual(validate_run(rec), [])
        self.assertEqual(rec["treatment"]["label"], "CMOadj_x1")
        lp = rec["treatment"]["loss_params"]
        self.assertEqual(lp["count_basis"], "cmo_effective")
        want = cmo_effective_counts(lp["unique_counts"], 7, 0.5, expected_cutmix_paste(1.0, F.SIZE))
        np.testing.assert_allclose(lp["class_counts"], want)
        self.assertEqual(rec["treatment"]["mixup"]["bs_counts"], "effective")
        self.assertEqual(rec["exposure"]["cutmix"]["bs_counts"], "effective")
        base = train.main(F.train_args(tmp, man, deliv, proto, res, **kw))  # 기존 CMO는 그대로
        self.assertEqual(base["treatment"]["label"], "CMO_x1")
        self.assertEqual(base["treatment"]["loss_params"]["count_basis"], "unique")
        self.assertNotEqual(base["run_uid"], rec["run_uid"])

    def test_rejects_wrong_combinations(self):
        from test_rare_class_v2 import with_rare_orders
        from v2 import train
        import tempfile
        tmp, deliv, man = with_rare_orders()
        res = tempfile.mkdtemp(dir=tmp)
        proto = F.fixture_protocol(tmp)
        base = dict(method="balanced_softmax", cond="str_0050", subset="r101", seed=22, cutmix_bs_counts="effective")
        for extra in (dict(), dict(cutmix=True), dict(cutmix=True, cutmix_source="rare", method="ce")):
            with self.assertRaises(SystemExit):
                train.main(F.train_args(tmp, man, deliv, proto, res, **(base | extra)))


if __name__ == "__main__":
    unittest.main()
