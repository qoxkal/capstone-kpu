import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code", "hyeona"))
import posthoc_bias as P  # noqa: E402


class Bias(unittest.TestCase):
    def setUp(self):
        # 희소 클래스 7(STR). 정답 7인 4장 중 2장은 점수가 클래스 5보다 1.0 낮고, 클래스 5 정답 4장은 모두 맞다.
        z = np.zeros((8, 9))
        y = np.array([7, 7, 7, 7, 5, 5, 5, 5])
        z[[0, 1], 7] = 2.0
        z[[2, 3], 7], z[[2, 3], 5] = 1.0, 2.0
        z[4:, 5] = 2.0
        self.z, self.y = z, y

    def test_bias_zero_is_plain_argmax(self):
        rec, pre, _ = P.metrics_with_bias(self.z, self.y, 7, 0.0)
        self.assertEqual((rec, pre), (0.5, 1.0))

    def test_bias_raises_recall_and_lowers_precision(self):
        rec, pre, f1 = P.metrics_with_bias(self.z, self.y, 7, 1.5)   # 2장이 더 7로 감 (7 점수 2.5 > 5 점수 2.0)
        self.assertEqual(rec, 1.0)
        self.assertEqual(pre, 1.0)
        rec2, pre2, _ = P.metrics_with_bias(self.z, self.y, 7, 5.0)  # 클래스 5 사진도 7로 가기 시작한다 (점수 5 대 2... 7이 0+5)
        self.assertEqual(rec2, 1.0)
        self.assertLess(pre2, 1.0)

    def test_no_rare_prediction_gives_nan_precision(self):
        z = np.zeros((4, 9))
        z[:, 5] = 1.0
        rec, pre, _ = P.metrics_with_bias(z, np.array([7, 7, 5, 5]), 7, 0.0)
        self.assertEqual(rec, 0.0)
        self.assertTrue(np.isnan(pre))

    def test_end_to_end_reads_labels_separately(self):
        import subprocess
        with tempfile.TemporaryDirectory() as d:
            lg = os.path.join(d, "logits")
            os.makedirs(lg)
            for label, scale in (("A", 2.0), ("CMOadj_x1", 1.0)):
                z = self.z.copy()
                z[:, 7] = np.where(self.y == 7, scale, 0.0)
                np.savez(os.path.join(lg, f"balanced_softmax_str_0050_s11_r101_{label}_P2-cos-sj-strong_0123456789.npz"),
                         ext_val=z, ext_val__labels=self.y)
            out = os.path.join(d, "out")
            r = subprocess.run([sys.executable, os.path.join(os.path.dirname(P.__file__), "posthoc_bias.py"),
                                "--logits", lg, "--out", out, "--seeds", "11"], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("P2-cos-sj-strong+CMOadj_x1", r.stdout)
            self.assertTrue(os.path.exists(os.path.join(out, "posthoc_bias_ext_val.csv")))


if __name__ == "__main__":
    unittest.main()
