import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code", "hyeona"))
from str_mus_analysis import COLOR_KEYS, color_features, color_summary  # noqa: E402


class ColorFeatureTest(unittest.TestCase):
    def test_known_colors(self):
        red = np.zeros((1, 4, 4, 3), np.uint8); red[..., 0] = 255
        gray = np.full((1, 4, 4, 3), 128, np.uint8)
        f = color_features(np.concatenate([red, gray]))
        self.assertEqual(f.shape, (2, len(COLOR_KEYS)))
        self.assertTrue(np.allclose(f[0], [1, 0, 0, 1, 1], atol=1e-6))   # 순수 빨강: 채도 1, 밝기 1
        self.assertAlmostEqual(f[1, 3], 0.0, places=6)                    # 회색: 채도 0
        self.assertAlmostEqual(f[1, 0], 128 / 255, places=5)

    def test_summary_separable_vs_random(self):
        rng = np.random.default_rng(0)
        names = ["A", "STR", "MUS"]
        labels = np.array([1] * 60 + [2] * 60 + [0] * 10)
        sep = rng.normal(size=(130, 5)); sep[labels == 1] += 3
        s = color_summary(sep, labels, names)
        self.assertGreater(s["pair"]["color_only_balanced_acc"], 0.9)
        self.assertEqual(s["pair"]["n"], [60, 60])
        rnd = color_summary(rng.normal(size=(130, 5)), labels, names)
        self.assertLess(rnd["pair"]["color_only_balanced_acc"], 0.7)
        self.assertEqual(s["per_class"]["A"]["n"], 10)


if __name__ == "__main__":
    unittest.main()
