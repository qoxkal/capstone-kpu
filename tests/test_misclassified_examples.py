import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code", "hyeona"))
import misclassified_examples as M  # noqa: E402


class SelectExamples(unittest.TestCase):
    def setUp(self):
        self.labels = np.array([7, 7, 7, 7, 5, 5, 7, 7])
        self.preds = {11: np.array([5, 5, 5, 7, 5, 5, 5, 7]), 22: np.array([5, 5, 7, 7, 5, 5, 5, 7]),
                      33: np.array([5, 5, 5, 7, 5, 5, 5, 5])}

    def test_only_true_class_wrong_in_all_seeds(self):
        pick, n_cand, wrong = M.select_examples(self.labels, self.preds, 7, 5, 10, np.random.default_rng(1))
        self.assertEqual(pick, [0, 1, 6])          # 시드 3개 모두 5로 틀린 7번 클래스 사진만
        self.assertEqual((n_cand, wrong), (3, [3, 3, 3]))

    def test_fixed_seed_is_reproducible_and_limits_n(self):
        a = M.select_examples(self.labels, self.preds, 7, 5, 2, np.random.default_rng([20261112, 7, 5]))
        b = M.select_examples(self.labels, self.preds, 7, 5, 2, np.random.default_rng([20261112, 7, 5]))
        self.assertEqual(a, b)
        self.assertEqual(len(a[0]), 2)

    def test_run_name_parser(self):
        m = M.RUN_RE.match("balanced_softmax_str_0050_s11_r101_A_P2-cos-sj-strong_a1b2c3d4e5")
        self.assertEqual((m["method"], m["cond"], m["seed"], m["protocol"]), ("balanced_softmax", "str_0050", "11", "P2-cos-sj-strong"))


if __name__ == "__main__":
    unittest.main()
