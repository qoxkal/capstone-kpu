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


    def test_run_name_parser_reads_cutmix_labels(self):
        for name, label in [("balanced_softmax_str_0050_s11_r101_CM_x1_P2-cos-sj-strong_a1b2c3d4e5", "CM_x1"),
                            ("balanced_softmax_str_0050_s22_r101_CMO_x1_P2-cos-sj-strong_a1b2c3d4e5", "CMO_x1"),
                            ("balanced_softmax_tum_0050_s33_r101_CMOadj_x1_P2-cos-sj-strong_a1b2c3d4e5", "CMOadj_x1"),
                            ("ce_adi_0050_s11_r101_A_P2-cos_a1b2c3d4e5", "A")]:
            m = M.RUN_RE.match(name)
            self.assertIsNotNone(m, name)
            self.assertEqual(m["label"], label)
            self.assertTrue(m["protocol"].startswith("P2"))

    def test_load_logits_separates_labels(self):
        import tempfile
        with tempfile.TemporaryDirectory() as root:
            d = os.path.join(root, "balanced_softmax_P2-cos-sj-strong", "logits")
            os.makedirs(d)
            for label, pred in [("A", 1), ("CMO_x1", 2)]:
                z = np.zeros((4, 3))
                z[:, pred] = 1.0
                np.savez(os.path.join(d, f"balanced_softmax_str_0050_s11_r101_{label}_P2-cos-sj-strong_0123456789.npz"),
                         ext_val=z, ext_val__labels=np.array([0, 1, 2, 1]))
            a, _ = M.load_logits(root, "balanced_softmax", "P2-cos-sj-strong", "str_0050")
            b, _ = M.load_logits(root, "balanced_softmax", "P2-cos-sj-strong", "str_0050", "CMO_x1")
            self.assertEqual(list(a[11]), [1, 1, 1, 1])      # 기본은 A만
            self.assertEqual(list(b[11]), [2, 2, 2, 2])      # 라벨을 주면 그 run만


class RefTests(unittest.TestCase):
    def test_refs_are_random_from_the_class_and_independent_of_predictions(self):
        labels = np.array([0, 1, 1, 1, 1, 2] * 5)
        a = M.select_refs(labels, 1, 3, np.random.default_rng([20261112, 1001]))
        b = M.select_refs(labels, 1, 3, np.random.default_rng([20261112, 1001]))
        self.assertEqual(a, b)
        self.assertEqual(len(a), 3)
        self.assertTrue(all(labels[i] == 1 for i in a))
        self.assertEqual(len(M.select_refs(labels, 2, 99, np.random.default_rng(0))), 5)   # 부족하면 있는 만큼


if __name__ == "__main__":
    unittest.main()
