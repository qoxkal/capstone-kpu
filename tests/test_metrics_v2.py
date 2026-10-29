"""지표 정의: 독립 계산(sklearn·손 계산)과 대조, 비TUM F1에 TUM 행 반영, Brier/NLL 범위, ECE 경계, AP, JSON."""
import json
import unittest

import numpy as np
import v2_fixtures  # noqa: F401  (code/ 경로 설정)

from v2.metrics import average_precision, compute_metrics, ece_top_label


def logits_for(pred, n_cls=9, high=5.0):
    z = np.zeros((len(pred), n_cls))
    z[np.arange(len(pred)), pred] = high
    return z


class Metrics(unittest.TestCase):
    def test_against_sklearn(self):
        from sklearn.metrics import average_precision_score, f1_score, precision_recall_fscore_support
        rng = np.random.default_rng(0)
        y = np.r_[np.arange(9).repeat(20)]
        z = rng.normal(size=(len(y), 9)) + 2 * np.eye(9)[y]
        m = compute_metrics(z, y)
        pred = z.argmax(1)
        p, r, f, _ = precision_recall_fscore_support(y, pred, labels=list(range(9)), zero_division=0)
        self.assertTrue(np.allclose(m["per_class_f1"], f))
        self.assertTrue(np.allclose(m["per_class_precision"], p))
        self.assertAlmostEqual(m["macro_f1"], f1_score(y, pred, average="macro"))
        self.assertAlmostEqual(m["non_tum_macro_f1"], f[:8].mean())
        self.assertAlmostEqual(m["balanced_acc"], r.mean())
        e = np.exp(z - z.max(1, keepdims=True))
        prob = e / e.sum(1, keepdims=True)
        self.assertAlmostEqual(m["tum_ap"], average_precision_score(y == 8, prob[:, 8]))
        self.assertAlmostEqual(m["nll"], -np.log(prob[np.arange(len(y)), y]).mean())

    def test_tum_to_norm_lowers_nontum_f1(self):
        y = np.r_[np.arange(9).repeat(10)]
        good = compute_metrics(logits_for(y), y)
        pred = y.copy()
        pred[y == 8] = 6  # TUM을 모두 NORM으로
        bad = compute_metrics(logits_for(pred), y)
        self.assertLess(bad["non_tum_macro_f1"], good["non_tum_macro_f1"])  # NORM precision 하락이 반영됨
        self.assertEqual(bad["errors"]["tum_to_norm"], 10)
        self.assertEqual(bad["errors"]["nontum_to_tum"], 0)

    def test_brier_nll_ranges(self):
        y = np.r_[np.arange(9).repeat(2)]
        wrong = logits_for((y + 1) % 9, high=50.0)
        m = compute_metrics(wrong, y)
        self.assertGreater(m["brier"], 1.0)
        self.assertLessEqual(m["brier"], 2.0)
        self.assertGreater(m["nll"], 1.0)

    def test_ece_bin_edges(self):
        # confidence가 정확히 1/15인 표본은 첫 구간 [0, 1/15], 조금 큰 표본은 둘째 구간 (1/15, 2/15]
        eps = 1e-6
        p0 = np.full(15, 1 / 15)                       # argmax 0 (정답), conf = 1/15
        p1 = np.full(15, (1 - (1 / 15 + eps)) / 14)
        p1[1] = 1 / 15 + eps                           # argmax 1 (오답), conf = 1/15 + eps
        e = ece_top_label(np.stack([p0, p1]), np.array([0, 0]))
        separate = 0.5 * abs(1 - 1 / 15) + 0.5 * abs(0 - (1 / 15 + eps))
        self.assertAlmostEqual(e, separate, places=6)  # 같은 구간이었다면 약 0.433

    def test_ap_ties_and_no_positive(self):
        from sklearn.metrics import average_precision_score
        pos = np.array([1, 0, 1, 0, 1], bool)
        s = np.array([0.5, 0.5, 0.9, 0.1, 0.5])
        self.assertAlmostEqual(average_precision(pos, s), average_precision_score(pos, s))
        self.assertIsNone(average_precision(np.zeros(3, bool), np.ones(3)))

    def test_missing_class_and_finite_json(self):
        y = np.r_[np.arange(8).repeat(3)]
        with self.assertRaises(ValueError):
            compute_metrics(logits_for(y), y)
        m = compute_metrics(logits_for(y), y, require_all_classes=False)
        self.assertIsNone(m["tum_ap"])
        self.assertEqual(m["undefined"]["tum_ap"], "no_positive")
        json.dumps(m, allow_nan=False)
        with self.assertRaises(ValueError):
            compute_metrics(np.full((2, 9), np.nan), np.array([0, 1]), require_all_classes=False)

    def test_sample_ids(self):
        y = np.r_[np.arange(9)]
        a = compute_metrics(logits_for(y), y, sample_ids=[f"s{i}" for i in range(9)])
        b = compute_metrics(logits_for(y), y, sample_ids=[f"s{i}" for i in reversed(range(9))])
        self.assertNotEqual(a["sample_order_hash"], b["sample_order_hash"])
        with self.assertRaises(ValueError):
            compute_metrics(logits_for(y), y, sample_ids=["x"] * 9)


if __name__ == "__main__":
    unittest.main()
