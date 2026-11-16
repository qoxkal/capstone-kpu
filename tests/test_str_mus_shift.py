import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "code", "hyeona"))
from str_mus_shift import MUS, STR, shift_stats, summarize  # noqa: E402


def logits(pred, n_cls=9):
    z = np.zeros((len(pred), n_cls)); z[np.arange(len(pred)), pred] = 1
    return z


class ShiftStatsTest(unittest.TestCase):
    def test_counts(self):
        y = np.array([STR] * 4 + [MUS] * 2 + [0] * 2)
        p = np.array([STR, STR, MUS, 0] + [STR, MUS] + [0, 1])
        s = shift_stats(logits(p), y)
        self.assertAlmostEqual(s["str_recall"], 0.5)
        self.assertAlmostEqual(s["str_to_mus"], 0.25)
        self.assertAlmostEqual(s["mus_to_str"], 0.5)
        self.assertAlmostEqual(s["mus_recall"], 0.5)
        self.assertAlmostEqual(s["per_class_recall"][0], 0.5)

    def test_summarize_delta(self):
        def st(v):
            return dict(str_recall=v, mus_recall=v, str_to_mus=1 - v, mus_to_str=1 - v, other_recall=v)
        rows = [dict(method="ce", protocol="P2-cos", rare_class="STR", by_sigma={"0.0": st(0.8), "0.1": st(0.6)}),
                dict(method="ce", protocol="P2-cos", rare_class="STR", by_sigma={"0.0": st(0.6), "0.1": st(0.4)})]
        out = {e["sigma"]: e for e in summarize(rows)}
        self.assertEqual(out[0.1]["n_runs"], 2)
        self.assertAlmostEqual(out[0.1]["str_recall"], 0.5)
        self.assertAlmostEqual(out[0.1]["d_str_recall"], -0.2)
        self.assertAlmostEqual(out[0.0]["d_str_recall"], 0.0)


if __name__ == "__main__":
    unittest.main()
