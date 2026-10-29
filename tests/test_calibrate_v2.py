"""보정: tau=0·T=1 항등, T>0 argmax 보존, LA 방향(희소 클래스 올림), 동점 규칙, fitting API에 test 자리 없음."""
import inspect
import unittest

import numpy as np
import v2_fixtures  # noqa: F401

from v2 import calibrate as C


class Calibrate(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(1)
        self.y = np.r_[np.arange(9).repeat(30)]
        self.z = rng.normal(size=(len(self.y), 9)) + 1.5 * np.eye(9)[self.y]
        self.counts = [1000] * 8 + [50]

    def test_identities(self):
        self.assertTrue(np.allclose(C.apply_la(self.z, 0.0, self.counts), self.z))
        self.assertTrue(np.allclose(C.apply_ts(self.z, 1.0), self.z))
        with self.assertRaises(ValueError):
            C.apply_ts(self.z, 0.0)

    def test_ts_preserves_argmax(self):
        for T in (0.05, 0.7, 3.0, 20.0):
            self.assertTrue(np.array_equal(C.apply_ts(self.z, T).argmax(1), self.z.argmax(1)))
        fit = C.fit_temperature(self.z, self.y)
        self.assertGreater(fit["T"], 0)
        g = C.temperature_grid()
        self.assertIn(1.0, g)  # logspace(.05, 20, 201)의 가운데 점이 이미 1이라 합집합은 201개
        self.assertEqual(len(g), len(set(g)))
        self.assertAlmostEqual(min(g), 0.05)
        self.assertAlmostEqual(max(g), 20.0)

    def test_la_raises_rare_class(self):
        z2 = C.apply_la(self.z, 1.0, self.counts)
        d = z2 - self.z
        self.assertTrue(np.all(d[:, 8] > d[:, 0]))  # pi_TUM가 작으므로 -tau log pi가 더 크다

    def test_la_tie_prefers_small_tau(self):
        y = np.arange(9)
        z = np.eye(9) * 100.0  # 어떤 tau에서도 완벽 -> 모두 동점
        fit = C.fit_logit_adjustment(z, y, self.counts)
        self.assertEqual(fit["tau"], 0.0)

    def test_fit_api_has_no_test_inputs(self):
        for fn in (C.fit_logit_adjustment, C.fit_temperature):
            params = list(inspect.signature(fn).parameters)
            self.assertTrue(all("test" not in p for p in params), params)
            self.assertTrue(params[0].startswith("val_cal"))


if __name__ == "__main__":
    unittest.main()
