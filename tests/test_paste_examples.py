import os
import sys
import tempfile
import unittest

import numpy as np
import v2_fixtures as F

sys.path.insert(0, os.path.join(F.ROOT, "code", "hyeona"))
import paste_examples as P  # noqa: E402

try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False
needs_torch = unittest.skipUnless(HAVE_TORCH or os.environ.get("REQUIRE_TORCH") == "1", "torch not installed")


class Helpers(unittest.TestCase):
    def test_empty_fraction(self):
        white = np.full((4, 4, 3), 250, dtype=np.uint8)
        dark = np.full((4, 4, 3), 40, dtype=np.uint8)
        half = np.concatenate([white[:2], dark[:2]], axis=0)
        self.assertEqual(P.empty_fraction(white, 0.85), 1.0)
        self.assertEqual(P.empty_fraction(dark, 0.85), 0.0)
        self.assertEqual(P.empty_fraction(half, 0.85), 0.5)
        self.assertTrue(np.isnan(P.empty_fraction(np.zeros((0, 4, 3), dtype=np.uint8), 0.85)))


@needs_torch
class Replay(unittest.TestCase):
    def test_script_runs_and_writes_outputs(self):
        from test_cutmix_rare_v2 import stain_protocol
        from test_rare_class_v2 import with_rare_orders
        tmp, deliv, man = with_rare_orders()
        proto = stain_protocol(tmp)
        out = tempfile.mkdtemp(dir=tmp)
        argv = ["paste_examples.py", "--protocol", proto, "--manifests", man, "--pool-root", deliv,
                "--cache-root", os.path.join(tmp, "cache"), "--cond", "str_0050", "--seed", "11",
                "--cutmix-prob", "0.5", "--updates", "40", "--batches", "1", "--per-batch", "3", "--thumb", "32", "--out", out]
        old = sys.argv
        sys.argv = argv
        try:
            P.main()
        finally:
            sys.argv = old
        names = sorted(os.listdir(out))
        self.assertIn("paste_str_0050_s11_p0.5_1.png", names)
        csvp = os.path.join(out, "paste_stats_str_0050_s11_p0.5.csv")
        self.assertTrue(os.path.exists(csvp))
        rows = open(csvp, encoding="utf-8").read().strip().splitlines()[1:]
        self.assertGreater(len(rows), 0)
        n_batches = len({r.split(",")[0] for r in rows})
        self.assertTrue(8 <= n_batches <= 32, n_batches)   # 확률 0.5 -> 40 update 중 대략 절반(고정 시드)


if __name__ == "__main__":
    unittest.main()
