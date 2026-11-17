"""CutMix(CM) 증강과 소프트 정답 Balanced Softmax: 사각형·정답 비율, 난수 스트림, 손실 식."""
import os
import unittest

import numpy as np
import v2_fixtures as F

from v2.augment import sample_cutmix
from v2.ids import treatment_label
from v2.rng import numpy_stream

try:
    import torch
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False
needs_torch = unittest.skipUnless(HAVE_TORCH or os.environ.get("REQUIRE_TORCH") == "1", "torch not installed")


class CutMixSampling(unittest.TestCase):
    def test_box_and_lambda(self):
        g = numpy_stream(11, "mixup")
        for _ in range(200):
            lam, perm, (y1, y2, x1, x2) = sample_cutmix(g, 8, 1.0, 224)
            self.assertTrue(0 <= y1 <= y2 <= 224 and 0 <= x1 <= x2 <= 224)
            self.assertAlmostEqual(lam, 1.0 - (y2 - y1) * (x2 - x1) / 224 ** 2, places=12)  # 잘린 뒤 실제 면적
            self.assertTrue(0.0 <= lam <= 1.0)
            self.assertEqual(sorted(perm.tolist()), list(range(8)))

    def test_same_seed_same_draws_and_fixed_stream_use(self):
        a, b = numpy_stream(22, "mixup"), numpy_stream(22, "mixup")
        la, pa, ba = sample_cutmix(a, 8, 1.0)
        lb, pb, bb = sample_cutmix(b, 8, 1.0)
        self.assertEqual((la, ba), (lb, bb))
        self.assertTrue(np.array_equal(pa, pb))
        # 한 번 뽑을 때 소비하는 난수 개수가 lambda에 상관없이 같아야 다음 배치가 흔들리지 않는다
        for alpha in (0.2, 1.0, 5.0):
            g1, g2 = numpy_stream(33, "mixup"), numpy_stream(33, "mixup")
            sample_cutmix(g1, 8, alpha)
            g2.beta(alpha, alpha); g2.permutation(8); g2.integers(0, 224); g2.integers(0, 224)
            self.assertEqual(g1.random(), g2.random())

    def test_label(self):
        self.assertEqual(treatment_label("orig", 1, False, True), "CM_x1")
        self.assertEqual(treatment_label("orig", 1, True), "D_x1")
        self.assertEqual(treatment_label("orig", 1, False), "A")


@needs_torch
class CutMixApplyAndLoss(unittest.TestCase):
    def proto(self, head="cosine"):
        tmp, _, _ = F.fixture()
        return F.jload(F.fixture_protocol(tmp, head=head))

    def test_apply_pastes_region_and_mixes_labels(self):
        from v2.augment import apply_cutmix
        x = torch.arange(4, dtype=torch.float32).view(4, 1, 1, 1).expand(4, 3, 8, 8).contiguous()
        y = torch.tensor([0, 1, 2, 3])
        oh = torch.nn.functional.one_hot(y, 9).float()
        perm = np.array([1, 2, 3, 0])
        box = (2, 6, 1, 5)
        lam = 1.0 - 16 / 64
        out, soft = apply_cutmix(x, oh, lam, perm, box)
        self.assertTrue(torch.equal(out[0, :, 2:6, 1:5], x[1, :, 2:6, 1:5]))   # 사각형 안은 짝 사진
        self.assertTrue(torch.equal(out[0, :, :2], x[0, :, :2]))              # 밖은 그대로
        torch.testing.assert_close(soft.sum(1), torch.ones(4))
        torch.testing.assert_close(soft[0, 0], torch.tensor(lam, dtype=torch.float32))
        torch.testing.assert_close(soft[0, 1], torch.tensor(1 - lam, dtype=torch.float32))
        self.assertFalse(torch.equal(out, x))
        self.assertTrue(torch.equal(x[0, 0], torch.zeros(8, 8)))             # 입력 원본은 바뀌지 않음

    def test_soft_balanced_softmax_formula(self):
        from v2.losses import LossAdapter
        p = self.proto()
        counts = [1000] * 9
        counts[6] = 50
        raw = torch.linspace(-0.3, 0.3, 27).reshape(3, 9)
        y = torch.tensor([6, 1, 2])
        loss = LossAdapter("balanced_softmax", p, counts, "cosine", mixup=True)
        hard = LossAdapter("balanced_softmax", p, counts, "cosine")
        oh = torch.nn.functional.one_hot(y, 9).float()
        torch.testing.assert_close(loss(raw, y, 0, soft_target=oh), hard(raw, y, 0))   # 정답이 하나면 기존 BS와 같음
        soft = 0.7 * oh + 0.3 * oh[[1, 2, 0]]
        z = raw * 30 + torch.tensor(counts, dtype=torch.float32).log()
        want = -(soft * torch.log_softmax(z, 1)).sum(1).mean()
        torch.testing.assert_close(loss(raw, y, 0, soft_target=soft), want)
        with self.assertRaises(ValueError):
            LossAdapter("wce", p, counts, "cosine", mixup=True)

    def test_soft_ce_unchanged(self):
        from v2.losses import LossAdapter
        p = self.proto()
        raw, y = torch.randn(4, 9) * 0.1, torch.tensor([0, 3, 6, 8])
        oh = torch.nn.functional.one_hot(y, 9).float()
        soft = 0.6 * oh + 0.4 * oh[[1, 2, 3, 0]]
        loss = LossAdapter("ce", p, [1000] * 9, "cosine", mixup=True)
        want = -(soft * torch.log_softmax(raw * 30, 1)).sum(1).mean()
        torch.testing.assert_close(loss(raw, y, 0, soft_target=soft), want)


if __name__ == "__main__":
    unittest.main()
