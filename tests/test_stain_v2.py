"""HED stain jitter (P2-cos-sj-light / -strong): 변환식, 파라미터 스트림, 프로토콜 검사, 학습기 연결."""
import copy
import json
import os
import unittest

import numpy as np
import v2_fixtures as F

from v2.augment import HED_FROM_RGB, RGB_FROM_HED, sample_stain, stain_jitter_np
from v2.config import SJ_HEADS, load_protocol, semantic_hash, validate_protocol
from v2.rng import numpy_stream

try:
    import torch
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False
REQUIRE_TORCH = os.environ.get("REQUIRE_TORCH") == "1"
needs_torch = unittest.skipUnless(HAVE_TORCH or REQUIRE_TORCH, "torch not installed")
try:
    from skimage.color import hed2rgb, rgb2hed
    HAVE_SKIMAGE = True
except ImportError:
    HAVE_SKIMAGE = False

STAIN = {"method": "hed", "sigma": 0.05, "bias": 0.05, "p": 1.0}  # 테스트 전용 값 (실험 값 아님)


def stain_like_image(seed=0, size=16):
    """H·E·D 성분이 모두 양수인 합성 이미지 (실제 H&E처럼 skimage의 0 자르기가 작동하지 않는 범위)."""
    rng = np.random.default_rng(seed)
    hed = rng.uniform(0.01, 0.3, (size, size, 3))
    return np.clip(np.exp((hed * np.log(1e-6)) @ RGB_FROM_HED), 0, 1)


class Formula(unittest.TestCase):
    def test_matrices_inverse(self):
        self.assertTrue(np.allclose(RGB_FROM_HED @ HED_FROM_RGB, np.eye(3)))

    def test_zero_jitter_is_identity(self):
        x = np.random.default_rng(1).uniform(0.01, 0.99, (16, 16, 3))  # 염색처럼 보이지 않는 색도 그대로여야 함
        self.assertLess(np.abs(stain_jitter_np(x, np.ones(3), np.zeros(3)) - x).max(), 1e-9)

    @unittest.skipUnless(HAVE_SKIMAGE, "scikit-image not installed")
    def test_matches_skimage_on_stain_like_images(self):
        x = stain_like_image()
        a, b = np.array([1.04, 0.97, 1.01]), np.array([0.02, -0.01, 0.0])
        self.assertLess(np.abs(stain_jitter_np(x, a, b) - hed2rgb(rgb2hed(x) * a + b)).max(), 1e-9)

    def test_output_range(self):
        x = stain_like_image(2)
        y = stain_jitter_np(x, np.array([1.5, 0.5, 1.5]), np.array([0.3, -0.3, 0.3]))
        self.assertGreaterEqual(y.min(), 0.0)
        self.assertLessEqual(y.max(), 1.0)


class Sampling(unittest.TestCase):
    def test_ranges_and_p0(self):
        on, a, b = sample_stain(np.random.default_rng(0), 200, 0.1, 0.02, 1.0)
        self.assertTrue(on.all())
        self.assertTrue(((a >= 0.9) & (a <= 1.1)).all() and ((b >= -0.02) & (b <= 0.02)).all())
        on, a, b = sample_stain(np.random.default_rng(0), 50, 0.1, 0.02, 0.0)
        self.assertFalse(on.any())
        self.assertTrue((a == 1).all() and (b == 0).all())

    def test_stream_position_does_not_depend_on_p(self):
        g1, g2 = np.random.default_rng(5), np.random.default_rng(5)
        sample_stain(g1, 64, 0.1, 0.05, 0.3)
        sample_stain(g2, 64, 0.1, 0.05, 0.9)
        self.assertEqual(g1.random(), g2.random())

    def test_stain_stream_is_separate(self):
        self.assertNotEqual(numpy_stream(11, "stain").random(), numpy_stream(11, "augment").random())


class Protocols(unittest.TestCase):
    FILES = {"P2-cos-sj-light": ("protocol_p2_cos_sj_light.json", 0.05), "P2-cos-sj-strong": ("protocol_p2_cos_sj_strong.json", 0.10),
             "P2-sj-strong": ("protocol_p2_sj_strong.json", 0.10)}
    BASE = {"P2-cos-sj-light": "protocol_p2_cos.json", "P2-cos-sj-strong": "protocol_p2_cos.json", "P2-sj-strong": "protocol_p2.json"}

    def path(self, name):
        return os.path.join(F.ROOT, "configs", name)

    def test_sj_files_load_and_equal_base_except_stain(self):
        self.assertEqual(set(self.FILES), set(SJ_HEADS))
        for pid, (name, sigma) in self.FILES.items():
            b = F.jload(self.path(self.BASE[pid]))
            s, _ = load_protocol(self.path(name))
            self.assertEqual(s["protocol_id"], pid)
            self.assertEqual(s["model"]["head"], SJ_HEADS[pid][0])
            self.assertEqual((s["augment"]["stain"]["sigma"], s["augment"]["stain"]["bias"], s["augment"]["stain"]["p"]),
                             (sigma, 0.0, 1.0))
            s2 = copy.deepcopy(s)
            del s2["augment"]["stain"]
            s2["protocol_id"] = b["protocol_id"]
            s2["seed_policy"]["streams"] = b["seed_policy"]["streams"]
            self.assertEqual(semantic_hash(s2), semantic_hash(b))  # 설명 말고는 stain만 다름

    def test_light_and_strong_hashes_differ(self):
        h = {load_protocol(self.path(n))[1] for n, _ in self.FILES.values()}
        self.assertEqual(len(h), len(self.FILES))

    def test_rules(self):
        base = F.jload(self.path("protocol_p2_cos.json"))
        bad = copy.deepcopy(base)
        bad["augment"]["stain"] = dict(STAIN)
        with self.assertRaises(ValueError):  # P2-cos에 stain을 넣으면 거부
            validate_protocol(bad)
        sj = F.jload(self.path("protocol_p2_cos_sj_light.json"))
        for k, v in (("sigma", 0), ("sigma", 1.5), ("sigma", None), ("bias", -0.1), ("p", 0), ("p", True),
                     ("method", "macenko")):
            b = copy.deepcopy(sj)
            b["augment"]["stain"][k] = v
            with self.assertRaises(ValueError, msg=f"{k}={v}"):
                validate_protocol(b)
        b = copy.deepcopy(sj)
        del b["augment"]["stain"]
        with self.assertRaises(ValueError):  # sj 프로토콜에 stain이 없으면 거부
            validate_protocol(b)
        b = copy.deepcopy(sj)
        b["seed_policy"]["streams"].remove("stain")
        with self.assertRaises(ValueError):
            validate_protocol(b)
        b = copy.deepcopy(sj)
        b["optimizer"]["lr"] = 0.001  # P2 고정값은 그대로 강제
        with self.assertRaises(ValueError):
            validate_protocol(b)
        b = copy.deepcopy(sj)
        b["model"]["head"] = "linear"  # 분류층도 P2-cos와 같아야 함
        with self.assertRaises(ValueError):
            validate_protocol(b)


def fixture_stain_protocol(tmp, stain=None):
    p = F.jload(F.fixture_protocol(tmp))
    p["protocol_id"] = "FIXTURE-tiny-linear-sj"
    p["augment"]["stain"] = dict(stain or STAIN)
    p["seed_policy"]["streams"] = p["seed_policy"]["streams"] + ["stain"]
    path = os.path.join(tmp, f"protocol_sj_{len(os.listdir(tmp))}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(p, f)
    return path


@needs_torch
class TorchAndTraining(unittest.TestCase):
    def test_torch_matches_numpy(self):
        from v2.augment import apply_stain
        imgs = np.stack([stain_like_image(s) for s in range(4)])
        on, a, b = sample_stain(np.random.default_rng(3), 4, 0.2, 0.05, 0.6)
        on[0] = 1
        x = torch.from_numpy(imgs).permute(0, 3, 1, 2).float()
        y = apply_stain(x, (on, a, b)).permute(0, 2, 3, 1).numpy()
        for i in range(4):
            ref = stain_jitter_np(imgs[i], a[i], b[i]) if on[i] else imgs[i]
            self.assertLess(np.abs(y[i] - ref).max(), 1e-4)
        self.assertTrue(torch.equal(apply_stain(x, (np.zeros(4, np.int64), a, b)), x))

    def test_training_keeps_batches_and_flips_and_resumes(self):
        import tempfile
        from v2 import train
        tmp, deliv, man = F.fixture()
        res = tempfile.mkdtemp(dir=tmp)
        kw = dict(method="ce", cond="tum_0050", subset="r101", seed=33)
        base = train.main(F.train_args(tmp, man, deliv, F.fixture_protocol(tmp), res, smoke_updates=12,
                                       artifacts_root=os.path.join(res, "base"), **kw))
        sj = fixture_stain_protocol(tmp)
        full = train.main(F.train_args(tmp, man, deliv, sj, res, smoke_updates=12,
                                       artifacts_root=os.path.join(res, "full"), **kw))
        # 같은 시드: 배치 구성과 뒤집기·회전은 기준과 같고, stain만 달라 모델이 달라진다
        self.assertEqual(base["trace"]["items"], full["trace"]["items"])
        self.assertEqual(base["trace"]["aug"], full["trace"]["aug"])
        self.assertNotEqual(base["model_hash"], full["model_hash"])
        train.main(F.train_args(tmp, man, deliv, sj, res, smoke_updates=8, artifacts_root=os.path.join(res, "part"), **kw))
        part = train.main(F.train_args(tmp, man, deliv, sj, res, smoke_updates=12, resume=True,
                                       artifacts_root=os.path.join(res, "part"), **kw))
        self.assertEqual(full["model_hash"], part["model_hash"])

    def test_p_zero_equals_baseline(self):
        import tempfile
        from v2 import train
        tmp, deliv, man = F.fixture()
        res = tempfile.mkdtemp(dir=tmp)
        kw = dict(method="ce", cond="tum_0050", subset="r101", seed=22, smoke_updates=8)
        base = train.main(F.train_args(tmp, man, deliv, F.fixture_protocol(tmp), res,
                                       artifacts_root=os.path.join(res, "b"), **kw))
        off = train.main(F.train_args(tmp, man, deliv, fixture_stain_protocol(tmp, dict(STAIN, p=1e-12)), res,
                                      artifacts_root=os.path.join(res, "o"), **kw))
        self.assertEqual(base["model_hash"], off["model_hash"])  # 적용되지 않으면 기준과 비트 단위로 같다


if __name__ == "__main__":
    unittest.main()
