"""학습 계약: lr 일정·DRW 경계, 프로토콜 동결, RNG 분리, cosine scale 1회, LDAM margin, AMP skip 감지, resume."""
import json
import os
import unittest

import numpy as np
import v2_fixtures as F

from v2.config import drw_active, load_protocol, lr_factor, validate_protocol

try:
    import torch
    HAVE_TORCH = True
except ImportError:  # CI의 빠른 job은 torch 없이 돈다
    HAVE_TORCH = False
REQUIRE_TORCH = os.environ.get("REQUIRE_TORCH") == "1"
needs_torch = unittest.skipUnless(HAVE_TORCH or REQUIRE_TORCH, "torch not installed")


class Schedule(unittest.TestCase):
    def test_p2_lr_points(self):
        self.assertAlmostEqual(lr_factor(0, 4200, 200), 1 / 200)
        self.assertAlmostEqual(lr_factor(199, 4200, 200), 1.0)
        self.assertAlmostEqual(lr_factor(200, 4200, 200), 1.0)
        self.assertAlmostEqual(lr_factor(4199, 4200, 200), 0.0)
        self.assertLess(lr_factor(2200, 4200, 200), 1.0)
        with self.assertRaises(ValueError):
            lr_factor(4200, 4200, 200)

    def test_drw_boundary(self):
        self.assertFalse(drw_active(3359, 3360))
        self.assertTrue(drw_active(3360, 3360))
        self.assertTrue(drw_active(4199, 3360))

    def test_protocol_files_frozen(self):
        root = F.ROOT
        p, h = load_protocol(os.path.join(root, "configs", "protocol_p2.json"))
        pc, hc = load_protocol(os.path.join(root, "configs", "protocol_p2_cos.json"))
        self.assertNotEqual(h, hc)
        self.assertEqual(pc["model"]["head"], "cosine")
        bad = json.loads(json.dumps(p))
        bad["optimizer"]["lr"] = 0.001
        with self.assertRaises(ValueError):
            validate_protocol(bad)
        bad = json.loads(json.dumps(p))
        bad["description"] = "다른 설명"  # 설명만 바뀌면 의미 해시는 같다
        from v2.config import semantic_hash
        self.assertEqual(semantic_hash(bad), h)

    def test_protocol_hash_frozen_and_weights_outside(self):
        """이미 학습한 P2 run의 protocol_hash와 같아야 한다. 가중치 해시는 configs/verified_weights.json에서만 관리."""
        from v2.config import verified_weight_sha256
        p, h = load_protocol(os.path.join(F.ROOT, "configs", "protocol_p2.json"))
        pc, hc = load_protocol(os.path.join(F.ROOT, "configs", "protocol_p2_cos.json"))
        self.assertEqual(h, "eda76245beca8818dbb7c34e29451292ae7b822d0222cc17cf60838994e57f09")
        self.assertEqual(hc, "3fdb9ef84d366712f23be0d0f8b17041d1f6c5ef53f996d0a25d14ed86a71a6b")
        self.assertIsNone(p["model"]["weights_sha256"])
        self.assertEqual(verified_weight_sha256(p["model"]),
                         "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec")
        self.assertIsNone(verified_weight_sha256(dict(arch="tiny_cnn", pretrained=None)))
        with self.assertRaises(KeyError):
            verified_weight_sha256(dict(arch="resnet50", pretrained="IMAGENET1K_V2"))


@needs_torch
class LossesAndModel(unittest.TestCase):
    def proto(self, head):
        tmp, _, _ = F.fixture()
        return F.jload(F.fixture_protocol(tmp, head=head))

    def test_wce_cb_formulas_and_scale_invariance(self):
        from v2.losses import cb_weights, wce_weights, weighted_ce
        counts = [1000] * 8 + [50]
        w = wce_weights(counts)
        self.assertAlmostEqual(w[8] / w[0], 20.0)
        import importlib.util
        spec = importlib.util.spec_from_file_location("hl", os.path.join(F.CODE, "hyeona", "losses.py"))
        hl = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(hl)
        self.assertTrue(np.allclose(cb_weights(counts, 0.999), hl.get_cb_weights(np.array(counts), beta=0.999).numpy()))
        z, y = torch.randn(32, 9), torch.randint(0, 9, (32,))
        wt = torch.tensor(w, dtype=torch.float32)
        self.assertAlmostEqual(float(weighted_ce(z, y, wt)), float(weighted_ce(z, y, 7.5 * wt)), places=5)
        # 기존 현아 WCE(nn.CrossEntropyLoss(weight)의 mean)과 같은 값
        self.assertAlmostEqual(float(weighted_ce(z, y, wt)), float(torch.nn.CrossEntropyLoss(weight=wt)(z, y)), places=5)

    def test_ce_drw_switch(self):
        from v2.losses import LossAdapter, weighted_ce
        p = self.proto("linear")
        counts = [1000] * 8 + [50]
        L = LossAdapter("ce_drw", p, counts, "linear")
        z, y = torch.randn(16, 9), torch.randint(0, 9, (16,))
        start = p["drw"]["start_update"]
        self.assertAlmostEqual(float(L(z, y, start - 1)), float(torch.nn.functional.cross_entropy(z, y)), places=6)
        self.assertAlmostEqual(float(L(z, y, start)), float(weighted_ce(z, y, L.w)), places=6)

    def test_balanced_softmax_formula_gradient_and_rotation(self):
        from v2.losses import LossAdapter
        for head in ("linear", "cosine"):
            p = self.proto(head)
            for rare in (0, 6, 8):
                counts = [1000] * 9
                counts[rare] = 50
                raw = torch.linspace(-0.3, 0.3, 27).reshape(3, 9).requires_grad_()
                target = torch.tensor([rare, (rare + 1) % 9, (rare + 2) % 9])
                loss = LossAdapter("balanced_softmax", p, counts, head)
                z = raw * (30 if head == "cosine" else 1)
                n = torch.tensor(counts, dtype=torch.float32)
                # Independent probability form: n_y exp(z_y) / sum_j n_j exp(z_j).
                q = n * torch.exp(z)
                want = -(q[torch.arange(3), target] / q.sum(1)).log().mean()
                got = loss(raw, target, 0)
                torch.testing.assert_close(got, want)
                torch.testing.assert_close(torch.autograd.grad(got, raw, retain_graph=True)[0],
                                           torch.autograd.grad(want, raw)[0])
                self.assertEqual(loss.params["class_counts"], counts)

    def test_balanced_softmax_balanced_counts_and_input_contract(self):
        from v2.losses import LossAdapter
        p = self.proto("cosine")
        raw, y = torch.randn(4, 9) * 0.1, torch.tensor([0, 3, 6, 8])
        loss = LossAdapter("balanced_softmax", p, [1000] * 9, "cosine")
        torch.testing.assert_close(loss(raw, y, 0), torch.nn.functional.cross_entropy(raw * 30, y))
        for counts in ([0] + [1000] * 8, [float("nan")] * 9, [1000] * 8):
            with self.assertRaises(ValueError):
                LossAdapter("balanced_softmax", p, counts, "cosine")
        LossAdapter("balanced_softmax", p, [1000] * 9, "cosine", mixup=True)  # 소프트 정답 BS는 CutMix용으로 허용 (tests/test_cutmix_v2.py)

    def test_balanced_softmax_does_not_change_inference(self):
        from v2.losses import LossAdapter
        from v2.model import build_model
        p = self.proto("cosine")
        model, _ = build_model(p, 11)
        raw = model(torch.rand(3, 3, F.SIZE, F.SIZE))
        before = model.effective_logits(raw).detach().clone()
        loss = LossAdapter("balanced_softmax", p, [1000] * 8 + [50], "cosine")
        loss(raw, torch.tensor([0, 6, 8]), 0).backward()
        torch.testing.assert_close(model.effective_logits(raw), before)

    def test_cosine_scale_applied_once(self):
        from v2.losses import LossAdapter
        from v2.model import build_model
        p = self.proto("cosine")
        model, _ = build_model(p, 11)
        x = torch.rand(4, 3, F.SIZE, F.SIZE)
        raw = model(x)
        self.assertLessEqual(float(raw.abs().max()), 1.0 + 1e-5)  # 모델은 raw cosine을 낸다
        self.assertTrue(torch.allclose(model.effective_logits(raw), raw * 30.0))
        y = torch.randint(0, 9, (4,))
        L = LossAdapter("ce", p, [1000] * 8 + [50], "cosine")
        self.assertAlmostEqual(float(L(raw, y, 0)), float(torch.nn.functional.cross_entropy(30 * raw, y)), places=5)
        LD = LossAdapter("ldam_drw", p, [1000] * 8 + [50], "cosine")
        m = torch.tensor(LD.impl.m_list)
        onehot = torch.nn.functional.one_hot(y, 9).bool()
        want = torch.nn.functional.cross_entropy(30 * torch.where(onehot, raw - m[y].unsqueeze(1), raw), y)
        self.assertAlmostEqual(float(LD(raw, y, 0)), float(want), places=5)  # margin 뒤 s를 한 번만
        with self.assertRaises(ValueError):
            LossAdapter("ldam_drw", self.proto("linear"), [1000] * 9, "linear")
        with self.assertRaises(ValueError):
            LossAdapter("wce", p, [1000] * 9, "cosine", mixup=True)

    def test_init_rng_isolated(self):
        from v2.model import build_model
        p = self.proto("linear")
        torch.manual_seed(1)
        _, a = build_model(p, 11)
        torch.manual_seed(999)
        state = torch.random.get_rng_state()
        _, b = build_model(p, 11)
        self.assertEqual(a["initial_state_hash"], b["initial_state_hash"])
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))  # 전역 RNG를 소비하지 않음
        _, c = build_model(p, 22)
        self.assertNotEqual(a["initial_state_hash"], c["initial_state_hash"])

    def test_mixup_mass_and_contribution(self):
        from v2.augment import apply_mixup, sample_mixup
        from v2.rng import numpy_stream
        from v2.sampling import ExposureTrace
        g = numpy_stream(11, "mixup")
        lam, perm = sample_mixup(g, 8, 0.2)
        y = torch.arange(8) % 9
        oh = torch.nn.functional.one_hot(y, 9).float()
        _, soft = apply_mixup(torch.rand(8, 3, 4, 4), oh, lam, perm)
        self.assertTrue(torch.allclose(soft.sum(1), torch.ones(8)))
        self.assertTrue(torch.allclose(soft.sum(0), oh.sum(0)))  # 배치 전체 클래스 질량 보존
        tr = ExposureTrace()
        ids = [f"o{i}" for i in range(8)]
        tr.add(list(range(8)), ids, [np.zeros(8)], lam, perm)
        for i in ids:
            self.assertAlmostEqual(tr.contrib[i], 1.0)  # B의 노출 1회와 같은 label 기여

    def test_amp_skip_detection_mechanism(self):
        """GradScaler가 inf gradient에서 step을 건너뛰면 scale이 줄어든다 (train.py의 skip 판정 근거)."""
        try:
            scaler = torch.amp.GradScaler("cpu", init_scale=1024.0)
        except Exception as e:  # 이 torch 빌드에 CPU GradScaler가 없으면 GPU smoke에서 확인
            self.skipTest(f"CPU GradScaler unavailable: {e}")
        w = torch.nn.Parameter(torch.ones(2))
        opt = torch.optim.SGD([w], lr=0.1)
        before = scaler.get_scale()
        scaler.scale((w * torch.tensor([float("inf"), 1.0])).sum()).backward()
        scaler.step(opt)
        scaler.update()
        self.assertLess(scaler.get_scale(), before)
        self.assertTrue(torch.equal(w.detach(), torch.ones(2)))  # 건너뛴 step은 가중치를 바꾸지 않음


@needs_torch
class Resume(unittest.TestCase):
    def test_balanced_softmax_resume_and_record(self):
        import tempfile
        from v2 import train
        from v2.results import validate_run
        from v2_records import base_record
        tmp, deliv, man = F.fixture()
        proto = F.fixture_protocol(tmp, head="cosine")
        res = tempfile.mkdtemp(dir=tmp)
        kw = dict(method="balanced_softmax", cond="tum_0050", subset="r101", seed=11)
        full = train.main(F.train_args(tmp, man, deliv, proto, res, smoke_updates=12,
                                       artifacts_root=os.path.join(res, "full"), **kw))
        train.main(F.train_args(tmp, man, deliv, proto, res, smoke_updates=8,
                               artifacts_root=os.path.join(res, "part"), **kw))
        part = train.main(F.train_args(tmp, man, deliv, proto, res, smoke_updates=12, resume=True,
                                       artifacts_root=os.path.join(res, "part"), **kw))
        self.assertEqual(full["model_hash"], part["model_hash"])
        rec = base_record(method="balanced_softmax", protocol="P2-cos")
        self.assertEqual(validate_run(rec), [])

    def test_resume_matches_uninterrupted(self):
        import tempfile
        from v2 import train
        tmp, deliv, man = F.fixture()
        proto = F.fixture_protocol(tmp)
        res = tempfile.mkdtemp(dir=tmp)
        kw = dict(method="arce", cond="tum_0050", subset="r101", seed=33)  # r101: 다른 테스트와 같은 캐시 재사용
        full = train.main(F.train_args(tmp, man, deliv, proto, res, smoke_updates=12,
                                       artifacts_root=os.path.join(res, "full"), **kw))
        train.main(F.train_args(tmp, man, deliv, proto, res, smoke_updates=8, artifacts_root=os.path.join(res, "part"), **kw))
        part = train.main(F.train_args(tmp, man, deliv, proto, res, smoke_updates=12, resume=True,
                                       artifacts_root=os.path.join(res, "part"), **kw))
        self.assertEqual(full["model_hash"], part["model_hash"])
        self.assertEqual(full["trace"]["items"], part["trace"]["items"])
        self.assertEqual(full["trace"]["aug"], part["trace"]["aug"])
        self.assertEqual([h["arce"] for h in full["st"]["history"]], [h["arce"] for h in part["st"]["history"]])


if __name__ == "__main__":
    unittest.main()
