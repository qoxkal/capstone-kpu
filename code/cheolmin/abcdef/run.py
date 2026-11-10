"""Slurm worker for the registered ABC / DEF comparison. Run from the repo root."""
import argparse
import os
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import torch
import torch.nn.functional as F

from abcdef.report import SEEDS
from v2.augment import apply_fliprot, sample_fliprot
from v2.config import derive_seed, load_protocol, lr_factor, verified_weight_sha256
from v2.data import EvalImages, ImageStore, PlanImages, build_cache
from v2.ids import read_json, sha256_file, sha256_json, write_json
from v2.losses import LossAdapter
from v2.manifests import V2Manifests
from v2.metrics import compute_metrics
from v2.model import build_model
from v2.plans import build_plan
from v2.rng import numpy_stream
from v2.sampling import PlanSampler
from v2.train import to_input

FORK, TOTAL = 3780, 4200
PARENT = dict(A="ce", B="balanced", C="ce", D="arce", E="arce", F="balanced")
MARC = "CEF"


class Margin(torch.nn.Module):
    """MARC Eq. 11, initialized as the identity."""
    def __init__(self, head):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones_like(head.bias))
        self.shift = torch.nn.Parameter(torch.zeros_like(head.bias))
        self.register_buffer("norm", head.weight.detach().norm(dim=1))

    def forward(self, raw):
        return raw * self.scale + self.norm * self.shift


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    os.replace(tmp, path)


class Run:
    def __init__(self, args):
        self.args = args
        self.root = args.out / str(args.seed)
        self.p, phash = load_protocol("configs/protocol_p2.json")
        self.m = V2Manifests("data_manifests/pm224_v2_p11")
        self.store = ImageStore(self.m, args.pool)
        self.shape = self.m.meta["image_shape"]
        self.plan, self.rows = build_plan(self.m, "r101", "tum_0050", 1)
        self.counts = self.m.class_counts_unique(self.m.train_ids("r101", "tum_0050"))
        if self.counts != [1000] * 8 + [50]:
            raise ValueError(f"unexpected train counts: {self.counts}")
        self.official = read_json(Path(self.m.dir) / "legacy/dataset_config.json")["official_class_counts"]
        for split, role in (("val", "val_all"), ("test", None)):
            ids = self.m.eval_ids(split, role)
            if self.m.class_counts_unique(ids) != self.official[split]:
                raise ValueError(f"incomplete official {split}")
        weights_hash = sha256_file(args.weights)
        if weights_hash != verified_weight_sha256(self.p["model"]):
            raise ValueError("ImageNet weights hash mismatch")
        self.signature = sha256_json([phash, weights_hash, self.plan, self.m.pool_hash,
                                      self.m.val_roles_hash, args.seed, sha256_file(__file__)])
        self.device = torch.device(args.device)
        self.mean, self.std = [torch.tensor(self.p["input"][k], device=self.device).view(1, 3, 1, 1)
                               for k in ("mean", "std")]
        self.n = torch.tensor(self.counts, dtype=torch.float32, device=self.device)

    def model(self):
        model, _ = build_model(self.p, self.args.seed, str(self.args.weights))
        return model.to(self.device)

    @lru_cache(maxsize=1)
    def train_images(self):
        images = PlanImages(self.rows, "orig")
        images.attach(build_cache(self.store, images.unique_keys, self.args.cache, self.shape)[0])
        return images

    @lru_cache(maxsize=3)
    def eval_images(self, split, role):
        images = EvalImages(self.m, self.m.eval_ids(split, role))
        images.attach(build_cache(self.store, images.ids, self.args.cache, self.shape)[0])
        return images

    @torch.no_grad()
    def metrics(self, model, margin, split, role):
        model.eval()
        images = self.eval_images(split, role)
        logits = []
        for batch in images.batches(self.p["eval_batch_size"]):
            raw = model(to_input(batch, self.mean, self.std, self.device))
            logits.append((margin(raw) if margin is not None else raw).cpu().numpy())
        m = compute_metrics(np.concatenate(logits), images.labels, images.ids)
        for k in ("recall", "precision"):
            m["non_tum_macro_" + k] = float(np.mean(m["per_class_" + k][:8]))
        return m

    def load(self, path, tag, step):
        ck = torch.load(path, weights_only=False, map_location="cpu")
        if (ck["signature"], ck["tag"], ck["step"]) != (self.signature, tag, step):
            raise ValueError(f"incompatible checkpoint: {path}")
        return ck

    def train(self, arm):
        method = PARENT[arm]
        calibrate = arm in MARC
        fork_path = self.root / ("fork_" + method + ".pt")
        final_path = self.root / arm / "final.pt"
        model = self.model()
        margin = None
        if final_path.exists():
            self.load(final_path, arm, TOTAL)
            if (self.root / arm / "val.json").exists():
                return
        loss = LossAdapter("arce" if method == "arce" else "ce", self.p, self.counts,
                           "linear", device=self.device)
        oc = self.p["optimizer"]
        opt = torch.optim.AdamW(model.parameters(), lr=oc["lr"], betas=tuple(oc["betas"]),
                                weight_decay=oc["weight_decay"])
        sampler = PlanSampler(len(self.rows), self.p["batch_size"], derive_seed(self.args.seed, "shuffle"))
        aug = numpy_stream(self.args.seed, "augment")
        start = 0
        if fork_path.exists() or calibrate:
            ck = self.load(fork_path, method, FORK)
            model.load_state_dict(ck["model"])
            sampler.load_state_dict(ck["sampler"])
            aug.bit_generator.state = ck["augment"]
            start = FORK
            if calibrate:
                model.eval().requires_grad_(False)
                margin = Margin(model.head).to(self.device)
                opt = torch.optim.AdamW(margin.parameters(), lr=0.001, weight_decay=0)
            else:
                opt.load_state_dict(ck["optimizer"])
                loss.load_state_dict(ck["loss"])
        images = self.train_images()
        for u in range(start, TOTAL):
            if margin is None:
                model.train()
                for group in opt.param_groups:
                    group["lr"] = oc["lr"] * lr_factor(u, TOTAL, self.p["schedule"]["warmup_updates"])
            items = sampler.next_batch()
            xb, y = images.batch(items)
            params = sample_fliprot(aug, len(y))
            x = apply_fliprot(to_input(xb, self.mean, self.std, self.device), params)
            y = torch.as_tensor(y, device=self.device)
            raw = model(x)
            if margin is not None:
                weights = self.n.reciprocal()
                weights = weights / weights.mean()
                cost = (F.cross_entropy(margin(raw), y, reduction="none") * weights[y]).mean()
            elif method == "balanced":
                cost = F.cross_entropy(raw + self.n.log(), y)
            else:
                cost = loss(raw, y, u)
            if not torch.isfinite(cost):
                raise ValueError(f"{arm} step {u}: nonfinite loss")
            opt.zero_grad(set_to_none=True)
            cost.backward()
            opt.step()
            step = u + 1
            if margin is None and method == "arce" and step % self.p["validation"]["every_updates"] == 0:
                feedback = self.metrics(model, None, "val", "val_feedback")
                loss.on_validation(feedback["per_class_f1"])
            if step == FORK:
                save(fork_path, dict(signature=self.signature, tag=method, step=step, model=model.state_dict(),
                                     optimizer=opt.state_dict(), loss=loss.state_dict(), sampler=sampler.state_dict(),
                                     augment=aug.bit_generator.state))
        metrics = self.metrics(model, margin, "val", "val_all")
        save(final_path, dict(signature=self.signature, tag=arm, step=TOTAL, model=model.state_dict(),
                              margin=margin.state_dict() if margin is not None else None))
        self.record(arm, "val", metrics)

    def record(self, arm, split, metrics):
        write_json(self.root / arm / (split + ".json"),
                   dict(arm=arm, seed=self.args.seed, split=split, signature=self.signature,
                        train_counts=self.counts, plan_hash=self.plan["plan_hash"], updates=TOTAL,
                        metrics=metrics))

    def test(self, arm):
        ck = self.load(self.root / arm / "final.pt", arm, TOTAL)
        model = self.model()
        model.load_state_dict(ck["model"])
        margin = None
        if arm in MARC:
            margin = Margin(model.head).to(self.device)
            margin.load_state_dict(ck["margin"])
        self.record(arm, "test", self.metrics(model, margin, "test", None))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("abc", "def", "test"))
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    for key in ("out", "pool", "cache", "weights"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = p.parse_args()
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    run = Run(args)
    if args.stage == "test":
        for arm in "ABCDEF":
            run.test(arm)
    else:
        for arm in args.stage.upper():
            print(f"seed={args.seed} arm={arm}", flush=True)
            run.train(arm)


if __name__ == "__main__":
    main()

