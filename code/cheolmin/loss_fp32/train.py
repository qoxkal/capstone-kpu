"""FP32 loss comparison using the original ABCDEF data, RNG and evaluation code."""
import argparse
import os
import platform
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import torchvision
import numpy as np
from abcdef import run as old
from hyeona.losses import get_loss_fn
from v2.config import load_protocol
from v2.ids import sha256_file, sha256_json
from records import GROUPS, SEEDS, comparable, load, read_test, write


def train_arm(run, arm):
    seed = run.args.seed
    dest = run.root / arm
    cosine = arm.startswith("cos_")
    method = arm[4:] if cosine else arm
    head = "cosine" if cosine else "linear"
    protocol, phash = load_protocol("configs/protocol_p2_cos.json" if cosine else
                                    "configs/protocol_p2.json")
    run.p = protocol
    # Bind cached results to the actual loss and training source files.
    files = [__file__, "code/v2/losses.py", "code/hyeona/losses.py",
             "code/bomin/pathmnist/losses/ldam.py", "code/v2/model.py"]
    stamp = sha256_json([run.signature, phash, arm, [sha256_file(f) for f in files]])
    final = dest / "final.pt"
    progress = dest / "progress.pt"
    model = run.model()
    if final.exists():
        ck = torch.load(final, map_location="cpu", weights_only=False)
        if ck["stamp"] != stamp or ck["step"] != old.TOTAL:
            raise ValueError(f"Incompatible final model: {final}")
        model.load_state_dict(ck["model"])
    else:
        oc = protocol["optimizer"]
        opt = torch.optim.AdamW(model.parameters(), lr=oc["lr"], betas=tuple(oc["betas"]),
                                weight_decay=oc["weight_decay"])
        sampler = old.PlanSampler(len(run.rows), protocol["batch_size"], old.derive_seed(seed, "shuffle"))
        aug = old.numpy_stream(seed, "augment")
        is_focal = method in ("focal", "cbfocal")
        if is_focal:
            loss = get_loss_fn(method, run.counts, run.device, beta=0.999, gamma=1.0)
        else:
            loss = old.LossAdapter(method, protocol, run.counts, head, device=run.device)
        start = 0
        if progress.exists():
            ck = torch.load(progress, map_location="cpu", weights_only=False)
            if ck["stamp"] != stamp:
                raise ValueError(f"Incompatible progress: {progress}")
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["optimizer"])
            loss.load_state_dict(ck["loss"])
            sampler.load_state_dict(ck["sampler"])
            aug.bit_generator.state = ck["augment"]
            start = ck["step"]
        images = run.train_images()
        model.train()
        for u in range(start, old.TOTAL):
            lr = oc["lr"] * old.lr_factor(u, old.TOTAL, protocol["schedule"]["warmup_updates"])
            for group in opt.param_groups:
                group["lr"] = lr
            xb, y = images.batch(sampler.next_batch())
            x = old.apply_fliprot(old.to_input(xb, run.mean, run.std, run.device),
                                  old.sample_fliprot(aug, len(y)))
            y = torch.as_tensor(y, device=run.device)
            raw = model(x)
            if raw.dtype != torch.float32:
                raise ValueError("Expected FP32 logits")
            cost = loss(raw, y) if is_focal else loss(raw, y, u)
            if not torch.isfinite(cost):
                raise ValueError(f"{arm} update {u}: nonfinite loss")
            opt.zero_grad(set_to_none=True)
            cost.backward()
            opt.step()
            if (u + 1) % 420 == 0 and u + 1 < old.TOTAL:
                old.save(progress, dict(stamp=stamp, step=u + 1, model=model.state_dict(),
                         optimizer=opt.state_dict(), loss=loss.state_dict(),
                         sampler=sampler.state_dict(), augment=aug.bit_generator.state))
        old.save(final, dict(stamp=stamp, step=old.TOTAL, model=model.state_dict(),
                             arm=arm, seed=seed, head=head))
    for split, role in (("val", "val_all"), ("test", None)):
        metrics = run.metrics(model, model.effective_logits, split, role)
        run.record(arm, split, metrics)
        p = dest / (split + ".json")
        write(p, dict(**load(p), training_stamp=stamp, head=head, protocol_hash=phash))
    progress.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=GROUPS)
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    for k in ("out", "old", "pool", "cache", "weights"):
        p.add_argument("--" + k, type=Path, required=True)
    args = p.parse_args()
    args.device = "cuda"
    prior, dest = args.old.resolve(), args.out.resolve()
    if prior == dest or prior in dest.parents or dest in prior.parents:
        raise ValueError("Use disjoint historic and new result directories")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required")
    if (str(torch.__version__), str(torchvision.__version__)) != ("2.5.1+cu121", "0.20.1+cu121"):
        raise RuntimeError("Use the original pathmnist environment: torch 2.5.1+cu121, torchvision 0.20.1+cu121")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    worker = old.Run(args)
    base = read_test(prior, args.seed, "A")
    if (worker.signature, worker.plan["plan_hash"]) != (base["signature"], base["plan_hash"]):
        raise ValueError("Historical A protocol, seed, plan, weights or ABCDEF source mismatch")
    env = dict(python=sys.version, numpy=np.__version__, torch=str(torch.__version__),
               torchvision=str(torchvision.__version__), cuda=torch.version.cuda,
               cudnn=torch.backends.cudnn.version(), gpu=torch.cuda.get_device_name(0),
               host=platform.node(), job=os.getenv("SLURM_JOB_ID"),
               cudnn_tf32=torch.backends.cudnn.allow_tf32,
               matmul_tf32=torch.backends.cuda.matmul.allow_tf32,
               deterministic_cudnn=True, benchmark=False, autocast=False)
    write(worker.root / ("environment_" + args.mode + ".json"), env)
    for arm in GROUPS[args.mode]:
        print(f"seed={args.seed} arm={arm}", flush=True)
        if arm == "A":
            # Original A execution, in the new result tree with its own fork.
            worker.train("A")
            worker.test("A")
        else:
            train_arm(worker, arm)
        r = read_test(dest, args.seed, arm)
        comparable(r, base)
        if arm == "A":
            print(f"CE test TUM recall: previous={base['metrics']['tum_recall']:.8f} "
                  f"new={r['metrics']['tum_recall']:.8f}", flush=True)


if __name__ == "__main__":
    main()

