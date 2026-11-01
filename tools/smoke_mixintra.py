"""Verified offline Mixup smoke runner; never writes shared result records."""
import argparse
import json
import os
from pathlib import Path

from gen_mixup_intra import ROOT, V2Manifests, verify_bundle


def check_smoke(result, expected):
    st = result["st"]
    if st["u"] != expected or st["attempted"] != expected or st["skipped"] != 0:
        raise RuntimeError(f"SMOKE FAIL: expected {expected} updates, got "
                           f"updates={st['u']} attempted={st['attempted']} skipped={st['skipped']}")


def external_path(value):
    path = Path(value).resolve()
    if path == ROOT or ROOT in path.parents:
        raise ValueError("Smoke artifacts/results must be outside the repository")
    return str(path)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("manifests", "pool-root", "bundle", "cache-root", "artifacts-root", "results-root", "weights"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--owner", required=True, choices=["hyeona", "cheolmin", "bomin"])
    p.add_argument("--exposure", type=int, default=2, choices=[2, 4, 10, 20])
    p.add_argument("--seed", type=int, default=11)
    a = p.parse_args(argv)
    if not os.environ.get("SLURM_JOB_ID"):
        p.error("Run inside an allocated Slurm job")
    art, results = external_path(a.artifacts_root), external_path(a.results_root)
    m = V2Manifests(a.manifests)
    binding = verify_bundle(m, a.pool_root, a.bundle, a.exposure)
    from v2 import train
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; CPU fallback is disabled")
    args = ["--protocol", str(ROOT / "configs/protocol_p2.json"),
            "--manifests", a.manifests, "--pool-root", a.pool_root,
            "--cache-root", a.cache_root, "--artifacts-root", art,
            "--results-root", results, "--owner", a.owner,
            "--method", "ce", "--cond", binding["cond"], "--subset", binding["subset_id"],
            "--exposure", str(a.exposure), "--sample-source", "gen", "--seed", str(a.seed),
            "--weights", a.weights, "--device", "cuda", "--smoke-updates", "140",
            "--gen-root", str(Path(a.bundle) / "images"),
            "--gen-manifest", str(Path(a.bundle) / "generated.csv"),
            "--gen-binding", str(Path(a.bundle) / "binding_tum_0050.json")]
    result = train.main(args)
    check_smoke(result, 140)
    summary = dict(successful_updates=result["st"]["u"], attempted=result["st"]["attempted"],
                   skipped=result["st"]["skipped"], model_hash=result["model_hash"],
                   trace=result["trace"],
                   note="Trace parent counts are scheduling anchors, not actual mixed-pixel contributions.")
    # Keep detailed trace private. No run.json or test evaluation is produced.
    Path(art).mkdir(parents=True, exist_ok=True)
    with (Path(art) / "smoke_summary.json").open("x", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("MIXINTRA SMOKE PASS: 140 updates, attempted=140, skipped=0; no shared results written", flush=True)


if __name__ == "__main__":
    main()
