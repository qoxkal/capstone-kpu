"""One full P2 offline TUM Mixup run with private outputs and strict completion checks."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import subprocess

from gen_mixup_intra import ROOT, V2Manifests, verify_bundle
from v2.ids import sha256_file, sha256_json
from v2.results import validate_run


def private_outputs(artifacts, results):
    art, res = Path(artifacts).resolve(), Path(results).resolve()
    for path in (art, res):
        if path == ROOT or ROOT in path.parents:
            raise ValueError("Full training outputs must be outside the repository")
    if art == res or art in res.parents or res in art.parents:
        raise ValueError("Artifacts and results must be separate sibling trees")
    return art, res


@contextmanager
def run_lock(artifacts, key):
    directory = Path(artifacts) / ".locks"
    directory.mkdir(parents=True, exist_ok=True)
    lock = directory / (key + ".lock")
    # An interrupted job can leave a lock: inspect its job ID before any cleanup.
    with lock.open("x", encoding="utf-8") as f:
        json.dump(dict(job_id=os.environ.get("SLURM_JOB_ID"), pid=os.getpid()), f)
    try:
        yield
    finally:
        lock.unlink()


def check_completion(record, artifacts_root, results_root):
    errors = validate_run(record)
    if errors:
        raise RuntimeError("Invalid run record: " + "; ".join(errors[:5]))
    p = record["protocol"]
    if (record["status"] != "trained" or p["protocol_id"] != "P2"
            or p["total_updates"] != 4200 or p["successful_updates"] != 4200
            or p["attempted_steps"] != 4200 or p["skipped_steps"] != 0):
        raise RuntimeError(f"FULL TRAIN FAIL: status={record['status']}, "
                           f"updates={p['successful_updates']}, attempted={p['attempted_steps']}, "
                           f"skipped={p['skipped_steps']}; preserve existing files")
    if p["checkpoints"].get("last", {}).get("update") != 4200:
        raise RuntimeError("Last checkpoint is not update 4200")
    art = Path(artifacts_root) / record["run_id"]
    for name in ("best.pt", "last.pt", "exposure_trace.json"):
        expected = record["artifacts"].get("private", {}).get(name)
        if not expected or not (art / name).is_file() or sha256_file(art / name) != expected:
            raise RuntimeError(f"Missing or mismatched private artifact: {name}")
    path = Path(results_root) / record["owner"] / record["method"] / record["run_id"] / "run.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    if saved != record:
        raise RuntimeError("Saved run.json differs from returned training record")
    return path


def train_arguments(a, binding, art, results):
    return ["--protocol", str(ROOT / "configs/protocol_p2.json"),
            "--manifests", a.manifests, "--pool-root", a.pool_root,
            "--cache-root", a.cache_root, "--artifacts-root", str(art),
            "--results-root", str(results), "--owner", a.owner,
            "--method", "ce", "--cond", binding["cond"], "--subset", binding["subset_id"],
            "--exposure", str(a.exposure), "--sample-source", "gen", "--seed", str(a.seed),
            "--weights", a.weights, "--device", "cuda",
            "--gen-root", str(Path(a.bundle) / "images"),
            "--gen-manifest", str(Path(a.bundle) / "generated.csv"),
            "--gen-binding", str(Path(a.bundle) / "binding_tum_0050.json")]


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
    art, results = private_outputs(a.artifacts_root, a.results_root)
    m = V2Manifests(a.manifests)
    binding = verify_bundle(m, a.pool_root, a.bundle, a.exposure)
    from v2 import train
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; CPU fallback is disabled")
    gi = train.git_info()
    if not gi["code_revision"] or gi["code_dirty"] is not False:
        raise RuntimeError("Commit code changes before running full training")
    # Do not include owner or code revision: simultaneous audit duplicates of the
    # same scientific condition should not accidentally consume separate jobs.
    key = sha256_json(dict(binding=binding, exposure=a.exposure, seed=a.seed,
                          protocol=sha256_file(ROOT / "configs/protocol_p2.json")))
    with run_lock(art, key):
        args = train_arguments(a, binding, art, results)
        print("FULL TRAIN START: P2, 4200 updates, fresh initialization, online mixup off", flush=True)
        record = train.main(args)
        path = check_completion(record, art, results)
        subprocess.run([os.sys.executable, str(ROOT / "tools/validate.py"), str(results)],
                       cwd=ROOT, check=True)
        print(f"MIXINTRA FULL TRAIN PASS: 4200 updates, attempted=4200, skipped=0; run={path}", flush=True)
    return record


if __name__ == "__main__":
    main()
