"""Offline same-class TUM mixtures, stored outside the shared results tree.

The existing C contract has one scheduling parent per slot. All actual pixel
parents and weights are recorded in params_json and checked by verify_bundle.
This is not the online batch Mixup treatment D.
"""
import argparse
import csv
import json
import math
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from v2.data import ImageStore, load_rgb, pixel_sha256
from v2.ids import sha256_json
from v2.manifests import GEN_COLUMNS, V2Manifests, read_generated, validate_generated

ALGORITHM = "tum_intra_dirichlet_rgb_v2"


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def config_for(m, subset, cond, version, n_mix, seed, alpha, cap, attempts):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", version):
        raise ValueError("gen_version must be a simple directory name")
    if n_mix not in (2, 3, 4) or seed < 0 or attempts < 1:
        raise ValueError("n_mix=2/3/4, seed>=0, attempts>=1 required")
    if not math.isfinite(alpha) or alpha <= 0 or not math.isfinite(cap) or not 1/n_mix < cap < 1:
        raise ValueError("alpha>0 and 1/n_mix < max_parent_weight < 1 required")
    if cond != "tum_0050":
        raise ValueError("This exploratory implementation is limited to tum_0050")
    return dict(algorithm=ALGORITHM, gen_version=version, data_version=m.data_version,
                pool_manifest_hash=m.pool_hash, condition_manifest_hash=m.condition_hash(subset, cond),
                subset_id=subset, cond=cond, n_mix=n_mix, gen_seed=seed, alpha=alpha,
                max_parent_weight=cap, max_attempts_per_parent_slot=attempts,
                numpy_version=np.__version__, rounding="float64 weighted RGB; rint ties-to-even; uint8")


def load_parents(m, pool, subset, cond):
    ids = m.tum_parents(subset, cond)
    if len(ids) != 50 or len(set(ids)) != 50:
        raise ValueError("Expected exactly 50 distinct TUM training parents")
    store = ImageStore(m, str(pool))
    arrays = {}
    for oid in ids:
        row = m.by_id[oid]
        if row["official_split"] != "train" or row["class_id"] != 8:
            raise ValueError("Only training TUM parents allowed")
        _, path, expected = store.entry(oid)
        arr = load_rgb(path, m.meta["image_shape"])
        if pixel_sha256(arr) != expected:
            raise ValueError(f"Parent pixel hash mismatch: {oid}")
        arrays[oid] = arr
    return ids, arrays


def mix_pixels(arrays, ids, weights):
    # Fixed accumulation order; no float32 reduction or silent RGB conversion.
    result = np.zeros_like(arrays[ids[0]], dtype=np.float64)
    for oid, weight in zip(ids, weights):
        result += arrays[oid].astype(np.float64) * weight
    return np.rint(result).clip(0, 255).astype(np.uint8)


def recipe(config, anchor, slot, attempt, ids):
    seed = int(sha256_json([config, anchor, slot, attempt])[:16], 16)
    rng = np.random.Generator(np.random.PCG64(seed))
    others = [oid for oid in ids if oid != anchor]
    picked = rng.choice(len(others), config["n_mix"] - 1, replace=False)
    parents = [anchor] + [others[int(i)] for i in picked]
    weights = rng.dirichlet([config["alpha"]] * config["n_mix"]).tolist()
    return seed, parents, weights


def generate(m, pool, destination, config, max_exposure):
    if max_exposure not in (2, 4, 10, 20):
        raise ValueError("max_exposure must be 2/4/10/20")
    dest = Path(destination).absolute()
    dest.parent.mkdir(parents=True, exist_ok=True)
    lock = dest.with_name(dest.name + ".lock")
    lock.mkdir()  # Never remove somebody else's lock.
    stage = None
    try:
        if dest.exists():
            raise FileExistsError(f"Bundle already exists, never overwritten: {dest}")
        ids, arrays = load_parents(m, pool, config["subset_id"], config["cond"])
        stage = Path(tempfile.mkdtemp(prefix=".mixintra-", dir=dest.parent))
        (stage / "images").mkdir()
        cfg_hash = sha256_json(config)
        # Hash-only duplicate detection does not open validation/test pixels.
        seen = {r["pixel_sha256"] for r in m.by_id.values()}
        rows, rejected = [], []
        for slot in range(1, max_exposure):
            for anchor in ids:
                for attempt in range(1, config["max_attempts_per_parent_slot"] + 1):
                    seed, parents, weights = recipe(config, anchor, slot, attempt, ids)
                    if max(weights) > config["max_parent_weight"]:
                        rejected.append(dict(anchor=anchor, slot=slot, attempt=attempt, reason="weight_cap"))
                        continue
                    image = mix_pixels(arrays, parents, weights)
                    pix = pixel_sha256(image)
                    if pix in seen:
                        rejected.append(dict(anchor=anchor, slot=slot, attempt=attempt, reason="duplicate_pixels"))
                        continue
                    seen.add(pix)
                    gid = "mixintra_" + sha256_json([cfg_hash, anchor, slot, attempt])
                    rel = f"{gid}.png"
                    Image.fromarray(image).save(stage / "images" / rel)
                    params = dict(parent_original_ids=parents, weights=weights,
                                  parent_pixel_sha256s=[m.by_id[p]["pixel_sha256"] for p in parents])
                    row = dict.fromkeys(GEN_COLUMNS, "")
                    row.update(generated_id=gid, gen_version=config["gen_version"],
                               generation_config_hash=cfg_hash, parent_original_id=anchor,
                               slot_j=str(slot), attempt=str(attempt), gen_seed=str(seed),
                               model_name=ALGORITHM, params_json=json.dumps(params, sort_keys=True),
                               parent_pixel_sha256=m.by_id[anchor]["pixel_sha256"], pixel_sha256=pix,
                               qc_auto="pass", qc_human_a="not_reviewed", qc_human_b="not_reviewed",
                               qc_model_agree="not_applicable", status="accepted", relative_path=rel)
                    rows.append(row)
                    break
                else:
                    raise RuntimeError(f"Incomplete: attempt limit reached for {anchor}, slot {slot}")
        binding = dict(gen_version=config["gen_version"], generation_config_hash=cfg_hash,
                       subset_id=config["subset_id"], cond=config["cond"], max_slot=max_exposure - 1,
                       max_attempts_per_parent_slot=config["max_attempts_per_parent_slot"],
                       provenance=dict(generator_finetune_original_ids=[], qc_selection_original_ids=[],
                                       pretrained_model_history="not_applicable: arithmetic mixing, no model"),
                       extension=ALGORITHM, generation_config=config)
        with (stage / "generated.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=GEN_COLUMNS)
            writer.writeheader()
            writer.writerows(rows)
        dump(stage / "binding_tum_0050.json", binding)
        dump(stage / "rejections.json", rejected)
        contributions = {}
        for k in (2, 4, 10, 20):
            if k > max_exposure:
                continue
            totals = dict.fromkeys(ids, 0.0)
            for row in rows:
                if int(row["slot_j"]) >= k:
                    continue
                p = json.loads(row["params_json"])
                for oid, w in zip(p["parent_original_ids"], p["weights"]):
                    totals[oid] += w
            contributions[str(k)] = totals
        dump(stage / "contributions.json", dict(note="Generated pixel weight sums per plan; excludes slot0. Not realized training exposure.", by_exposure=contributions))
        verify_bundle(m, pool, stage, max_exposure)
        stage.rename(dest)
        stage = None
        print(f"GENERATION PASS: {len(rows)} images; {len(rejected)} rejected attempts; bundle={dest}", flush=True)
    finally:
        if stage is not None:
            shutil.rmtree(stage)
        lock.rmdir()


def verify_bundle(m, pool, bundle, exposure):
    bundle = Path(bundle)
    binding = json.loads((bundle / "binding_tum_0050.json").read_text(encoding="utf-8"))
    cfg = binding["generation_config"]
    expected = config_for(m, cfg["subset_id"], cfg["cond"], cfg["gen_version"], cfg["n_mix"],
                          cfg["gen_seed"], cfg["alpha"], cfg["max_parent_weight"], cfg["max_attempts_per_parent_slot"])
    # NumPy version is part of artifact identity; avoid cross-version resampling.
    if cfg != expected or binding.get("extension") != ALGORITHM:
        raise ValueError("Generation configuration/environment mismatch")
    if binding["generation_config_hash"] != sha256_json(cfg):
        raise ValueError("Generation config hash mismatch")
    for key in ("gen_version", "subset_id", "cond", "max_attempts_per_parent_slot"):
        if binding[key] != cfg[key]:
            raise ValueError(f"Binding mismatch: {key}")
    if binding["max_slot"] not in (1, 3, 9, 19) or exposure not in (2, 4, 10, 20):
        raise ValueError("Invalid slot range or exposure")
    ids, arrays = load_parents(m, pool, cfg["subset_id"], cfg["cond"])
    rows = read_generated(bundle / "generated.csv")
    validate_generated(rows, binding, ids, m.by_id, binding["max_slot"] + 1)
    validate_generated(rows, binding, ids, m.by_id, exposure)
    if len(rows) != len(ids) * binding["max_slot"]:
        raise ValueError("Unexpected generated row count")
    seen = {r["pixel_sha256"] for r in m.by_id.values()}
    for row in rows:
        if row["model_name"] != ALGORITHM or row["status"] != "accepted":
            raise ValueError("Unsupported generator/status")
        if row["qc_human_a"] != "not_reviewed" or row["qc_human_b"] != "not_reviewed":
            raise ValueError("This bundle does not encode human QC decisions")
        slot, attempt = int(row["slot_j"]), int(row["attempt"])
        if not 1 <= slot <= binding["max_slot"]:
            raise ValueError("Slot outside bundle")
        seed, parents, weights = recipe(cfg, row["parent_original_id"], slot, attempt, ids)
        params = json.loads(row["params_json"])
        expected_params = dict(parent_original_ids=parents, weights=weights,
                               parent_pixel_sha256s=[m.by_id[p]["pixel_sha256"] for p in parents])
        if params != expected_params or max(weights) > cfg["max_parent_weight"]:
            raise ValueError("Parents/weights differ from deterministic recipe")
        gid = "mixintra_" + sha256_json([sha256_json(cfg), row["parent_original_id"], slot, attempt])
        if row["generated_id"] != gid or row["gen_seed"] != str(seed) or row["relative_path"] != f"{gid}.png":
            raise ValueError("Generated identity/path mismatch")
        path = ImageStore._inside(str((bundle / "images").resolve()), str(bundle / "images" / row["relative_path"]))
        actual = load_rgb(path, m.meta["image_shape"])
        wanted = mix_pixels(arrays, parents, weights)
        if not np.array_equal(actual, wanted) or pixel_sha256(actual) != row["pixel_sha256"]:
            raise ValueError("Generated pixel/recipe mismatch")
        if row["pixel_sha256"] in seen:
            raise ValueError("Duplicate generated/original pixels")
        seen.add(row["pixel_sha256"])
    print(f"BUNDLE VERIFY PASS: {len(rows)} images, exposure={exposure}", flush=True)
    return binding


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["generate", "verify"])
    p.add_argument("--manifests", required=True)
    p.add_argument("--pool-root", required=True)
    p.add_argument("--bundle", required=True)
    p.add_argument("--gen-version")
    p.add_argument("--subset", default="r101")
    p.add_argument("--n-mix", type=int, choices=[2, 3, 4], default=2)
    p.add_argument("--gen-seed", type=int, default=20261030)
    p.add_argument("--alpha", type=float, default=1.0)
    p.add_argument("--max-parent-weight", type=float, default=0.8)
    p.add_argument("--max-attempts", type=int, default=100)
    p.add_argument("--max-exposure", type=int, choices=[2, 4, 10, 20], default=20)
    p.add_argument("--exposure", type=int, choices=[2, 4, 10, 20], default=2)
    a = p.parse_args(argv)
    if not os.environ.get("SLURM_JOB_ID"):
        p.error("Production CLI requires an allocated Slurm job; tests use the Python API")
    m = V2Manifests(a.manifests)
    if a.action == "generate":
        if not a.gen_version:
            p.error("--gen-version required")
        cfg = config_for(m, a.subset, "tum_0050", a.gen_version, a.n_mix, a.gen_seed,
                         a.alpha, a.max_parent_weight, a.max_attempts)
        generate(m, a.pool_root, a.bundle, cfg, a.max_exposure)
    else:
        verify_bundle(m, a.pool_root, a.bundle, a.exposure)


if __name__ == "__main__":
    main()
