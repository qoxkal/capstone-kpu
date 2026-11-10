"""Collect full test records without choosing a report layout or a winner."""
import argparse
import json
import os
import statistics
import tempfile
from pathlib import Path

SEEDS = (11, 22, 33, 44, 55)
MAIN = ("A", "wce", "cb", "ce_drw")
EXTRA = ("focal", "cbfocal", "cos_ce", "cos_ce_drw", "cos_ldam_drw")
GROUPS = {"main": MAIN, "extra": EXTRA, "all": MAIN + EXTRA}
NAMES = dict(A="CE", B="Balanced Softmax", D="ARCE", C="CE + MARC",
             E="ARCE + MARC", F="Balanced Softmax + MARC", wce="WCE", cb="CB",
             ce_drw="CE + DRW", focal="Focal", cbfocal="CB + Focal",
             cos_ce="CE (cosine)", cos_ce_drw="CE + DRW (cosine)",
             cos_ldam_drw="LDAM + DRW (cosine)")
METRICS = ("tum_recall", "tum_precision", "tum_f1", "non_tum_macro_f1",
           "non_tum_macro_recall", "non_tum_macro_precision", "macro_f1")


def load(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False,
                                     encoding="utf-8") as stream:
        json.dump(obj, stream, ensure_ascii=False, allow_nan=False, indent=1)
    os.replace(stream.name, path)


def read_test(root, seed, arm):
    path = root / str(seed) / arm / "test.json"
    r = load(path)
    if (r["seed"], r["arm"], r["split"], r["updates"], r["train_counts"]) != (
            seed, arm, "test", 4200, [1000] * 8 + [50]):
        raise ValueError(f"Wrong experimental condition: {path}")
    return r


def comparable(r, base):
    keys = ("signature", "plan_hash")
    metric_keys = ("sample_order_hash", "n", "n_tum")
    if (any(r[k] != base[k] for k in keys) or
            any(r["metrics"][k] != base["metrics"][k] for k in metric_keys)):
        raise ValueError(f"Incompatible data or ABCDEF signature: {r['seed']} {r['arm']}")


def collect(old, out, mode):
    records, grouped, paired = [], {}, []
    for seed in SEEDS:
        base = read_test(old, seed, "A")
        historic = "ABD" if mode == "main" else "ABDCEF"
        for source, root, arms in (("abcdef", old, historic), ("new", out, GROUPS[mode])):
            for arm in arms:
                r = read_test(root, seed, arm)
                comparable(r, base)
                m = r["metrics"]
                records.append(dict(source=source, label=NAMES[arm], **r))
                key = f"{source}/{arm}"
                grouped.setdefault(key, []).append(m)
                if source == "new" and arm == "A":
                    old_m = base["metrics"]
                    paired.append(dict(seed=seed, old_tp=old_m["confusion"][8][8],
                        new_tp=m["confusion"][8][8], tum_support=m["n_tum"],
                        recall_delta_pp=100 * (m["tum_recall"] - old_m["tum_recall"]),
                        same_confusion=m["confusion"] == old_m["confusion"]))
    summary = {}
    for key, rows in grouped.items():
        summary[key] = {k: dict(mean=statistics.mean(m[k] for m in rows),
                                sd=statistics.stdev(m[k] for m in rows)) for k in METRICS}
    base_f1 = summary["abcdef/A"]["non_tum_macro_f1"]["mean"]
    for row in summary.values():
        delta = 100 * (row["non_tum_macro_f1"]["mean"] - base_f1)
        row.update(non_tum_macro_f1_delta_pp_vs_old_A=delta, within_1pp_of_old_A=delta >= -1)
    dest = out / ("report_data_" + mode + ".json")
    write(dest, dict(seeds=SEEDS, metrics_unit="fraction; deltas in percentage points",
                     records=records, five_seed_summary=summary, paired_ce_check=paired))
    print(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("old", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("mode", choices=GROUPS)
    a = p.parse_args()
    collect(a.old, a.out, a.mode)

