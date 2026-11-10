"""Create recall-first tables for the five paired seeds from completed test records."""
import csv
import io
import statistics
from pathlib import Path

from v2.ids import atomic_write_text, read_json

SEEDS = (11, 22, 33, 44, 55)
NAMES = ("ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM")
FIELDS = ("tum_recall", "tum_precision", "tum_f1", "non_tum_macro_recall",
          "non_tum_macro_precision", "non_tum_macro_f1", "macro_f1")


def save_csv(path, rows):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    atomic_write_text(path, stream.getvalue())


def summarize(root):
    root = Path(root)
    rows, by_class, summary = [], [], []
    for arm in "ABCDEF":
        group = []
        for seed in SEEDS:
            record = read_json(root / str(seed) / arm / "test.json")
            if (record["seed"], record["arm"], record["split"]) != (seed, arm, "test"):
                raise ValueError("unexpected test record")
            m = record["metrics"]
            row = dict(arm=arm, seed=seed, **{k: m[k] for k in FIELDS})
            group.append(row)
            rows.append(row)
            for i, name in enumerate(NAMES):
                by_class.append(dict(arm=arm, seed=seed, tissue=name, support=sum(m["confusion"][i]),
                                     recall=m["per_class_recall"][i], precision=m["per_class_precision"][i],
                                     f1=m["per_class_f1"][i]))
        stats = {"arm": arm}
        for k in FIELDS:
            values = [row[k] for row in group]
            stats[k + "_mean"] = statistics.mean(values)
            stats[k + "_sd"] = statistics.stdev(values)
        summary.append(stats)
    base = summary[0]["non_tum_macro_f1_mean"]
    for row in summary:
        delta = row["non_tum_macro_f1_mean"] - base
        row["non_tum_macro_f1_vs_A_pp"] = 100 * delta
        row["within_1pp_of_A"] = delta >= -0.01 - 1e-12
    save_csv(root / "test_per_seed.csv", rows)
    save_csv(root / "test_classes.csv", by_class)
    save_csv(root / "test_summary.csv", sorted(summary, key=lambda r: -r["tum_recall_mean"]))

