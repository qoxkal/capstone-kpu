"""results/<tag>/<cond>/<loss>/seed*.json -> seed 평균 ± 표준편차 비교표 (CSV + 마크다운) + 그래프.

사용: python aggregate.py [results]
출력: results/summary.csv, results/summary.md,
      results/plot_recall_<tag>_<cond>.png (클래스별 test recall 막대),
      results/plot_tumF1_<tag>_<cond>.png  (update별 val TUM F1 곡선)
test 값은 모두 best-val checkpoint 기준.
"""
import csv
import glob
import json
import os
import sys

import numpy as np

root = sys.argv[1] if len(sys.argv) > 1 else "results"
CLASS_NAMES = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]
TUM = 8
ORDER = {"ce": 0, "ldam_drw": 1, "arce": 2}


def ms(v):
    v = [x for x in v if x == x]
    return (float(np.mean(v)), float(np.std(v))) if v else (float("nan"), float("nan"))


groups = {}
for d in sorted(glob.glob(os.path.join(root, "*", "*", "*"))):
    runs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(d, "seed*.json")))]
    runs = [r for r in runs if "test" in r["best"]]
    if runs:
        tag, cond, loss = d.split(os.sep)[-3:]
        groups[(tag, cond, loss)] = runs

cols = [("val_macro_f1", lambda r: r["best"]["val_macro_f1"]),
        ("test_macro_f1", lambda r: r["best"]["test"]["macro_f1"]),
        ("test_bal_acc", lambda r: r["best"]["test"]["bal_acc"]),
        ("test_macro_auroc", lambda r: r["best"]["test"]["macro_auroc"]),
        ("TUM_f1", lambda r: r["best"]["test"]["f1_per_class"][TUM]),
        ("TUM_recall", lambda r: r["best"]["test"]["recall_per_class"][TUM]),
        ("TUM_precision", lambda r: r["best"]["test"].get("precision_per_class", [float("nan")] * 9)[TUM]),
        ("TUM_AP", lambda r: r["best"]["test"].get("ap_per_class", [float("nan")] * 9)[TUM]),
        ("others_mean_f1", lambda r: float(np.mean(r["best"]["test"]["f1_per_class"][:TUM])))]

rows = []
for key in sorted(groups, key=lambda k: (k[0], k[1], ORDER.get(k[2], 9), k[2])):
    runs = groups[key]
    row = {"tag": key[0], "cond": key[1], "loss": key[2], "n_seeds": len(runs)}
    for name, fn in cols:
        row[name] = ms([fn(r) for r in runs])
    rows.append(row)

if not rows:
    print("결과 없음 (test가 포함된 seed*.json이 없음)")
    sys.exit(0)

csv_path = os.path.join(root, "summary.csv")
with open(csv_path, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["tag", "cond", "loss", "n_seeds"] + [f"{n}_{s}" for n, _ in cols for s in ("mean", "std")])
    for r in rows:
        w.writerow([r["tag"], r["cond"], r["loss"], r["n_seeds"]] + [f"{v:.4f}" for n, _ in cols for v in r[n]])

md = ["| tag | cond | loss | n | " + " | ".join(n for n, _ in cols) + " |",
      "|" + "---|" * (4 + len(cols))]
for r in rows:
    md.append(f"| {r['tag']} | {r['cond']} | {r['loss']} | {r['n_seeds']} | " +
              " | ".join(f"{r[n][0]:.3f} ± {r[n][1]:.3f}" for n, _ in cols) + " |")
md_path = os.path.join(root, "summary.md")
open(md_path, "w").write("\n".join(md) + "\n\n(test 값은 best-val checkpoint 기준, 평균 ± 표준편차)\n")
print("\n".join(md))
print(f"\n저장: {csv_path}, {md_path}")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    print("matplotlib이 없어 그래프는 건너뜀 (pip install matplotlib)")
    sys.exit(0)

for tag, cond in sorted({(k[0], k[1]) for k in groups}):
    losses = sorted([k[2] for k in groups if k[:2] == (tag, cond)], key=lambda l: (ORDER.get(l, 9), l))
    # 클래스별 test recall 막대
    fig, ax = plt.subplots(figsize=(10, 4))
    width = 0.8 / len(losses)
    x = np.arange(len(CLASS_NAMES))
    for i, l in enumerate(losses):
        rec = np.array([r["best"]["test"]["recall_per_class"] for r in groups[(tag, cond, l)]])
        ax.bar(x + i * width, rec.mean(0), width, yerr=rec.std(0), label=l, capsize=2)
    ax.set_xticks(x + width * (len(losses) - 1) / 2, CLASS_NAMES)
    ax.set_ylabel("test recall")
    ax.set_title(f"{tag} / {cond}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(root, f"plot_recall_{tag}_{cond}.png"), dpi=150)
    plt.close(fig)
    # update별 val TUM F1 곡선 (seed 평균)
    fig, ax = plt.subplots(figsize=(7, 4))
    for l in losses:
        hs = [r["history"] for r in groups[(tag, cond, l)]]
        steps = [h["step"] for h in hs[0]]
        f = np.array([[h["val"]["f1_per_class"][TUM] for h in hh] for hh in hs])
        ax.plot(steps, f.mean(0), label=l)
        ax.fill_between(steps, f.mean(0) - f.std(0), f.mean(0) + f.std(0), alpha=0.2)
    ax.set_xlabel("update")
    ax.set_ylabel("val TUM F1")
    ax.set_title(f"{tag} / {cond}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(root, f"plot_tumF1_{tag}_{cond}.png"), dpi=150)
    plt.close(fig)
print(f"그래프 저장: {root}/plot_*.png")
