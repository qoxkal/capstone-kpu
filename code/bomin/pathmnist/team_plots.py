"""팀원(엄철민) 그림과 같은 형식으로 그리기: TUM 장수별 4칸 선 그래프 + 클래스별 recall 표.

사용: python team_plots.py [results] [e30_team] [ce,ldam_drw,arce]
출력: results/team_lines_<tag>.png, results/team_heatmap_<tag>.png (+ 화면에 숫자 표)
"""
import glob
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = sys.argv[1] if len(sys.argv) > 1 else "results"
tag = sys.argv[2] if len(sys.argv) > 2 else "e30_team"
methods = (sys.argv[3] if len(sys.argv) > 3 else "ce,ldam_drw,arce").split(",")
CLASSES = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]
TUM = 8
CONDS = [("tum_0050", 50), ("tum_0100", 100), ("tum_0200", 200), ("tum_0500", 500), ("balanced_1000", 1000)]
COLORS = {"ce": "#2a78d6", "ldam_drw": "#e8643c", "arce": "#1aa37a"}
MARK = {"ce": "o", "ldam_drw": "s", "arce": "^"}


def load(cond, m):
    out = []
    for f in sorted(glob.glob(os.path.join(root, tag, cond, m, "seed*.json"))):
        out.append(json.load(open(f))["best"]["test"])
    return out


data = {m: {c: load(c, m) for c, _ in CONDS} for m in methods}

# ---- 4칸 선 그래프 ----
panels = [("TUM recall", lambda t: t["recall_per_class"][TUM]),
          ("TUM precision", lambda t: t["precision_per_class"][TUM]),
          ("TUM F1", lambda t: t["f1_per_class"][TUM]),
          ("Macro-F1 (all 9 classes)", lambda t: t["macro_f1"])]
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
xs = np.arange(len(CONDS))
print(f"## {tag}: test, seed 평균 ± SD\n")
print("| 방법 | 지표 | " + " | ".join(str(n) for _, n in CONDS) + " |")
print("|---|---|" + "---|" * len(CONDS))
for ax, (title, fn) in zip(axes.flat, panels):
    for k, m in enumerate(methods):
        mu, sd = [], []
        for c, _ in CONDS:
            v = [fn(t) for t in data[m][c]]
            mu.append(np.mean(v) if v else np.nan)
            sd.append(np.std(v, ddof=1) if len(v) > 1 else 0.0)
        off = (k - (len(methods) - 1) / 2) * 0.06
        ax.errorbar(xs + off, mu, yerr=sd, color=COLORS.get(m), marker=MARK.get(m, "o"), lw=2.2, ms=7,
                    capsize=4, mec="white", label=m)
        print(f"| {m} | {title} | " + " | ".join(f"{a:.3f}±{b:.3f}" for a, b in zip(mu, sd)) + " |")
    ax.set_title(title, loc="left", fontsize=14, fontweight="bold")
    ax.set_xticks(xs)
    ax.set_xticklabels([str(n) for _, n in CONDS])
    ax.grid(axis="y", alpha=0.3)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
for ax in axes[1]:
    ax.set_xlabel("TUM training images (others fixed at 1,000 per class)")
h, l = axes[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=len(methods), frameon=False, fontsize=12)
n_seeds = len(data[methods[0]][CONDS[0][0]])
fig.text(0.5, 0.01, f"test set · mean ± 1 SD over {n_seeds} training seeds · ResNet-18 · {tag}",
         ha="center", color="gray")
fig.tight_layout(rect=(0, 0.03, 1, 0.95))
p1 = os.path.join(root, f"team_lines_{tag}.png")
fig.savefig(p1, dpi=150)
plt.close(fig)

# ---- 클래스별 recall 표 ----
fig, axes = plt.subplots(len(methods), 1, figsize=(12, 3.4 * len(methods)))
axes = np.atleast_1d(axes)
for ax, m in zip(axes, methods):
    M = np.array([[np.mean([t["recall_per_class"][j] for t in data[m][c]]) * 100 if data[m][c] else np.nan
                   for j in range(len(CLASSES))] for c, _ in CONDS[::-1]])
    ax.imshow(M, cmap="Blues", vmin=40, vmax=100, aspect="auto")
    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            ax.text(j, i, f"{M[i, j]:.1f}", ha="center", va="center", fontsize=10,
                    color="white" if M[i, j] > 80 else "black")
    ax.set_xticks(range(len(CLASSES)))
    ax.set_xticklabels(CLASSES)
    ax.set_yticks(range(len(CONDS)))
    ax.set_yticklabels([f"{c}  (TUM {n})" for c, n in CONDS[::-1]])
    ax.set_title(f"{m} — per-class recall (%), colour scale 40-100", loc="left", fontsize=13, fontweight="bold")
fig.text(0.5, 0.005, f"test set · mean over training seeds · {tag}", ha="center", color="gray")
fig.tight_layout(rect=(0, 0.02, 1, 1))
p2 = os.path.join(root, f"team_heatmap_{tag}.png")
fig.savefig(p2, dpi=150)
plt.close(fig)
print(f"\n그래프 저장: {p1}, {p2}")
