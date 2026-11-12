"""confusion.py가 만든 CSV로 그림을 그린다 (내 컴퓨터에서, 학습·서버 불필요).

  python code/bomin/ext_val/plot_confusion.py --csv reports/bomin/confusion/confusion_ext_val.csv \
      --cond tum_0050 --out reports/bomin/confusion/tum_0050_ext_val.png
그림 글자는 영어(클래스 약어)만 써서 한글 글꼴이 없어도 된다.
"""
import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

CLASSES = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]
LABEL = {("ce", "P2-cos"): "CE", ("ce_drw", "P2-cos"): "CE+DRW", ("ldam_drw", "P2-cos"): "LDAM-DRW",
         ("ldam_drw", "P2-cos-sj-strong"): "LDAM-DRW + stain", ("balanced_softmax", "P2-cos"): "Balanced Softmax",
         ("balanced_softmax", "P2-cos-sj-strong"): "Balanced Softmax + stain"}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", required=True)
    p.add_argument("--cond", default="tum_0050")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    mats = {}
    with open(a.csv, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["cond"] != a.cond:
                continue
            key = (r["method"], r["protocol"])
            mats.setdefault(key, np.zeros((9, 9)))[CLASSES.index(r["true"])] = [float(r[f"pred_{c}"]) for c in CLASSES]
    keys = [k for k in LABEL if k in mats] + sorted(k for k in mats if k not in LABEL)
    fig, axes = plt.subplots(1, len(keys), figsize=(4.2 * len(keys), 4.4), squeeze=False)
    for ax, k in zip(axes[0], keys):
        m = mats[k]
        ax.imshow(m, cmap="Blues", vmin=0, vmax=100)
        for i in range(9):
            for j in range(9):
                if m[i, j] >= 1:
                    ax.text(j, i, f"{m[i, j]:.0f}", ha="center", va="center", fontsize=7,
                            color="white" if m[i, j] > 60 else "black")
        ax.set_xticks(range(9), CLASSES, rotation=90, fontsize=7)
        ax.set_yticks(range(9), CLASSES, fontsize=7)
        ax.set_xlabel("predicted")
        ax.set_ylabel("true")
        ax.set_title(f"{LABEL.get(k, k[0] + ' ' + k[1])}\n{a.cond}, ext_val, row %", fontsize=9)
    fig.tight_layout()
    fig.savefig(a.out, dpi=150)
    print("saved", a.out)


if __name__ == "__main__":
    main()
