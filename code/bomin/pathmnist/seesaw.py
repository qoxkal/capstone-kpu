"""시소 효과 분석: TUM을 살리느라 다른 8개 클래스가 손해를 봤는가?

사용: python seesaw.py [results] [scratch_basic]
출력: 화면 + results/seesaw.md
  1) 조건별: TUM recall vs 나머지 8개 클래스 recall/precision/F1, CE 대비 변화(Δ)
  2) TUM을 놓치면 어디로 가나 / 무엇이 TUM으로 잘못 들어오나 (정규화 confusion matrix)
  3) 클래스별 recall의 CE 대비 변화 (가장 희소한 조건)
  4) TUM F1 차이의 Welch t-검정 (seed 5개)
test 값은 모두 best-val checkpoint 기준.
"""
import glob
import json
import os
import sys

import numpy as np
from scipy.stats import ttest_ind

root = sys.argv[1] if len(sys.argv) > 1 else "results"
tag = sys.argv[2] if len(sys.argv) > 2 else "scratch_basic"
C = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]
TUM = 8
OTH = list(range(8))
CONDS = ["balanced_1000", "tum_0500", "tum_0200", "tum_0100", "tum_0050"]
METHODS = ["ce", "ldam_drw", "arce"]

data = {}
for cond in CONDS:
    for m in METHODS:
        runs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(root, tag, cond, m, "seed*.json")))]
        runs = [r["best"]["test"] for r in runs if "test" in r["best"]]
        if runs:
            data[(cond, m)] = runs

out = []
P = out.append


def arr(runs, key, idx):
    return np.array([[r[key][i] for i in idx] for r in runs])   # (seed, class)


def f(x):
    return f"{np.mean(x):.3f}±{np.std(x):.3f}"


def d(x, base):
    v = np.mean(x) - np.mean(base)
    return f"{v:+.3f}"


# 0) 공식 벤치마크와 비교용 test accuracy / AUROC
P("## 0. test Accuracy / Macro-AUROC (MedMNIST v2 ResNet-18(224): ACC 0.909, AUC 0.989 — 전체 train 89,996장)\n")
P("| 조건 | 방법 | ACC | AUROC |")
P("|---|---|---|---|")
for cond in CONDS:
    for m in METHODS:
        if (cond, m) in data:
            rs = data[(cond, m)]
            P(f"| {cond} | {m} | {f([r['acc'] for r in rs])} | {f([r['macro_auroc'] for r in rs])} |")
P("")

# 1) 조건별 시소 표
P("## 1. TUM vs 나머지 8개 클래스 (CE 대비 변화)\n")
P("| 조건 | 방법 | TUM recall | 나머지 recall 평균 | 나머지 precision 평균 | 나머지 F1 평균 | 나머지 중 최저 recall | ΔTUM recall | Δ나머지 recall | Δ나머지 F1 |")
P("|---|---|---|---|---|---|---|---|---|---|")
for cond in CONDS:
    if (cond, "ce") not in data:
        continue
    base = data[(cond, "ce")]
    b_tr = arr(base, "recall_per_class", [TUM])[:, 0]
    b_or = arr(base, "recall_per_class", OTH).mean(1)
    b_of = arr(base, "f1_per_class", OTH).mean(1)
    for m in METHODS:
        if (cond, m) not in data:
            continue
        rs = data[(cond, m)]
        tr = arr(rs, "recall_per_class", [TUM])[:, 0]
        orc = arr(rs, "recall_per_class", OTH)
        op = arr(rs, "precision_per_class", OTH).mean(1)
        of = arr(rs, "f1_per_class", OTH).mean(1)
        delta = "" if m == "ce" else f" {d(tr, b_tr)} | {d(orc.mean(1), b_or)} | {d(of, b_of)} |"
        P(f"| {cond} | {m} | {f(tr)} | {f(orc.mean(1))} | {f(op)} | {f(of)} | {f(orc.min(1))} |" +
          (delta if delta else " - | - | - |"))
P("")

# 2) confusion: TUM이 어디로 새고, 무엇이 TUM으로 들어오나
P("## 2. TUM 오분류 흐름 (정규화 confusion matrix, seed 평균)\n")
P("| 조건 | 방법 | 놓친 TUM이 간 곳 (비율 상위 2) | TUM으로 잘못 예측된 클래스 (그 클래스 중 비율, 상위 2) |")
P("|---|---|---|---|")
for cond in CONDS:
    for m in METHODS:
        rs = data.get((cond, m))
        if not rs or "confusion_norm" not in rs[0]:
            continue
        cm = np.mean([np.array(r["confusion_norm"]) for r in rs], 0)
        row = [(cm[TUM, j], C[j]) for j in OTH]
        col = [(cm[i, TUM], C[i]) for i in OTH]
        row.sort(reverse=True)
        col.sort(reverse=True)
        P(f"| {cond} | {m} | " + ", ".join(f"{n} {v:.3f}" for v, n in row[:2]) + " | " +
          ", ".join(f"{n} {v:.3f}" for v, n in col[:2]) + " |")
P("")

# 3) 가장 희소한 조건에서 클래스별 recall 변화
sparse = "tum_0050"
if (sparse, "ce") in data:
    P(f"## 3. {sparse}: 클래스별 test recall (CE 대비 변화)\n")
    P("| 클래스 | CE | LDAM-DRW (Δ) | ARCE (Δ) |")
    P("|---|---|---|---|")
    base = arr(data[(sparse, "ce")], "recall_per_class", range(9))
    for j, n in enumerate(C):
        cells = [f"{base[:, j].mean():.3f}"]
        for m in ["ldam_drw", "arce"]:
            if (sparse, m) in data:
                x = arr(data[(sparse, m)], "recall_per_class", range(9))[:, j]
                cells.append(f"{x.mean():.3f} ({x.mean() - base[:, j].mean():+.3f})")
        P(f"| {n} | " + " | ".join(cells) + " |")
    P("")

# 4) 통계 검정
P("## 4. TUM F1 차이 Welch t-검정 (seed 5개, p<0.05면 우연이 아닐 가능성이 높음)\n")
P("| 조건 | ARCE vs CE (p) | ARCE vs LDAM-DRW (p) | LDAM-DRW vs CE (p) |")
P("|---|---|---|---|")
for cond in CONDS:
    def tf(m):
        return arr(data[(cond, m)], "f1_per_class", [TUM])[:, 0] if (cond, m) in data else None
    a, l, c = tf("arce"), tf("ldam_drw"), tf("ce")
    cells = []
    for x, y in [(a, c), (a, l), (l, c)]:
        if x is None or y is None:
            cells.append("-")
        else:
            cells.append(f"{np.mean(x) - np.mean(y):+.3f} (p={ttest_ind(x, y, equal_var=False).pvalue:.3f})")
    P(f"| {cond} | " + " | ".join(cells) + " |")

text = "\n".join(out)
print(text)
path = os.path.join(root, "seesaw.md")
open(path, "w").write(text + "\n")
print(f"\n저장: {path}")
