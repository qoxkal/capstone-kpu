"""ARCE 분석 실험 비교: ARCE의 어느 부분이 효과를 내는가 + DEB 손해의 원인 확인.

사용: python ablation.py [results] [scratch_basic]
출력: 화면 + results/ablation.md
  1) 조건별: CE / LDAM-DRW / ARCE / ARCE 분석 모드 4개 — TUM 지표와 나머지 클래스(시소) 지표
  2) 클래스별 test recall (CE 대비 변화) — DEB, STR 등이 어느 모드에서 떨어지나
  3) ARCE 계열의 학습 마지막 gamma (클래스별, seed 평균) + beta가 1로 바뀐 시점
  4) CE의 클래스별 val F1 vs test F1 — val에서 쉬워 보여도 test에서 어려운 클래스가 있나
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
TUM, DEB, STR = 8, 2, 7
OTH = list(range(8))
CONDS = ["tum_0050", "tum_0100"]
METHODS = ["ce", "ldam_drw", "arce", "arce-only_n", "arce-only_f1", "arce-no_beta", "arce-fixed_exp"]
DESC = {"ce": "기준선", "ldam_drw": "비교 축", "arce": "전체 ARCE",
        "arce-only_n": "샘플 수만 (F1 뺌)", "arce-only_f1": "F1만 (샘플 수 뺌)",
        "arce-no_beta": "처음부터 가중치 적용", "arce-fixed_exp": "지수 1 고정"}

runs = {}
for cond in CONDS:
    for m in METHODS:
        rs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(root, tag, cond, m, "seed*.json")))]
        rs = [r for r in rs if "test" in r["best"]]
        if rs:
            runs[(cond, m)] = rs

out = []
P = out.append


def T(rs, key):
    return np.array([r["best"]["test"][key] for r in rs])


def ms(x):
    return f"{np.mean(x):.3f}±{np.std(x):.3f}"


# 1) 요약 표
P("## 1. ARCE 분석 모드 비교 (test, seed 5개 평균±표준편차)\n")
P("| 조건 | 방법 | 설명 | Macro-F1 | TUM F1 | TUM recall | TUM precision | 나머지 recall 평균 | 나머지 최저 recall | TUM F1 vs 전체 ARCE (p) |")
P("|---|---|---|---|---|---|---|---|---|---|")
for cond in CONDS:
    full = runs.get((cond, "arce"))
    for m in METHODS:
        rs = runs.get((cond, m))
        if not rs:
            continue
        rec = T(rs, "recall_per_class")
        f1 = T(rs, "f1_per_class")
        pr = T(rs, "precision_per_class")
        if full is not None and m != "arce":
            x, y = f1[:, TUM], T(full, "f1_per_class")[:, TUM]
            pv = f"{x.mean() - y.mean():+.3f} (p={ttest_ind(x, y, equal_var=False).pvalue:.3f})"
        else:
            pv = "-"
        P(f"| {cond} | {m} | {DESC[m]} | {ms(T(rs, 'macro_f1'))} | {ms(f1[:, TUM])} | {ms(rec[:, TUM])} | "
          f"{ms(pr[:, TUM])} | {ms(rec[:, OTH].mean(1))} | {ms(rec[:, OTH].min(1))} | {pv} |")
P("")

# 2) 클래스별 recall
for cond in CONDS:
    if (cond, "ce") not in runs:
        continue
    P(f"## 2. {cond}: 클래스별 test recall (괄호는 CE 대비 변화)\n")
    ms_ = [m for m in METHODS if (cond, m) in runs]
    P("| 클래스 | " + " | ".join(ms_) + " |")
    P("|---|" + "---|" * len(ms_))
    base = T(runs[(cond, "ce")], "recall_per_class").mean(0)
    for j, n in enumerate(C):
        cells = []
        for m in ms_:
            v = T(runs[(cond, m)], "recall_per_class").mean(0)[j]
            cells.append(f"{v:.3f}" if m == "ce" else f"{v:.3f} ({v - base[j]:+.3f})")
        P(f"| {n} | " + " | ".join(cells) + " |")
    P("")

# 3) gamma
P("## 3. ARCE 계열: 학습 마지막 시점 클래스별 gamma (seed 평균) / beta가 1로 바뀐 평가 번호\n")
P("| 조건 | 방법 | beta=1 시작(e/E) | " + " | ".join(C) + " |")
P("|---|---|---|" + "---|" * len(C))
for cond in CONDS:
    for m in METHODS:
        if not m.startswith("arce") or (cond, m) not in runs:
            continue
        gs, starts = [], []
        for r in runs[(cond, m)]:
            st = [h["loss_state"] for h in r["history"] if "loss_state" in h]
            if not st:
                continue
            gs.append(st[-1]["gamma"])
            on = [s["e"] for s in st if s["beta"] == 1]
            starts.append(on[0] if on else np.nan)
            E = st[-1]["E"]
        if not gs:
            continue
        g = np.mean(gs, 0)
        P(f"| {cond} | {m} | {np.nanmean(starts):.1f}/{E} | " + " | ".join(f"{v:.3f}" for v in g) + " |")
P("")

# 4) val vs test F1
P("## 4. CE의 클래스별 F1: validation(best 시점) vs test — 차이가 큰 클래스는 val만 보고 '쉽다'고 오판되기 쉬움\n")
P("| 조건 | " + " | ".join(C) + " |")
P("|---|" + "---|" * len(C))
for cond in CONDS:
    if (cond, "ce") not in runs:
        continue
    rs = runs[(cond, "ce")]
    vf = np.mean([r["best"]["val"]["f1_per_class"] for r in rs], 0)
    tf = T(rs, "f1_per_class").mean(0)
    P(f"| {cond} val | " + " | ".join(f"{v:.3f}" for v in vf) + " |")
    P(f"| {cond} test | " + " | ".join(f"{v:.3f}" for v in tf) + " |")
    P(f"| {cond} 차이 | " + " | ".join(f"{a - b:+.3f}" for a, b in zip(tf, vf)) + " |")

text = "\n".join(out)
print(text)
path = os.path.join(root, "ablation.md")
open(path, "w").write(text + "\n")
print(f"\n저장: {path}")
