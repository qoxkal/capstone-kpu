"""results_cifar/*.json 집계 -> 화면 + results_cifar/summary.md

사용: python aggregate_cifar.py [results_cifar]
- 이름 끝의 _s0/_s1/_s2(seed)를 묶어 평균±표준편차.
- 오류율(error) = 100 - 정확도 (논문 Table 2 형식). last = 마지막 epoch, best = 공식 코드식(test로 고른 최고값).
- few = 학습 이미지 100장 미만 클래스의 평균 정확도.
- 기준 방법(CE) 대비 차이: 같은 seed끼리 뺀 값의 평균과 95% 신뢰구간.
"""
import glob
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np
from scipy import stats

root = sys.argv[1] if len(sys.argv) > 1 else "results_cifar"
runs = defaultdict(dict)
for f in sorted(glob.glob(os.path.join(root, "*.json"))):
    name = os.path.basename(f)[:-5]
    if name.startswith("smoke"):
        continue
    m = re.match(r"(.+)_s(\d+)$", name)
    if not m:
        continue
    runs[m.group(1)][int(m.group(2))] = json.load(open(f))


def few_acc(r):
    n = np.array(r["cls_num_list"]); a = np.array(r["last_per_class_acc"])
    return float(a[n < 100].mean() * 100) if (n < 100).any() else float("nan")


METRICS = [("last_err", lambda r: 100 - r["last_acc"]),
           ("best_err(test선택)", lambda r: 100 - r["best_acc_on_test"]),
           ("val선택_err", lambda r: 100 - r["val_selected_test_acc"] if "val_selected_test_acc" in r else float("nan")),
           ("사후LA_err", lambda r: 100 - r["posthoc_la_acc"]),
           ("few_acc", few_acc),
           ("macroF1", lambda r: r["last_macro_f1"]),
           ("ECE", lambda r: r["last_ece"]),
           ("분", lambda r: r["minutes"])]


def ms(v):
    v = np.array([x for x in v if x == x])
    if len(v) == 0:
        return "-"
    return f"{v.mean():.2f}±{v.std(ddof=1):.2f}" if len(v) > 1 else f"{v.mean():.2f}"


out = []
P = out.append
P(f"# CIFAR 결과 ({root})\n")
P("| 설정 | n | " + " | ".join(m for m, _ in METRICS) + " |")
P("|---|---|" + "---|" * len(METRICS))
for g in sorted(runs):
    rs = runs[g]
    P(f"| {g} | {len(rs)} | " + " | ".join(ms([fn(r) for r in rs.values()]) for _, fn in METRICS) + " |")


def paired(base, other, fn):
    seeds = sorted(set(runs.get(base, {})) & set(runs.get(other, {})))
    if len(seeds) < 2:
        return "-"
    d = np.array([fn(runs[other][s]) - fn(runs[base][s]) for s in seeds])
    half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return f"{d.mean():+.2f} [{d.mean() - half:+.2f}, {d.mean() + half:+.2f}] (n={len(d)})"


P("\n## 같은 seed 짝 비교: 오류율 차이 (음수 = 기준보다 좋음), [95% 신뢰구간]\n")
err = METRICS[0][1]
for prefix, base in (("L1_", "L1_CE"), ("L2_", "L1_LDAMDRW"), ("A1_", "A1_CE")):
    others = [g for g in sorted(runs) if g.startswith(prefix) and g != base]
    if base in runs and others:
        P(f"기준 {base}")
        for g in others:
            P(f"- {g}: {paired(base, g, err)}")
        P("")
if "L1_CE" in runs:
    P("사후 Logit Adjustment(CE 모델) vs LDAM-DRW (오류율 차이, 음수 = LA가 좋음):")
    seeds = sorted(set(runs["L1_CE"]) & set(runs.get("L1_LDAMDRW", {})))
    if len(seeds) >= 2:
        d = np.array([(100 - runs["L1_CE"][s]["posthoc_la_acc"]) - (100 - runs["L1_LDAMDRW"][s]["last_acc"]) for s in seeds])
        half = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
        P(f"- {d.mean():+.2f} [{d.mean() - half:+.2f}, {d.mean() + half:+.2f}] (n={len(d)})\n")

P("## ARCE 기록 (A2: 수식 예측과 비교)\n")
P("| 설정 | seed | beta=1 처음 epoch | 그때 피드백 평균 F1 | 수식 예측 전환 비율 (1-F1)^1.25 | 마지막 gamma 최소/최대/평균 |")
P("|---|---|---|---|---|---|")
for g in sorted(runs):
    for s, r in sorted(runs[g].items()):
        H = [h for h in r["history"] if "beta" in h]
        if not H:
            continue
        sw = next((h for h in H if h["beta"] == 1), None)
        gl = np.array(H[-1]["gamma"])
        if sw:
            i = H.index(sw)
            fprev = np.mean(H[i - 1]["feedback_f1"]) if i > 0 else float("nan")
            # beta는 epoch e의 F1로 계산되므로 그 epoch의 F1을 쓴다
            fcur = np.mean(sw["feedback_f1"])
            P(f"| {g} | {s} | {sw['epoch']} / {len(H)} | {fcur:.3f} | {(1 - fcur) ** 1.25:.3f} (실제 {sw['epoch'] / len(H):.3f}) | "
              f"{gl.min():.3f} / {gl.max():.3f} / {gl.mean():.3f} |")
        else:
            P(f"| {g} | {s} | 전환 없음 | - | - | {gl.min():.3f} / {gl.max():.3f} / {gl.mean():.3f} |")

text = "\n".join(out)
print(text)
open(os.path.join(root, "summary.md"), "w").write(text + "\n")
print(f"\n저장: {root}/summary.md")
