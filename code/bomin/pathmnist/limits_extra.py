"""Perplexity 검토(10/15) 후속 분석. 학습 없이 저장된 결과만 읽는다. capstone 폴더에서 실행.

사용: python limits_extra.py
출력: 화면 + results/limits_extra.md

1. (C5) PathMNIST ECE를 temperature scaling 전/후로 비교 -> LDAM-DRW 보정 문제가 s 배율(온도) 때문인지 분리
   T는 val NLL을 최소화하는 값(0.05~20 격자), test에는 고른 T만 적용
2. (C9) val vs test 클래스별 recall (F1은 클래스 비율에 의존하므로 recall로 다시 확인)
3. (C7) CIFAR ARCE 붕괴 run의 epoch별 순서: val 정확도 -> 최저 F1 클래스 -> 그 클래스 gamma -> beta
4. (C3) 같은 A1 프로토콜 안에서 CE+사후 LA vs ARCE vs LDAM-DRW
"""
import glob
import json
import os

import numpy as np

out = []
P = out.append
CLS = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]


def softmax(z):
    z = z - z.max(1, keepdims=True); p = np.exp(z); return p / p.sum(1, keepdims=True)


def ece(p, y, bins=15):
    conf, pred = p.max(1), p.argmax(1); e = 0.0
    for lo, hi in zip(np.linspace(0, 1, bins + 1)[:-1], np.linspace(0, 1, bins + 1)[1:]):
        k = (conf > lo) & (conf <= hi)
        if k.any():
            e += k.mean() * abs((pred[k] == y[k]).mean() - conf[k].mean())
    return e


def nll(p, y):
    return -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None)).mean()


# ---------------------------------------------------------------- 1
P("# Perplexity 검토 후속 분석\n")
P("## 1. ECE: temperature scaling 전/후 (PathMNIST, e30_logits, seed 평균)\n")
P("| 조건 | 방법 | n | ECE 원래 | val로 고른 T | ECE T 적용 후 |")
P("|---|---|---|---|---|---|")
Ts = np.exp(np.linspace(np.log(0.05), np.log(20), 120))
groups = {}
for f in sorted(glob.glob("results/e30_logits/*/*/seed*.npz")):
    groups.setdefault((f.split(os.sep)[-3], f.split(os.sep)[-2]), []).append(np.load(f))
for (cond, m), packs in sorted(groups.items()):
    rows = []
    for d in packs:
        zv, yv, zt, yt = d["val_logits"], d["val_y"], d["test_logits"], d["test_y"]
        T = Ts[int(np.argmin([nll(softmax(zv / t), yv) for t in Ts]))]
        rows.append([ece(softmax(zt), yt), T, ece(softmax(zt / T), yt)])
    a = np.mean(rows, 0)
    P(f"| {cond} | {m} | {len(rows)} | {a[0]:.3f} | {a[1]:.2f} | {a[2]:.3f} |")

# ---------------------------------------------------------------- 2
P("\n## 2. val vs test 클래스별 recall (best 모델, e30_team, seed 평균)\n")
for cond in ("tum_0050", "balanced_1000"):
    for m in ("ce-cos", "ldam_drw", "arce-cos"):
        rs = [json.load(open(f)) for f in sorted(glob.glob(f"results/e30_team/{cond}/{m}/seed*.json"))]
        if not rs:
            continue
        v = np.mean([r["best"]["val"]["recall_per_class"] for r in rs], 0)
        t = np.mean([r["best"]["test"]["recall_per_class"] for r in rs], 0)
        P(f"**{cond} / {m}** (n={len(rs)})\n")
        P("| | " + " | ".join(CLS) + " |")
        P("|---|" + "---|" * 9)
        P("| val recall | " + " | ".join(f"{x:.3f}" for x in v) + " |")
        P("| test recall | " + " | ".join(f"{x:.3f}" for x in t) + " |\n")

# ---------------------------------------------------------------- 3
P("## 3. CIFAR ARCE 붕괴 run: epoch별 순서 (130~170)\n")
P("gamma는 그 epoch의 F1로 계산되어 다음 epoch 학습에 쓰인다.\n")
for n in ["A1_ARCE_s2", "A1_ARCE_fb20_s2", "A1_ARCE_fb5_s0", "A1_ARCE_s0"]:
    f = f"lt_cifar/results_cifar/{n}.json"
    if not os.path.exists(f):
        continue
    r = json.load(open(f))
    P(f"**{n}**\n")
    P("| epoch | test 정확도 | val 정확도 | 최저 F1 클래스(F1) | 그 클래스 gamma | gamma 최대 | beta |")
    P("|---|---|---|---|---|---|---|")
    for h in r["history"][129:170]:
        f1 = np.array(h["feedback_f1"]); g = np.array(h["gamma"]); k = int(f1.argmin())
        P(f"| {h['epoch']} | {h['test_acc']:.1f} | {h['val_acc']:.1f} | {k} ({f1[k]:.2f}) | {g[k]:.2f} | {g.max():.2f} | {h['beta']} |")
    P("")

# ---------------------------------------------------------------- 4
P("## 4. 같은 A1 프로토콜 안 비교 (CIFAR, 오류율 %, 마지막 epoch / val 선택)\n")
P("| 방법 | n | 마지막 epoch | val 선택 | 사후 LA(tau=1, 마지막 epoch 모델) |")
P("|---|---|---|---|---|")
for g in ["A1_CE", "A1_LDAMDRW", "A1_ARCE", "A1_ARCEonlyn", "A1_CDB"]:
    rs = [json.load(open(f)) for f in sorted(glob.glob(f"lt_cifar/results_cifar/{g}_s*.json"))]
    if not rs:
        continue
    def ms(v): v = np.array(v); return f"{v.mean():.2f}±{v.std(ddof=1):.2f}" if len(v) > 1 else f"{v.mean():.2f}"
    P(f"| {g} | {len(rs)} | {ms([100 - r['last_acc'] for r in rs])} | {ms([100 - r['val_selected_test_acc'] for r in rs])} | "
      f"{ms([100 - r['posthoc_la_acc'] for r in rs])} |")

# ---------------------------------------------------------------- 5 (Perplexity 5차)
P("\n## 5. ARCE 전체 vs only_n, seed별 짝 비교 (CIFAR, 정확도 %, 원시 JSON에서 계산)\n")
try:
    from scipy import stats
except ImportError:
    stats = None
A = {os.path.basename(f)[len("A1_ARCE_"):-5]: json.load(open(f)) for f in glob.glob("lt_cifar/results_cifar/A1_ARCE_s*.json")}
B = {os.path.basename(f)[len("A1_ARCEonlyn_"):-5]: json.load(open(f)) for f in glob.glob("lt_cifar/results_cifar/A1_ARCEonlyn_s*.json")}
seeds = sorted(set(A) & set(B), key=lambda s: int(s[1:]))
if seeds:
    P("| seed | 전체 마지막 | only_n 마지막 | 차이 | 전체 val선택 | only_n val선택 | 차이 | 전체 붕괴? |")
    P("|---|---|---|---|---|---|---|---|")
    dl, dv, col = [], [], []
    for s in seeds:
        a, b = A[s], B[s]
        c = a["val_selected_test_acc"] - a["last_acc"] > 10
        dl.append(a["last_acc"] - b["last_acc"]); dv.append(a["val_selected_test_acc"] - b["val_selected_test_acc"]); col.append(c)
        P(f"| {s} | {a['last_acc']:.2f} | {b['last_acc']:.2f} | {dl[-1]:+.2f} | {a['val_selected_test_acc']:.2f} | "
          f"{b['val_selected_test_acc']:.2f} | {dv[-1]:+.2f} | {'예' if c else ''} |")

    def summ(d, name):
        d = np.array(d)
        s = f"- {name}: n={len(d)}, 평균 {d.mean():+.2f}, 중앙값 {np.median(d):+.2f}"
        if stats is not None and len(d) > 1:
            h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
            s += f", 95% CI [{d.mean() - h:+.2f}, {d.mean() + h:+.2f}]"
        P(s)
    P("")
    summ(dl, "마지막 epoch, 전체 seed")
    summ([x for x, c in zip(dl, col) if not c], "마지막 epoch, 붕괴 seed 제외(조건부·탐색적)")
    summ(dv, "val 선택 checkpoint, 전체 seed")

# ---------------------------------------------------------------- 6 (Perplexity 5차)
P("\n## 6. PathMNIST TUM 50장: seed별 ECE / NLL / Brier (test, 보정 전)\n")
P("| 방법 | seed | ECE | NLL | Brier |")
P("|---|---|---|---|---|")
for f in sorted(glob.glob("results/e30_logits/tum_0050/*/seed*.npz")):
    d = np.load(f)
    p, y = softmax(d["test_logits"]), d["test_y"]
    oh = np.eye(p.shape[1])[y]
    P(f"| {f.split(os.sep)[-2]} | {os.path.basename(f)[4:-4]} | {ece(p, y):.3f} | {nll(p, y):.3f} | {((p - oh) ** 2).sum(1).mean():.3f} |")

text = "\n".join(out)
print(text)
open("results/limits_extra.md", "w").write(text + "\n")
print("\n저장: results/limits_extra.md")
