"""한계 검증 분석 (PathMNIST). 학습 없이 저장된 결과만 읽는다.

사용: python limits_analysis.py [results] [e30_team] [e30_logits]
출력: 화면 + results/limits_analysis.md

A2. ARCE 수식 한계 확인
    - beta가 처음 1이 된 평가 시점 vs 수식 예측 (전환 비율 = (1 - 평균 F1)^1.25)
    - 마지막 gamma: TUM vs 나머지, 그 비가 '장수 항'과 'F1 항' 중 어디서 오는지
B.  val(같은 환자) vs test(다른 환자) 클래스별 F1 차이 -> F1 피드백이 test의 어려움을 못 보는지
L3. (--save_logits로 돌린 결과가 있을 때) 확률 보정 ECE와 사후 Logit Adjustment
    - 사후 LA: test logits - tau * log(train 클래스 비율). tau=1 고정, 그리고 val에서 고른 tau.
"""
import glob
import json
import os
import sys

import numpy as np
from sklearn.metrics import f1_score

root = sys.argv[1] if len(sys.argv) > 1 else "results"
tag = sys.argv[2] if len(sys.argv) > 2 else "e30_team"
ltag = sys.argv[3] if len(sys.argv) > 3 else "e30_logits"
CLS = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]
TUM = 8
CONDS = ["tum_0050", "tum_0100", "tum_0200", "tum_0500", "balanced_1000"]
out = []
P = out.append


def load(t, cond, m):
    return [(os.path.basename(f)[4:-5], json.load(open(f)))
            for f in sorted(glob.glob(os.path.join(root, t, cond, m, "seed*.json")))]


# ------------------------------------------------------------------ A2
P(f"# 한계 검증 분석 ({root}/{tag})\n")
P("## A2. ARCE: beta 전환 시점과 gamma\n")
P("예측: beta = floor((e/E)^0.8 + 평균 F1) 이므로 전환 비율 e/E ≥ (1 - 평균 F1)^1.25.\n")
P("| 조건 | 방법 | seed | 전환 평가 e/E | 그때 val 평균 F1 | 예측 비율 | 실제 비율 | 마지막 gamma TUM | 마지막 gamma 나머지 평균 | TUM:나머지 비 | 그중 장수 항 | 그중 F1 항 |")
P("|---|---|---|---|---|---|---|---|---|---|---|---|")
for cond in CONDS:
    for m in ("arce", "arce-cos"):
        for seed, r in load(tag, cond, m):
            H = [h for h in r["history"] if h.get("loss_state")]
            if not H:
                continue
            E = H[0]["loss_state"]["E"]
            sw = next((h for h in H if h["loss_state"]["beta"] == 1), None)
            last = H[-1]
            g = np.array(last["loss_state"]["gamma"])
            n = np.array(r["cls_num"], dtype=float)
            f = np.clip(np.array(last["val"]["f1_per_class"]), 0.01, None)
            p = last["loss_state"]["e"] / E
            others = [c for c in range(len(n)) if c != TUM]
            n_term = np.mean((n[others] / n[TUM]) ** p)          # 장수만으로 생기는 비
            f_term = np.mean((f[others] / f[TUM]) ** p)          # F1만으로 생기는 비
            if sw:
                F = float(np.mean(sw["val"]["f1_per_class"]))
                e = sw["loss_state"]["e"]
                P(f"| {cond} | {m} | {seed} | {e}/{E} | {F:.3f} | {(1 - F) ** 1.25:.3f} | {e / E:.3f} | "
                  f"{g[TUM]:.3f} | {g[others].mean():.3f} | {g[TUM] / g[others].mean():.1f} | {n_term:.2f} | {f_term:.3f} |")
            else:
                P(f"| {cond} | {m} | {seed} | 전환 없음 | - | - | - | {g[TUM]:.3f} | {g[others].mean():.3f} | "
                  f"{g[TUM] / g[others].mean():.1f} | {n_term:.2f} | {f_term:.3f} |")
P("\n장수 항·F1 항 = TUM 대비 나머지 클래스의 (n 비)^(e/E), (F1 비)^(e/E) 평균. 1에 가까울수록 그 항이 가중치에 기여하지 않는다.\n")

# ------------------------------------------------------------------ B
P("## B. val(같은 환자) vs test(다른 환자) 클래스별 F1 (best 모델, seed 평균)\n")
for cond in ("tum_0050", "balanced_1000"):
    for m in ("ce", "ce-cos", "ldam_drw", "arce-cos"):
        rs = load(tag, cond, m)
        if not rs:
            continue
        v = np.mean([r["best"]["val"]["f1_per_class"] for _, r in rs], axis=0)
        t = np.mean([r["best"]["test"]["f1_per_class"] for _, r in rs], axis=0)
        P(f"**{cond} / {m}** (n={len(rs)})\n")
        P("| | " + " | ".join(CLS) + " |")
        P("|---|" + "---|" * len(CLS))
        P("| val F1 | " + " | ".join(f"{x:.3f}" for x in v) + " |")
        P("| test F1 | " + " | ".join(f"{x:.3f}" for x in t) + " |")
        P("| 차이 | " + " | ".join(f"{b - a:+.3f}" for a, b in zip(v, t)) + " |\n")


# ------------------------------------------------------------------ L3
def ece(z, y, bins=15):
    z = z - z.max(1, keepdims=True); p = np.exp(z); p /= p.sum(1, keepdims=True)
    conf, pred = p.max(1), p.argmax(1)
    e = 0.0
    for lo, hi in zip(np.linspace(0, 1, bins + 1)[:-1], np.linspace(0, 1, bins + 1)[1:]):
        k = (conf > lo) & (conf <= hi)
        if k.any():
            e += k.mean() * abs((pred[k] == y[k]).mean() - conf[k].mean())
    return e


def scores(pred, y):
    f = f1_score(y, pred, labels=list(range(9)), average=None, zero_division=0)
    rec = (pred[y == TUM] == TUM).mean()
    return f.mean(), f[TUM], rec


npz = sorted(glob.glob(os.path.join(root, ltag, "*", "*", "seed*.npz")))
P(f"## L3. 확률 보정(ECE)과 사후 Logit Adjustment ({root}/{ltag})\n")
if not npz:
    P("아직 logits 결과 없음 (--save_logits --tag e30_logits 로 돌린 뒤 다시 실행)\n")
else:
    P("| 조건 | 방법 | n | test ECE | Macro-F1 | TUM F1 | TUM recall | +LA(tau=1) Macro-F1 | TUM F1 | TUM recall | val로 고른 tau | +LA(tau*) Macro-F1 | TUM F1 | TUM recall |")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    groups = {}
    for f in npz:
        cond, m = f.split(os.sep)[-3], f.split(os.sep)[-2]
        groups.setdefault((cond, m), []).append(np.load(f))
    taus = np.round(np.arange(0, 2.01, 0.1), 2)
    for (cond, m), packs in sorted(groups.items(), key=lambda kv: (CONDS.index(kv[0][0]) if kv[0][0] in CONDS else 9, kv[0][1])):
        rows = []
        for d in packs:
            logp = np.log(d["cls_num"] / d["cls_num"].sum())
            zt, yt, zv, yv = d["test_logits"], d["test_y"], d["val_logits"], d["val_y"]
            base = scores(zt.argmax(1), yt)
            la1 = scores((zt - logp).argmax(1), yt)
            best_tau = taus[int(np.argmax([scores((zv - t * logp).argmax(1), yv)[0] for t in taus]))]
            la_s = scores((zt - best_tau * logp).argmax(1), yt)
            rows.append([ece(zt, yt), *base, *la1, best_tau, *la_s])
        a = np.array(rows).mean(0)
        P(f"| {cond} | {m} | {len(rows)} | {a[0]:.3f} | {a[1]:.3f} | {a[2]:.3f} | {a[3]:.3f} | {a[4]:.3f} | {a[5]:.3f} | "
          f"{a[6]:.3f} | {a[7]:.2f} | {a[8]:.3f} | {a[9]:.3f} | {a[10]:.3f} |")
    P("\ntau*는 val Macro-F1이 가장 높은 값(0~2, 0.1 간격). test는 고른 뒤 한 번만 계산.\n")

text = "\n".join(out)
print(text)
open(os.path.join(root, "limits_analysis.md"), "w").write(text + "\n")
print(f"\n저장: {root}/limits_analysis.md")
