"""ARCE 붕괴 개입 실험 집계.  사용: python aggregate_iv.py [results_iv]

판정 기준(실행 전에 정함, 두 가지를 따로 보고):
  급성 붕괴 = 충격 뒤 10 epoch 안의 test 정확도 최저값 < 40%
  지속 저하 = 마지막 정확도가 같은 seed ctrl보다 10%p 넘게 낮음
점검:
  - f004와 f004_off는 충격 epoch(141)까지 같은 계산이므로 그 epoch 정확도가 같아야 한다 (다르면 구현 문제)
  - ctrl과 ctrl_rep의 차이 = 결정론 재생이 얼마나 정확한지 (갈래 간 차이를 해석하는 기준)
"""
import glob
import json
import os
import sys

import numpy as np

root = sys.argv[1] if len(sys.argv) > 1 else "results_iv"
BR = ["ctrl", "ctrl_rep", "ctrl_off", "f024", "f004", "f004_off"]
out = []
P = out.append
P(f"# ARCE 개입 실험 ({root})\n")
P("정상 seed에서 고른 부모 상태에서 갈라진 갈래다. 독립 단위는 부모(seed) 수이며, 붕괴 빈도 추정에는 쓸 수 없다.\n")

seeds = sorted({os.path.basename(f).split("_")[1] for f in glob.glob(f"{root}/IV_s*_parent.json")},
               key=lambda s: int(s[1:]))
P("## 부모 상태 (충격 직전 epoch)\n")
P("| seed | epoch | test 정확도 | val 정확도 | 클래스 9 F1 | 클래스 9 gamma | beta |")
P("|---|---|---|---|---|---|---|")
for s in seeds:
    h = json.load(open(f"{root}/IV_{s}_parent.json"))["history"][-1]
    P(f"| {s} | {h['epoch']} | {h['test_acc']:.1f} | {h['val_acc']:.1f} | {h['feedback_f1'][9]:.2f} | {h['gamma'][9]:.2f} | {h['beta']} |")

P("\n## 갈래별 결과 (test 정확도 %)\n")
P("| seed | 갈래 | 충격 뒤 클래스 9 gamma | beta | 141 epoch | 10 epoch 안 최저 | 40% 미만 epoch 수 | 마지막 | ctrl 대비 | val 선택(141~) | 급성 붕괴 | 지속 저하 |")
P("|---|---|---|---|---|---|---|---|---|---|---|---|")
R = {}
for s in seeds:
    for b in BR:
        f = f"{root}/IV_{s}_{b}.json"
        if os.path.exists(f):
            R[(s, b)] = json.load(open(f))
summary = {b: [] for b in BR}
checks = []
for s in seeds:
    ctrl = R.get((s, "ctrl"))
    for b in BR:
        r = R.get((s, b))
        if r is None:
            continue
        iv = r["intervention"]; e0 = iv["from_epoch"]
        post = [h for h in r["history"] if h["epoch"] > e0]
        first, low = post[0]["test_acc"], min(h["test_acc"] for h in post[:10])
        n40 = sum(h["test_acc"] < 40 for h in post)
        vsel = max(post, key=lambda h: h["val_acc"])["test_acc"]
        d = r["last_acc"] - ctrl["last_acc"] if ctrl else float("nan")
        acute, pers = low < 40, (ctrl is not None and d < -10)
        g = iv["gamma_after"]
        summary[b].append((first, low, n40, r["last_acc"], vsel, acute, pers))
        P(f"| {s} | {b} | {g[9]:.2f} | {iv.get('beta_after')} | {first:.1f} | {low:.1f} | {n40} | {r['last_acc']:.2f} | "
          f"{d:+.2f} | {vsel:.2f} | {'예' if acute else ''} | {'예' if pers else ''} |")
    # 점검
    a, b2 = R.get((s, "f004")), R.get((s, "f004_off"))
    if a and b2:
        e0 = a["intervention"]["from_epoch"]
        x = next(h["test_acc"] for h in a["history"] if h["epoch"] == e0 + 1)
        y = next(h["test_acc"] for h in b2["history"] if h["epoch"] == e0 + 1)
        checks.append(f"- {s}: f004 vs f004_off 충격 epoch 정확도 {x:.2f} vs {y:.2f} -> {'같음 (정상)' if abs(x - y) < 1e-6 else '다름 (구현 확인 필요)'}")
    c, cr = R.get((s, "ctrl")), R.get((s, "ctrl_rep"))
    if c and cr:
        diff = [abs(h1["test_acc"] - h2["test_acc"]) for h1, h2 in zip(c["history"], cr["history"]) if h1["epoch"] > c["intervention"]["from_epoch"]]
        checks.append(f"- {s}: ctrl vs ctrl_rep 재생 차이 - 마지막 {abs(c['last_acc'] - cr['last_acc']):.2f}%p, epoch별 최대 {max(diff):.2f}%p")

P("\n## 점검\n")
P("\n".join(checks) if checks else "- (해당 갈래 없음)")

P("\n## 갈래별 요약 (부모 수 = n)\n")
P("| 갈래 | n | 급성 붕괴 | 지속 저하 | 141 epoch 평균 | 10 epoch 안 최저 평균 | 마지막 평균 | val 선택 평균 |")
P("|---|---|---|---|---|---|---|---|")
for b in BR:
    v = summary[b]
    if v:
        a = np.array([x[:5] for x in v], dtype=float).mean(0)
        P(f"| {b} | {len(v)} | {sum(x[5] for x in v)}/{len(v)} | {sum(x[6] for x in v)}/{len(v)} | {a[0]:.1f} | {a[1]:.1f} | {a[3]:.2f} | {a[4]:.2f} |")
P("\n참고: 원래 붕괴 run(s2)에서 관찰된 클래스 9 gamma는 5.7~6.8 (F1 0.04 시점).")
text = "\n".join(out)
print(text)
open(os.path.join(root, "summary_iv.md"), "w").write(text + "\n")
