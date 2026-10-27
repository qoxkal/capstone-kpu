"""ARCE 붕괴 개입 실험 집계.  사용: python aggregate_iv.py [results_iv]
판정 기준(실행 전에 정함, 따로 보고):
  급성 붕괴 = 충격 뒤 10 epoch 안의 test 정확도 최저값 < 40%
  지속 저하 = 마지막 정확도가 같은 seed ctrl보다 10%p 넘게 낮음
점검: f004와 f004_off는 충격 epoch 정확도가 같아야 함 / ctrl vs ctrl_rep 차이 = 재생 정확도
"""
import glob, json, os, sys
import numpy as np

root = sys.argv[1] if len(sys.argv) > 1 else "results_iv"
BR = ["ctrl", "ctrl_rep", "ctrl_off", "f024", "f004", "f004_off"]
out = []; P = out.append
P(f"# ARCE 개입 실험 ({root})\n")
seeds = sorted({os.path.basename(f).split("_")[1] for f in glob.glob(f"{root}/IV_s*_parent.json")}, key=lambda s: int(s[1:]))
P("## 부모 상태 (충격 직전)\n")
P("| seed | epoch | test | val | 클래스9 F1 | 클래스9 gamma | beta |")
P("|---|---|---|---|---|---|---|")
for s in seeds:
    h = json.load(open(f"{root}/IV_{s}_parent.json"))["history"][-1]
    P(f"| {s} | {h['epoch']} | {h['test_acc']:.1f} | {h['val_acc']:.1f} | {h['feedback_f1'][9]:.2f} | {h['gamma'][9]:.2f} | {h['beta']} |")
P("\n## 갈래별 결과 (test 정확도 %)\n")
P("| seed | 갈래 | 충격 뒤 클래스9 gamma | beta | 141 epoch | 10 epoch 안 최저 | 40% 미만 epoch 수 | 마지막 | ctrl 대비 | val 선택 | 급성 붕괴 | 지속 저하 |")
P("|---|---|---|---|---|---|---|---|---|---|---|---|")
R = {(s, b): json.load(open(f"{root}/IV_{s}_{b}.json")) for s in seeds for b in BR if os.path.exists(f"{root}/IV_{s}_{b}.json")}
summ = {b: [] for b in BR}; checks = []
for s in seeds:
    c = R.get((s, "ctrl"))
    for b in BR:
        r = R.get((s, b))
        if r is None: continue
        iv = r["intervention"]; e0 = iv["from_epoch"]
        post = [h for h in r["history"] if h["epoch"] > e0]
        first, low = post[0]["test_acc"], min(h["test_acc"] for h in post[:10])
        n40 = sum(h["test_acc"] < 40 for h in post)
        vsel = max(post, key=lambda h: h["val_acc"])["test_acc"]
        d = r["last_acc"] - c["last_acc"] if c else float("nan")
        acute, pers = low < 40, (c is not None and d < -10)
        summ[b].append((first, low, n40, r["last_acc"], vsel, acute, pers))
        P(f"| {s} | {b} | {iv['gamma_after'][9]:.2f} | {iv.get('beta_after')} | {first:.1f} | {low:.1f} | {n40} | {r['last_acc']:.2f} | {d:+.2f} | {vsel:.2f} | {'예' if acute else ''} | {'예' if pers else ''} |")
    a, b2 = R.get((s, "f004")), R.get((s, "f004_off"))
    if a and b2:
        e0 = a["intervention"]["from_epoch"]
        x = next(h["test_acc"] for h in a["history"] if h["epoch"] == e0 + 1)
        y = next(h["test_acc"] for h in b2["history"] if h["epoch"] == e0 + 1)
        checks.append(f"- {s}: f004 vs f004_off 141 epoch {x:.2f} vs {y:.2f} -> {'같음' if abs(x - y) < 1e-6 else '다름'}")
    cr = R.get((s, "ctrl_rep"))
    if c and cr:
        dd = [abs(h1["test_acc"] - h2["test_acc"]) for h1, h2 in zip(c["history"], cr["history"]) if h1["epoch"] > c["intervention"]["from_epoch"]]
        checks.append(f"- {s}: ctrl vs ctrl_rep 마지막 차이 {abs(c['last_acc'] - cr['last_acc']):.2f}%p, epoch별 최대 {max(dd):.2f}%p")
P("\n## 점검\n"); P("\n".join(checks) or "- 없음")
P("\n## 갈래별 요약 (n = 부모 수)\n")
P("| 갈래 | n | 급성 붕괴 | 지속 저하 | 141 epoch | 10 epoch 안 최저 | 마지막 | val 선택 |")
P("|---|---|---|---|---|---|---|---|")
for b in BR:
    v = summ[b]
    if v:
        m = np.array([x[:5] for x in v], dtype=float).mean(0)
        P(f"| {b} | {len(v)} | {sum(x[5] for x in v)}/{len(v)} | {sum(x[6] for x in v)}/{len(v)} | {m[0]:.1f} | {m[1]:.1f} | {m[3]:.2f} | {m[4]:.2f} |")
P("\n참고: 원래 붕괴 run(s2)의 클래스9 gamma 5.7~6.8 (F1 0.04 시점)")
text = "\n".join(out); print(text)
open(os.path.join(root, "summary_iv.md"), "w").write(text + "\n")
