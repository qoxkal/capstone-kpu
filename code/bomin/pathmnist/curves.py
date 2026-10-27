"""TASK-1 (수정판): 기존 validation 이력으로 β 전환과 성능 변화의 '시간 관계'만 확인한다.

사용: python curves.py [results] [scratch_basic]
출력: 화면 + results/curves.md + results/plot_curves_<cond>_<method>.png

판정 범위 (원인 확정 아님):
  - fixed_exp에서 '실제 β 전환 이후' 지속적 급락이 반복되면 → C7과 일관된 시간적 정황
  - 전환 이전에 이미 저하했다면 → "β 전환이 붕괴 원인" 설명을 약화
  - ARCE의 전환 후 정체는 '개선 둔화 관찰'일 뿐, 업데이트 위축(C8)의 근거가 아님
  - parameter update norm / optimizer 상태는 기록하지 않았으므로 업데이트 위축은 '근거 미확인'
  - 평가가 100 update 간격이라 그 사이의 일시적 불안정은 보이지 않는다
타이밍 주의: β=1이 기록된 평가 step s의 F1로 계산한 γ는 s+1 ~ s+100 update에 적용된다.
"""
import glob
import json
import os
import sys

import numpy as np

root = sys.argv[1] if len(sys.argv) > 1 else "results"
tag = sys.argv[2] if len(sys.argv) > 2 else "scratch_basic"
TUM = 8
CONDS = ["tum_0050", "tum_0100"]
METHODS = ["arce", "arce-no_beta", "arce-fixed_exp"]
WIN = 500  # 전환 후 확인 구간(update)

out = []
P = out.append
P("> 업데이트 위축(parameter update norm): 기록 없음 → 근거 미확인. 아래는 validation 곡선의 시간 관계만 보여준다.\n")
P("> β=1이 처음 기록된 평가 step의 γ는 그 다음 100 update부터 적용된다.\n")
series = {}
for cond in CONDS:
    for m in METHODS:
        files = sorted(glob.glob(os.path.join(root, tag, cond, m, "seed*.json")))
        if not files:
            continue
        P(f"## {cond} / {m}\n")
        P(f"| seed | β=1 첫 기록 step | γ 적용 시작 | best step | 전환 직전 val Macro-F1 | 전환 후 {WIN} update 내 최저 | 최종 | 전환 전 최고 | "
          "전환 직후 TUM:non-TUM γ 비 | 최종 γ 비 |")
        P("|---|---|---|---|---|---|---|---|---|---|")
        per_seed = []
        for f in files:
            r = json.load(open(f))
            seed = os.path.basename(f)[4:-5]
            H = r["history"]
            steps = [h["step"] for h in H]
            mf = np.array([h["val"]["macro_f1"] for h in H])
            tf = np.array([h["val"]["f1_per_class"][TUM] for h in H])
            st = [h.get("loss_state") for h in H]
            sw = next((i for i, s in enumerate(st) if s and s["beta"] == 1), None)

            def ratio(s):
                g = np.array(s["gamma"])
                return g[TUM] / g[:TUM].mean()
            if sw is None:
                P(f"| {seed} | 전환 없음 | - | {r['best']['step']} | - | - | {mf[-1]:.3f} | - | - | - |")
                per_seed.append((steps, mf, tf, None, r["best"]["step"]))
                continue
            after = [i for i in range(sw + 1, len(steps)) if steps[i] <= steps[sw] + WIN]
            pre_best = mf[:sw + 1].max()
            P(f"| {seed} | {steps[sw]} | {steps[sw] + 1} | {r['best']['step']} | {mf[sw]:.3f} | "
              f"{(mf[after].min() if after else float('nan')):.3f} | {mf[-1]:.3f} | {pre_best:.3f} | "
              f"{ratio(st[sw]):.1f} | {ratio(st[-1]):.1f} |")
            per_seed.append((steps, mf, tf, steps[sw], r["best"]["step"]))
        series[(cond, m)] = per_seed
        P("")

text = "\n".join(out)
print(text)
open(os.path.join(root, "curves.md"), "w").write(text + "\n")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for (cond, m), per_seed in series.items():
        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        for k, (steps, mf, tf, sw, best) in enumerate(per_seed):
            c = f"C{k}"
            axes[0].plot(steps, mf, color=c, lw=1, label=f"seed{k}")
            axes[1].plot(steps, tf, color=c, lw=1)
            for ax in axes:
                if sw is not None:
                    ax.axvline(sw, color=c, ls="--", lw=0.8)   # 각 seed의 실제 β 전환
                ax.axvline(best, color=c, ls=":", lw=0.8)       # 각 seed의 best checkpoint
        axes[0].set_title(f"{cond} / {m}: val Macro-F1  (--: β switch, :: best)")
        axes[1].set_title("val TUM F1")
        for ax in axes:
            ax.set_xlabel("update")
        axes[0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(os.path.join(root, f"plot_curves_{cond}_{m}.png"), dpi=150)
        plt.close(fig)
    print(f"\n그래프 저장: {root}/plot_curves_*.png")
except ImportError:
    print("matplotlib 없음: 그래프 생략")
print(f"저장: {root}/curves.md")
