"""TUM 판정 기준(점수에 더하는 값)을 바꿔 가며 recall/precision 변화를 본다. 새 학습 없음, 저장된 logit만 읽는다.

eval_extval.py가 <out>/logits/<run_id>.npz 에 남긴 점수(val_select / val_select_cs / ext_val)를 읽어서,
TUM 칸의 점수에 bias b를 더한 뒤 예측을 다시 정한다 (b=0이 원래 예측, b가 클수록 TUM이라고 더 쉽게 판정).
지표는 v2.metrics.compute_metrics로 계산한다. 직접 계산한 숫자는 쓰지 않는다.

비교 대상 두 가지 (그룹마다):
  single: 그룹 안 개별 run에 같은 b를 적용한 뒤 지표를 평균
  ensemble: 그룹 안 run들의 softmax 확률을 평균한 앙상블 (log(평균 확률)을 점수로 사용)

b를 고르는 규칙 (결과를 보기 전에 정해 둔 것):
  - 선택용 평가는 val_select와 val_select_cs 두 개다. 추가 val(ext_val)은 b를 고르는 데 쓰지 않고 확인용으로만 본다.
  - 후보 b 중에서, 두 선택용 평가의 평균 non_tum_macro_f1이 b=0일 때보다 --max-drop(기본 0.01=1%p)보다 더 내려가지 않는 것만 남긴다.
  - (11/8 추가) --min-precision을 주면, 두 선택용 평가의 평균 TUM precision이 그 값 이상인 후보만 남긴다.
    처음 돌린 규칙(--min-precision 없이)은 제한이 걸리지 않아 b가 탐색 범위 끝(6.0)으로 뽑혔다. 이 하한은 그 결과(곡선)를 본 뒤에 넣은 규칙이라 탐색용이다.
  - 남은 후보 중에서 두 선택용 평가의 평균 TUM recall이 가장 큰 b를 고른다 (같으면 작은 b).
그룹 지정은 ensemble_eval.py와 같다: --group "이름=패턴[,패턴...]" (패턴은 run_id에 대한 glob).
GPU 불필요하지만 master 노드에서 돌리지 않는다 (srun/sbatch로 받은 노드에서).
사용 예:
  python code/hyeona/threshold_sweep.py --min-precision 0.98 --logits /data/$USER/extval_all/logits --out /data/$USER/threshold_out \\
      --group "WCE strong 5시드=wce_*_P2-cos-sj-strong_*" --group "CB strong 5시드=cb_*_P2-cos-sj-strong_*"
"""
import argparse
import csv
import fnmatch
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "code"))

from v2.ids import TUM  # noqa: E402
from v2.metrics import compute_metrics  # noqa: E402

SPLITS = ("val_select", "val_select_cs", "ext_val")
SELECT_SPLITS = ("val_select", "val_select_cs")
KEYS = ["tum_recall", "tum_precision", "tum_f1", "non_tum_recall", "non_tum_macro_f1", "macro_f1"]


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def metrics_at(scores, labels, b):
    s = scores.copy()
    s[:, TUM] += b
    met = compute_metrics(s, labels)
    out = {k: float(met[k]) for k in ("tum_recall", "tum_precision", "tum_f1", "macro_f1", "non_tum_macro_f1") if k in met}
    out["non_tum_recall"] = float(np.mean([r for c, r in enumerate(met["per_class_recall"]) if c != TUM]))
    return out


def parse_group(s):
    name, _, pats = s.partition("=")
    if not name or not pats:
        raise SystemExit(f'--group 형식: "이름=패턴[,패턴...]" ({s!r})')
    return name.strip(), [p.strip() for p in pats.split(",") if p.strip()]


def choose(curve, grid, max_drop, min_precision=None):
    """curve[split][i] = 지표 dict (i는 grid 순서). 선택 규칙은 모듈 설명 참고."""
    nt0 = np.mean([curve[sp][0]["non_tum_macro_f1"] for sp in SELECT_SPLITS])
    best = None
    for i, b in enumerate(grid):
        nt = np.mean([curve[sp][i]["non_tum_macro_f1"] for sp in SELECT_SPLITS])
        rec = np.mean([curve[sp][i]["tum_recall"] for sp in SELECT_SPLITS])
        if nt0 - nt > max_drop:
            continue
        if min_precision is not None and np.mean([curve[sp][i]["tum_precision"] for sp in SELECT_SPLITS]) < min_precision:
            continue
        if best is None or rec > best[1] + 1e-12:
            best = (i, rec)
    return best[0]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--logits", required=True, help="eval_extval.py의 <out>/logits 폴더")
    p.add_argument("--out", required=True)
    p.add_argument("--group", action="append", required=True, type=parse_group)
    p.add_argument("--bmax", type=float, default=6.0)
    p.add_argument("--bstep", type=float, default=0.25)
    p.add_argument("--max-drop", type=float, default=0.01, help="선택용 평가 평균 non_tum_macro_f1이 b=0보다 이만큼 넘게 내려가면 제외")
    p.add_argument("--min-precision", type=float, default=None, help="선택용 평가 평균 TUM precision 하한 (예: 0.98). 없으면 이 조건은 쓰지 않는다")
    a = p.parse_args()

    grid = [round(float(b), 6) for b in np.arange(0.0, a.bmax + 1e-9, a.bstep)]
    runs = sorted(f[:-4] for f in os.listdir(a.logits) if f.endswith(".npz"))
    os.makedirs(a.out, exist_ok=True)
    curve_rows, sel_rows = [], []
    for name, pats in a.group:
        members = sorted({r for r in runs for pat in pats if fnmatch.fnmatch(r, pat)})
        if len(members) < 2:
            raise SystemExit(f"[{name}] 맞는 run이 {len(members)}개뿐입니다: {pats}")
        data = {m: np.load(os.path.join(a.logits, m + ".npz")) for m in members}
        print(f"\n== {name}: run {len(members)}개", flush=True)
        curves = {"single": {}, "ensemble": {}}
        for sp in SPLITS:
            labels = data[members[0]][sp + "__labels"]
            for m in members[1:]:
                if not np.array_equal(data[m][sp + "__labels"], labels):
                    raise SystemExit(f"[{name}] {sp}: {m}의 이미지 순서/라벨이 다릅니다")
            logit = [data[m][sp].astype(np.float64) for m in members]
            ens = np.log(np.clip(np.mean([softmax(z) for z in logit], axis=0), 1e-12, None))
            singles, ensem = [], []
            for b in grid:
                ms = [metrics_at(z, labels, b) for z in logit]
                singles.append({k: float(np.mean([x[k] for x in ms])) for k in KEYS})
                ensem.append(metrics_at(ens, labels, b))
            curves["single"][sp], curves["ensemble"][sp] = singles, ensem
        for kind in ("single", "ensemble"):
            cv = curves[kind]
            for sp in SPLITS:
                for i, b in enumerate(grid):
                    curve_rows.append(dict(group=name, n_runs=len(members), kind=kind, split=sp, bias=b, **cv[sp][i]))
            i = choose(cv, grid, a.max_drop, a.min_precision)
            print(f"  [{kind}] 선택한 b = {grid[i]}", flush=True)
            for sp in SPLITS:
                z, s = cv[sp][0], cv[sp][i]
                role = "선택용" if sp in SELECT_SPLITS else "확인용"
                print(f"    {sp:<14}({role}) TUM recall {z['tum_recall']*100:6.2f} -> {s['tum_recall']*100:6.2f} | "
                      f"TUM precision {z['tum_precision']*100:6.2f} -> {s['tum_precision']*100:6.2f} | "
                      f"TUM 외 recall {z['non_tum_recall']*100:6.2f} -> {s['non_tum_recall']*100:6.2f} | "
                      f"macroF1 {z['macro_f1']*100:6.2f} -> {s['macro_f1']*100:6.2f}", flush=True)
                row = dict(group=name, n_runs=len(members), kind=kind, split=sp, role=role, bias=grid[i])
                for k in KEYS:
                    row[f"b0_{k}"] = z[k]
                    row[f"sel_{k}"] = s[k]
                sel_rows.append(row)
    for fn, rows in (("sweep_curve.csv", curve_rows), ("selected.csv", sel_rows)):
        with open(os.path.join(a.out, fn), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    print(f"\n[threshold_sweep] 끝: {a.out}/selected.csv, sweep_curve.csv", flush=True)


if __name__ == "__main__":
    main()
