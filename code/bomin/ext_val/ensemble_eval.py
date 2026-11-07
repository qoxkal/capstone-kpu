"""저장된 logit으로 앙상블 성능을 잰다. 새 학습 없음.

eval_extval.py가 <out>/logits/<run_id>.npz 에 남긴 유효 logit(val_select / val_select_cs / ext_val)을 읽어,
그룹마다 run들의 softmax 확률을 평균한 뒤 metrics.compute_metrics로 지표를 계산한다 (log(평균 확률)을 logit으로 넘김).

그룹 지정: --group "이름=패턴[,패턴...]"  (패턴은 run_id에 대한 glob, 예: ldam_drw_*_P2-cos-sj-strong_*)
  - 시드 앙상블: --group "LDAM+stain 5시드=ldam_drw_*_P2-cos-sj-strong_*"
  - 방법 앙상블: --group "LDAM+stain, CE+stain (s11)=ldam_drw_*_s11_*_P2-cos-sj-strong_*,ce_*_s11_*_P2-cos-sj-strong_*"
같은 그룹의 run들은 같은 이미지·같은 순서여야 한다(라벨 배열이 같은지 검사).
비교용으로 그룹 안 개별 run의 평균 지표도 함께 출력한다.
GPU 불필요하지만 master 노드에서 돌리지 않는다 (srun/sbatch로 받은 노드에서).
사용 예:
  python code/bomin/ext_val/ensemble_eval.py --logits /data/$USER/extval_all/logits --out /data/$USER/ensemble_out \\
      --group "CE 5시드=ce_*_P2-cos_*" --group "LDAM+stain 5시드=ldam_drw_*_P2-cos-sj-strong_*"
"""
import argparse
import csv
import fnmatch
import json
import os
import statistics
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "code"))

from v2.ids import TUM  # noqa: E402
from v2.metrics import compute_metrics  # noqa: E402

SPLITS = ("val_select", "val_select_cs", "ext_val")
KEYS = ["tum_f1", "tum_recall", "tum_precision", "macro_f1", "non_tum_macro_f1", "non_tum_recall", "balanced_acc"]


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def with_non_tum(met):
    """TUM을 뺀 8개 클래스 recall의 평균을 더한다."""
    return dict(met, non_tum_recall=float(np.mean([r for c, r in enumerate(met["per_class_recall"]) if c != TUM])))


def parse_group(s):
    name, _, pats = s.partition("=")
    if not name or not pats:
        raise SystemExit(f'--group 형식: "이름=패턴[,패턴...]" ({s!r})')
    return name.strip(), [p.strip() for p in pats.split(",") if p.strip()]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--logits", required=True, help="eval_extval.py의 <out>/logits 폴더")
    p.add_argument("--out", required=True)
    p.add_argument("--group", action="append", required=True, type=parse_group)
    a = p.parse_args()

    runs = sorted(f[:-4] for f in os.listdir(a.logits) if f.endswith(".npz"))
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for name, pats in a.group:
        members = sorted({r for r in runs for pat in pats if fnmatch.fnmatch(r, pat)})
        if len(members) < 2:
            raise SystemExit(f"[{name}] 맞는 run이 {len(members)}개뿐입니다: {pats}")
        data = {m: np.load(os.path.join(a.logits, m + ".npz")) for m in members}
        print(f"\n== {name}: run {len(members)}개", flush=True)
        for m in members:
            print(f"   - {m}", flush=True)
        for sp in SPLITS:
            labels = data[members[0]][sp + "__labels"]
            for m in members[1:]:
                if not np.array_equal(data[m][sp + "__labels"], labels):
                    raise SystemExit(f"[{name}] {sp}: {m}의 이미지 순서/라벨이 다릅니다")
            singles = [with_non_tum(compute_metrics(data[m][sp].astype(np.float64), labels)) for m in members]
            prob = np.mean([softmax(data[m][sp].astype(np.float64)) for m in members], axis=0)
            ens = with_non_tum(compute_metrics(np.log(np.clip(prob, 1e-12, None)), labels))
            row = dict(group=name, n_runs=len(members), split=sp)
            for k in KEYS:
                row[f"ens_{k}"] = float(ens[k])
                row[f"single_mean_{k}"] = statistics.mean(float(s[k]) for s in singles)
            rows.append(row)
            print(f"   {sp:<14} 앙상블 TUM recall {ens['tum_recall'] * 100:6.2f} | TUM F1 {ens['tum_f1'] * 100:6.2f} | "
                  f"전체 recall {ens['balanced_acc'] * 100:6.2f} | TUM 외 recall {ens['non_tum_recall'] * 100:6.2f} | TUM 외 F1 {ens['non_tum_macro_f1'] * 100:6.2f} | macroF1 {ens['macro_f1'] * 100:6.2f}   "
                  f"(개별 평균 TUM recall {row['single_mean_tum_recall'] * 100:6.2f}, 전체 recall "
                  f"{row['single_mean_balanced_acc'] * 100:6.2f})", flush=True)
        with open(os.path.join(a.out, f"members_{len(rows) // len(SPLITS):02d}.json"), "w", encoding="utf-8") as f:
            json.dump(dict(group=name, patterns=pats, members=members), f, ensure_ascii=False, indent=1)
    with open(os.path.join(a.out, "ensemble.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n[ensemble] 끝: {os.path.join(a.out, 'ensemble.csv')}", flush=True)


if __name__ == "__main__":
    main()
