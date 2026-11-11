"""놓친 TUM이 어느 클래스로 가는지, stain 유무로 클래스별 recall이 어떻게 바뀌는지 저장된 logit으로 센다. 새 학습 없음.

eval_extval.py가 남긴 <out>/logits/<run_id>.npz를 읽는다. 그룹마다 run(시드)별로 센 뒤 합계·평균을 낸다.
  1) 진짜 TUM 중 TUM이 아닌 클래스로 예측된 장수 (어디로 갔나)
  2) TUM이 아닌데 TUM으로 예측된 장수 (어디서 왔나)
  3) 클래스별 recall 평균 (어느 클래스가 좋아지거나 나빠졌나)
그룹 지정은 ensemble_eval.py와 같다: --group "이름=run 패턴[,패턴...]"
GPU 불필요, 하지만 master 노드에서는 돌리지 않는다 (srun으로 받은 노드에서).
사용 예:
  python code/bomin/ext_val/tum_errors.py --logits /data/$USER/extval_all/logits --split ext_val \\
      --group "LDAM=ldam_drw_*_r101_*_P2-cos_*" --group "LDAM+stain=ldam_drw_*_r101_*_P2-cos-sj-strong_*"
"""
import argparse
import fnmatch
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "code"))

from v2.ids import CLASS_NAMES, NUM_CLASSES, TUM  # noqa: E402


def parse_group(s):
    name, _, pats = s.partition("=")
    if not name or not pats:
        raise SystemExit(f'--group 형식: "이름=패턴[,패턴...]" ({s!r})')
    return name.strip(), [p.strip() for p in pats.split(",") if p.strip()]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--logits", required=True)
    p.add_argument("--split", default="ext_val", choices=["val_select", "val_select_cs", "ext_val"])
    p.add_argument("--group", action="append", required=True, type=parse_group)
    a = p.parse_args()
    runs = sorted(f[:-4] for f in os.listdir(a.logits) if f.endswith(".npz"))
    names = [CLASS_NAMES[c] for c in range(NUM_CLASSES)]
    others = [c for c in range(NUM_CLASSES) if c != TUM]
    recall_table = {}
    for gname, pats in a.group:
        members = sorted({r for r in runs for pat in pats if fnmatch.fnmatch(r, pat)})
        if not members:
            raise SystemExit(f"[{gname}] 맞는 run이 없습니다: {pats}")
        miss = np.zeros((len(members), NUM_CLASSES), dtype=np.int64)   # 진짜 TUM -> 예측 클래스
        false = np.zeros((len(members), NUM_CLASSES), dtype=np.int64)  # 진짜 클래스 -> TUM으로 예측
        rec = np.zeros((len(members), NUM_CLASSES))
        n_tum = None
        for i, m in enumerate(members):
            d = np.load(os.path.join(a.logits, m + ".npz"))
            z, y = d[a.split], d[a.split + "__labels"].astype(np.int64)
            pred = z.argmax(1)
            n_tum = int((y == TUM).sum())
            miss[i] = np.bincount(pred[y == TUM], minlength=NUM_CLASSES)
            false[i] = np.bincount(y[(pred == TUM) & (y != TUM)], minlength=NUM_CLASSES)
            for c in range(NUM_CLASSES):
                rec[i, c] = (pred[y == c] == c).mean()
        recall_table[gname] = rec.mean(0) * 100
        print(f"\n== {gname} ({a.split}, run {len(members)}개, 진짜 TUM {n_tum}장)")
        print("  놓친 TUM이 간 곳 (run 평균 장수): " + ", ".join(
            f"{names[c]} {miss[:, c].mean():.1f}" for c in others if miss[:, c].sum() > 0)
            + f"  | 합계 {miss[:, others].sum(1).mean():.1f}장")
        print("  TUM으로 잘못 예측된 것의 출처 (run 평균 장수): " + ", ".join(
            f"{names[c]} {false[:, c].mean():.1f}" for c in others if false[:, c].sum() > 0)
            + f"  | 합계 {false[:, others].sum(1).mean():.1f}장")
    print(f"\n== 클래스별 recall 평균 (%), {a.split}")
    print("  " + " ".join(f"{n:>6}" for n in names))
    for gname, r in recall_table.items():
        print(f"  {' '.join(f'{v:6.1f}' for v in r)}   {gname}")


if __name__ == "__main__":
    main()
