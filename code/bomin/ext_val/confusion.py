"""저장된 logit으로 confusion matrix와 '희소 클래스가 어디로 잘못 가는지'를 센다. 새 학습 없음, GPU 불필요.

eval_extval.py가 남긴 <out>/logits/<run_id>.npz 를 읽는다 (희소 클래스 돌리기 job의 --out 폴더들).
run_id에서 방법·조건·시드·프로토콜을 읽어, (방법, 프로토콜, 조건)마다 시드 평균을 낸다.

출력 (--out 폴더, CSV만. 숫자 목록이라 저장소 reports/에 올려도 된다):
  confusion_<split>.csv : 행 = 진짜 클래스, 열 = 예측 클래스, 값 = 행 기준 비율(%) 시드 평균
                          (방법, 프로토콜, 조건)마다 9행. 장수(n_true)도 함께.
  rare_errors_<split>.csv : 조건의 희소 클래스(예: str_0050이면 STR) 사진이 어느 클래스로 예측됐는지(%) 시드 평균
그림은 CSV로 내 컴퓨터에서 그린다 (서버에 그림 라이브러리가 없어도 되게).
master 노드에서는 돌리지 않는다 (srun/sbatch로 받은 노드에서).

  python code/bomin/ext_val/confusion.py --logits /data/$USER/rare_rotation_extval/*/logits --out /data/$USER/confusion_out
"""
import argparse
import csv
import glob
import os
import re
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))

from v2.ids import CLASS_NAMES, NUM_CLASSES, rare_class  # noqa: E402

RUN_RE = re.compile(r"^(?P<method>.+?)_(?P<cond>[a-z]+_\d{4})_s(?P<seed>\d+)_(?P<subset>r\d{3}|pool1000)_"
                    r"(?P<label>[A-Za-z0-9]+(?:_x\d+)?)_(?P<protocol>P2[^_]*)_(?P<uid>[0-9a-f]{10})$")


def parse_run_id(run_id):
    m = RUN_RE.match(run_id)
    if not m:
        raise ValueError(f"run_id 형식이 다릅니다: {run_id}")
    d = m.groupdict()
    d["seed"] = int(d["seed"])
    return d


def confusion(z, y):
    """행 = 진짜, 열 = 예측, 장수."""
    pred = np.asarray(z).argmax(1)
    cm = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    np.add.at(cm, (np.asarray(y, dtype=np.int64), pred), 1)
    return cm


def row_pct(cm):
    n = cm.sum(1, keepdims=True)
    return np.where(n > 0, cm / np.maximum(n, 1) * 100.0, np.nan)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--logits", nargs="+", required=True, help="logits 폴더(들)")
    p.add_argument("--out", required=True)
    p.add_argument("--split", default="ext_val", choices=["val_select", "ext_val", "ext_val_gray"])
    p.add_argument("--subset", default="r101")
    p.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33])
    a = p.parse_args()

    files = sorted({f for d in a.logits for f in glob.glob(os.path.join(d, "*.npz"))})
    if not files:
        raise SystemExit("npz 파일이 없습니다")
    groups = defaultdict(dict)  # (method, protocol, cond) -> seed -> cm
    labels_ref = None
    for f in files:
        rid = os.path.basename(f)[:-4]
        info = parse_run_id(rid)
        if info["subset"] != a.subset or info["seed"] not in a.seeds:
            continue
        d = np.load(f)
        y = d[a.split + "__labels"].astype(np.int64)
        if labels_ref is None:
            labels_ref = y
        elif not np.array_equal(labels_ref, y):
            raise SystemExit(f"{rid}: 평가 이미지 순서가 다른 run과 다릅니다")
        prot = info["protocol"] + ("" if info["label"] == "A" else "+" + info["label"])  # CutMix 등은 따로 묶는다
        key = (info["method"], prot, info["cond"])
        if info["seed"] in groups[key]:
            raise SystemExit(f"같은 칸에 run이 둘: {key} s{info['seed']}")
        groups[key][info["seed"]] = confusion(d[a.split], y)

    os.makedirs(a.out, exist_ok=True)
    cm_rows, err_rows = [], []
    for key in sorted(groups):
        method, protocol, cond = key
        seeds = sorted(groups[key])
        pct = np.nanmean([row_pct(groups[key][s]) for s in seeds], axis=0)
        n_true = groups[key][seeds[0]].sum(1)
        for t in range(NUM_CLASSES):
            cm_rows.append(dict(method=method, protocol=protocol, cond=cond, seeds=" ".join(map(str, seeds)),
                                true=CLASS_NAMES[t], n_true=int(n_true[t]),
                                **{f"pred_{CLASS_NAMES[c]}": round(float(pct[t, c]), 3) for c in range(NUM_CLASSES)}))
        rc = rare_class(cond)
        err_rows.append(dict(method=method, protocol=protocol, cond=cond, rare_class=CLASS_NAMES[rc],
                             seeds=" ".join(map(str, seeds)), n_true=int(n_true[rc]),
                             recall=round(float(pct[rc, rc]), 3),
                             **{f"to_{CLASS_NAMES[c]}": round(float(pct[rc, c]), 3) for c in range(NUM_CLASSES) if c != rc}))
        print(f"{method:<17} {protocol:<17} {cond:<10} s{seeds}  희소 {CLASS_NAMES[rc]} recall {pct[rc, rc]:5.1f}%  "
              f"주로 틀린 곳: " + ", ".join(f"{CLASS_NAMES[c]} {pct[rc, c]:.1f}" for c in np.argsort(-np.nan_to_num(pct[rc]))
                                       if c != rc and pct[rc, c] >= 1.0), flush=True)
    base = ["method", "protocol", "cond", "seeds"]
    cm_keys = base + ["true", "n_true"] + [f"pred_{n}" for n in CLASS_NAMES]
    err_keys = base + ["rare_class", "n_true", "recall"] + [f"to_{n}" for n in CLASS_NAMES]
    for name, rows, keys in ((f"confusion_{a.split}.csv", cm_rows, cm_keys), (f"rare_errors_{a.split}.csv", err_rows, err_keys)):
        with open(os.path.join(a.out, name), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
        print(f"저장: {os.path.join(a.out, name)}")


if __name__ == "__main__":
    main()
