"""저장된 점수(logits)로 하는 진단: 희소 클래스 점수에 상수 b를 더하면 recall·precision이 어떻게 바뀌는가. 재학습 없음, GPU 불필요.

목적: CMOadj가 기준선(BS+색 증강)보다 희소 recall이 낮은 이유가 "표현이 나빠져서"인지 "희소 클래스 점수 균형이 틀어져서"인지 가린다.
  b를 더해 recall이 기준선 쪽으로 돌아오고 precision이 크게 안 떨어지면 점수 균형 문제 쪽이다.
주의: 진단 전용이다. b는 미리 정한 격자(기본 -1 ~ 4)를 전부 보여 줄 뿐 하나를 골라 쓰지 않는다. ext_val(탐색용)만 읽는다.
      ext_val에서 고른 b를 최종 설정으로 쓰면 평가 자료에 맞추는 것이 되므로 쓰지 않는다. 최종 test는 읽지 않는다.

입력: eval_extval.py가 남긴 <logits 폴더>/<run_id>.npz (키 ext_val, ext_val__labels).
출력: --out 폴더의 posthoc_bias_ext_val.csv (방법·프로토콜·조건·b마다 희소 recall·precision, 희소 외 클래스 macro F1의 시드 평균)와
      터미널에 b마다 9개 클래스 평균.
master 노드에서는 돌리지 않는다 (sbatch로 받은 노드에서).

  python code/hyeona/posthoc_bias.py --logits <폴더>/logits <폴더2>/logits --out /data/$USER/posthoc_bias_out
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
sys.path.insert(0, os.path.join(HERE, ".."))   # code/ (v2 패키지)
from v2.ids import NUM_CLASSES, rare_class  # noqa: E402

RUN_RE = re.compile(r"^(?P<method>.+?)_(?P<cond>[a-z]+_\d{4})_s(?P<seed>\d+)_(?P<subset>r\d{3}|pool1000)_"
                    r"(?P<label>[A-Za-z0-9]+(?:_x\d+)?)_(?P<protocol>P2[^_]*)_(?P<uid>[0-9a-f]{10})$")


def metrics_with_bias(z, y, rare, b):
    """z (N,C) 점수, y 정답. 희소 클래스 점수에 b를 더한 예측으로 희소 recall·precision, 희소 외 클래스 macro F1을 센다."""
    z = np.asarray(z, dtype=np.float64).copy()
    y = np.asarray(y, dtype=np.int64)
    z[:, rare] += float(b)
    pred = z.argmax(1)
    n_rare, n_pred = int((y == rare).sum()), int((pred == rare).sum())
    tp = int(((y == rare) & (pred == rare)).sum())
    recall = tp / n_rare if n_rare else float("nan")
    precision = tp / n_pred if n_pred else float("nan")   # 희소 클래스를 하나도 안 고르면 정의되지 않음
    f1s = []
    for c in range(z.shape[1]):
        if c == rare:
            continue
        t = int(((y == c) & (pred == c)).sum())
        denom = int((y == c).sum()) + int((pred == c).sum())
        f1s.append(2.0 * t / denom if denom else 0.0)
    return recall, precision, float(np.mean(f1s))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--logits", nargs="+", required=True, help="logits 폴더(들)")
    p.add_argument("--out", required=True)
    p.add_argument("--subset", default="r101")
    p.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33])
    p.add_argument("--biases", nargs="+", type=float, default=[-1.0, 0.0, 1.0, 2.0, 3.0, 4.0])
    a = p.parse_args()

    files = sorted({f for d in a.logits for f in glob.glob(os.path.join(d, "*.npz"))})
    if not files:
        raise SystemExit("npz 파일이 없습니다")
    groups = defaultdict(dict)   # (방법, 프로토콜+라벨, 조건) -> 시드 -> (z, y)
    for f in files:
        m = RUN_RE.match(os.path.basename(f)[:-4])
        if not m or m["subset"] != a.subset or int(m["seed"]) not in a.seeds:
            continue
        d = np.load(f)
        prot = m["protocol"] + ("" if m["label"] == "A" else "+" + m["label"])
        key = (m["method"], prot, m["cond"])
        if int(m["seed"]) in groups[key]:
            raise SystemExit(f"같은 칸에 run이 둘: {key} s{m['seed']}")
        groups[key][int(m["seed"])] = (d["ext_val"], d["ext_val__labels"])

    rows = []
    for key in sorted(groups):
        method, prot, cond = key
        rare = rare_class(cond)
        for b in a.biases:
            res = np.array([metrics_with_bias(z, y, rare, b) for z, y in groups[key].values()])
            rec, pre, f1 = (float(np.nanmean(res[:, i])) * 100.0 for i in range(3))
            rows.append(dict(method=method, protocol=prot, cond=cond, seeds=" ".join(map(str, sorted(groups[key]))),
                             bias=b, rare_recall=round(rec, 3), rare_precision=round(pre, 3), non_rare_macro_f1=round(f1, 3)))
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "posthoc_bias_ext_val.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print("희소 클래스 점수에 b를 더했을 때 (ext_val, 9개 클래스 평균, %). 진단용이며 b를 골라 쓰지 않는다.")
    print(f"{'protocol':<28} {'b':>5} {'희소 recall':>11} {'희소 precision':>14} {'희소 외 F1':>10}")
    protocols = sorted({(r["method"], r["protocol"]) for r in rows})
    for mp in protocols:
        for b in a.biases:
            sel = [r for r in rows if (r["method"], r["protocol"]) == mp and r["bias"] == b]
            print(f"{mp[1]:<28} {b:>+5.1f} {np.nanmean([r['rare_recall'] for r in sel]):11.1f} "
                  f"{np.nanmean([r['rare_precision'] for r in sel]):14.1f} {np.nanmean([r['non_rare_macro_f1'] for r in sel]):10.1f}"
                  f"   (조건 {len(sel)}개)")
    print(f"저장: {path}")


if __name__ == "__main__":
    main()
