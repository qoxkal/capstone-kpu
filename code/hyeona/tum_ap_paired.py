"""TUM AP(판정 기준과 무관한 지표)와 시드별 짝지은 차이를 본다. 새 학습 없음, 저장된 logit만 읽는다.

eval_extval.py가 <logits>/<run_id>.npz 에 남긴 점수(val_select / val_select_cs / ext_val)를 읽는다.
- TUM AP: TUM 확률(softmax)을 점수로 쓴 average precision. recall처럼 판정 기준 하나에 걸리지 않는다.
  run마다 계산한 뒤 평균하고, 앙상블(확률 평균)은 따로 계산한다.
- 짝지은 차이: --pair "이름=기준패턴|비교패턴" 으로 두 그룹을 주면, 같은 시드끼리 (비교 - 기준)을 구해 시드별 값과 평균, 차이가 +인 시드 수를 낸다.
- TUM 오분류: ext_val에서 정답이 TUM인데 TUM이 아니라고 예측한 사진이 어느 클래스(번호)로 갔는지 run 평균 개수. b=0(원래 예측) 기준.
직접 만든 점수 파일이 아니라 저장된 logit만 쓰고, 값을 어림하지 않는다. 시드는 run_id에서 --seed-regex로 찾으며, 정확히 하나가 아니면 멈춘다.
GPU 불필요하지만 master 노드에서 돌리지 않는다 (srun/sbatch로 받은 노드에서).
사용 예 (패턴은 먼저 ls <logits> 로 run_id를 보고 맞출 것):
  python code/hyeona/tum_ap_paired.py --logits /data/$USER/extval_all/logits --out /data/$USER/ap_out \\
      --pair "WCE strong-base=wce_*_P2-cos_*|wce_*_P2-cos-sj-strong_*" \\
      --pair "CB strong-base=cb_*_P2-cos_*|cb_*_P2-cos-sj-strong_*"
"""
import argparse
import csv
import fnmatch
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "code"))

from v2.ids import TUM  # noqa: E402

SPLITS = ("val_select", "val_select_cs", "ext_val")


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def average_precision(score, positive):
    """positive: bool 배열. 점수 내림차순에서 정답(양성) 위치마다 precision을 평균한다 (동점은 입력 순서)."""
    order = np.argsort(-score, kind="stable")
    pos = positive[order]
    tp = np.cumsum(pos)
    prec = tp / np.arange(1, len(pos) + 1)
    return float(prec[pos].sum() / pos.sum())


def load(logits, run):
    return np.load(os.path.join(logits, run + ".npz"))


def members(runs, pats):
    return sorted({r for r in runs for pat in pats if fnmatch.fnmatch(r, pat)})


def seed_of(run, rx):
    found = set(re.findall(rx, run))
    if len(found) != 1:
        raise SystemExit(f"{run}: 시드를 정확히 하나 찾지 못했습니다 ({sorted(found)}). --seed-regex 를 맞추세요")
    return found.pop()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--logits", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--pair", action="append", required=True, help='"이름=기준패턴[,패턴]|비교패턴[,패턴]"')
    p.add_argument("--seed-regex", default=r"(?<![0-9])(11|22|33|44|55)(?![0-9])")
    a = p.parse_args()

    runs = sorted(f[:-4] for f in os.listdir(a.logits) if f.endswith(".npz"))
    os.makedirs(a.out, exist_ok=True)
    per_run, paired, ens_rows, miss_rows = [], [], [], []
    for spec in a.pair:
        name, _, rest = spec.partition("=")
        base_s, _, cmp_s = rest.partition("|")
        if not name or not base_s or not cmp_s:
            raise SystemExit(f'--pair 형식: "이름=기준패턴|비교패턴" ({spec!r})')
        groups = {"base": members(runs, base_s.split(",")), "cmp": members(runs, cmp_s.split(","))}
        for g, ms in groups.items():
            if len(ms) < 2:
                raise SystemExit(f"[{name}] {g} 그룹의 run이 {len(ms)}개뿐입니다")
        seeds = {g: {seed_of(r, a.seed_regex): r for r in ms} for g, ms in groups.items()}
        for g in seeds:
            if len(seeds[g]) != len(groups[g]):
                raise SystemExit(f"[{name}] {g} 그룹에 같은 시드의 run이 둘 이상 있습니다")
        common = sorted(set(seeds["base"]) & set(seeds["cmp"]))
        if len(common) != len(seeds["base"]) or len(common) != len(seeds["cmp"]):
            print(f"[{name}] 경고: 시드가 다릅니다 base={sorted(seeds['base'])} cmp={sorted(seeds['cmp'])} → 공통 {common}만 짝짓기", flush=True)
        print(f"\n== {name}: 시드 {common}", flush=True)
        for sp in SPLITS:
            ap = {}
            for g in ("base", "cmp"):
                ap[g] = {}
                probs = []
                labels = None
                for sd, r in sorted(seeds[g].items()):
                    d = load(a.logits, r)
                    y = d[sp + "__labels"]
                    if labels is None:
                        labels = y
                    elif not np.array_equal(labels, y):
                        raise SystemExit(f"[{name}] {sp}: {r}의 라벨 순서가 다릅니다")
                    pr = softmax(d[sp].astype(np.float64))
                    probs.append(pr)
                    ap[g][sd] = average_precision(pr[:, TUM], y == TUM)
                    per_run.append(dict(pair=name, group=g, split=sp, seed=sd, run=r, tum_ap=ap[g][sd]))
                    if sp == "ext_val":
                        wrong = (y == TUM) & (pr.argmax(1) != TUM)
                        cnt = np.bincount(pr.argmax(1)[wrong], minlength=pr.shape[1])
                        miss_rows.append(dict(pair=name, group=g, seed=sd, tum_total=int((y == TUM).sum()),
                                              **{f"to_class_{c}": int(cnt[c]) for c in range(pr.shape[1]) if c != TUM}))
                m = np.mean(probs, axis=0)
                ens_rows.append(dict(pair=name, group=g, split=sp, n_runs=len(probs), ensemble_tum_ap=average_precision(m[:, TUM], labels == TUM)))
            diffs = [ap["cmp"][s] - ap["base"][s] for s in common]
            row = dict(pair=name, split=sp, n_seeds=len(common), mean_base=float(np.mean([ap["base"][s] for s in common])),
                       mean_cmp=float(np.mean([ap["cmp"][s] for s in common])), mean_diff=float(np.mean(diffs)),
                       n_positive=int(sum(d > 0 for d in diffs)),
                       **{f"diff_seed_{s}": float(d) for s, d in zip(common, diffs)})
            paired.append(row)
            print(f"  {sp:14s} base {row['mean_base']:.4f}  비교 {row['mean_cmp']:.4f}  차이 {row['mean_diff']:+.4f}  (+인 시드 {row['n_positive']}/{len(common)})", flush=True)

    def dump(fn, rows):
        keys = []
        for r in rows:
            for k in r:
                if k not in keys:
                    keys.append(k)
        with open(os.path.join(a.out, fn), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)

    dump("per_run_ap.csv", per_run)
    dump("paired_diff.csv", paired)
    dump("ensemble_ap.csv", ens_rows)
    dump("ext_val_tum_misses.csv", miss_rows)
    print(f"\n저장: {a.out}/ per_run_ap.csv, paired_diff.csv, ensemble_ap.csv, ext_val_tum_misses.csv")


if __name__ == "__main__":
    main()
