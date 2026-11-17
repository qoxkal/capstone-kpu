"""희소 클래스 돌리기 결과 요약: 9개 클래스를 하나씩 희소(50장)로 만든 run들의 희소 클래스 recall을 평균한다. 새 학습 없음.

입력: eval_extval.py가 run마다 남긴 <run_id>.json이 든 폴더(--json-dir, 권장) 또는 per_run.csv(--csv).
      같은 --out 폴더로 job을 여러 번 돌리면 per_run.csv는 마지막 job 것만 남으므로, run별 JSON을 읽는 쪽이 안전하다.
      TUM(tum_0050)도 같은 스크립트로 다시 잰 결과가 있어야 9개 클래스가 모인다.
출력: 방법·프로토콜별
  1) 클래스별 희소 recall (시드 평균)
  2) 9개 클래스 평균 희소 recall, 평균 희소 외 클래스 F1  ← 주 지표 / 보조 지표
  3) --baseline 대비 쌍 비교: 같은 (클래스, 시드)끼리 짝지은 차이의 평균과 양측 paired t p값
9개 클래스 × 시드가 다 모이지 않은 그룹은 평균에 '미완성'으로 표시하고 비교에서 뺀다.
CSV만 읽으므로 내 컴퓨터에서 돌려도 된다 (서버 master 노드에서는 돌리지 않는다).

  python code/bomin/rare_rotation/summarize.py --json-dir reports/bomin/rare_rotation/ldam_drw_P2-cos \
      --split ext_val --baseline "ce P2-cos" --out reports/bomin/rare_rotation/summary_ext_val.csv
"""
import argparse
import csv
import glob
import json
import math
import os
import statistics
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))

from v2.ids import CLASS_NAMES  # noqa: E402


def paired_p(d):
    """양측 paired t (차이 벡터 d). n<2 또는 분산 0이면 None."""
    n = len(d)
    if n < 2:
        return None
    sd = statistics.stdev(d)
    if sd == 0:
        return None
    from scipy import stats
    t = statistics.mean(d) / (sd / math.sqrt(n))
    return float(2 * stats.t.sf(abs(t), n - 1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", nargs="+", default=[])
    p.add_argument("--json-dir", nargs="+", default=[], help="eval_extval.py의 --out 폴더(들). <run_id>.json을 읽는다")
    p.add_argument("--split", default="ext_val", choices=["val_select", "val_select_cs", "ext_val", "ext_val_gray", "ext_test", "test_full"])
    p.add_argument("--seeds", nargs="+", type=int, default=[11, 22, 33])
    p.add_argument("--baseline", default="ce P2-cos", help='"method protocol" (비교 기준)')
    p.add_argument("--out", default=None, help="요약 CSV (선택, reports/bomin/ 아래에 둔다)")
    a = p.parse_args()

    if not a.csv and not a.json_dir:
        raise SystemExit("--json-dir 또는 --csv가 필요합니다")
    rows = []
    for path in a.csv:
        with open(path, encoding="utf-8", newline="") as f:
            rows += [(path, r) for r in csv.DictReader(f)]
    for d in a.json_dir:
        files = sorted(glob.glob(os.path.join(d, "*.json")))
        if not files:
            raise SystemExit(f"{d}: run JSON이 없습니다")
        for path in files:
            with open(path, encoding="utf-8") as f:
                j = json.load(f)
            if "run_id" not in j or a.split not in j:
                continue  # members_*.json 등 다른 파일
            # 학습 처리(CutMix 등)가 A가 아니면 프로토콜 이름에 붙여 기준 run과 다른 그룹으로 센다 (예: P2-cos-sj-strong+CM_x1)
            prot = j["protocol_id"] + ("" if j.get("treatment", "A") == "A" else "+" + j["treatment"])
            rows.append((path, dict(run_id=j["run_id"], method=j["method"], protocol=prot, seed=j["seed"],
                                    cond=j.get("cond"), rare_class=j.get("rare_class"), split=a.split, **j[a.split])))
    cell = {}  # (method, protocol, rare_class, seed) -> row
    for path, r in rows:
        if r.get("rare_recall") in (None, "") or not r.get("rare_class"):
            raise SystemExit(f"{path}: rare_recall/rare_class가 없습니다 (희소 클래스 지표가 들어간 eval_extval.py로 다시 재세요)")
        if r["split"] != a.split or int(r["seed"]) not in a.seeds:
            continue
        key = (r["method"], r["protocol"], r["rare_class"], int(r["seed"]))
        if key in cell and cell[key]["run_id"] != r["run_id"]:
            raise SystemExit(f"같은 칸에 run이 둘: {key} ({cell[key]['run_id']}, {r['run_id']})")
        cell[key] = r
    groups = sorted({k[:2] for k in cell})
    need = [(c, s) for c in CLASS_NAMES for s in a.seeds]
    table, out_rows = {}, []
    print(f"== 희소 클래스 recall (%), {a.split}, 시드 {a.seeds} 평균")
    print(f"{'method':<9} {'protocol':<17} " + " ".join(f"{c:>6}" for c in CLASS_NAMES) + "   평균   희소 외 F1  상태")
    for g in groups:
        per = {}
        for c in CLASS_NAMES:
            v = [float(cell[g + (c, s)]["rare_recall"]) for s in a.seeds if g + (c, s) in cell]
            per[c] = statistics.mean(v) * 100 if v else None
        missing = [x for x in need if g + x not in cell]
        complete = not missing
        rec = [float(cell[g + x]["rare_recall"]) for x in need if g + x in cell]
        f1 = [float(cell[g + x]["non_rare_macro_f1"]) for x in need if g + x in cell]
        mean_r = statistics.mean(rec) * 100 if complete else None
        mean_f = statistics.mean(f1) * 100 if complete else None
        table[g] = (complete, per)
        status = "완료" if complete else f"미완성 ({len(missing)}칸 없음)"
        print(f"{g[0]:<9} {g[1]:<17} " + " ".join(f"{per[c]:6.1f}" if per[c] is not None else "     -" for c in CLASS_NAMES)
              + (f"  {mean_r:5.1f}   {mean_f:6.1f}    " if complete else "      -        -    ") + status)
        out_rows.append(dict(method=g[0], protocol=g[1], split=a.split, seeds=" ".join(map(str, a.seeds)),
                             complete=complete, n_cells=len(rec),
                             mean_rare_recall=round(mean_r / 100, 6) if complete else "",
                             mean_non_rare_macro_f1=round(mean_f / 100, 6) if complete else "",
                             **{f"rare_recall_{c}": round(per[c] / 100, 6) if per[c] is not None else "" for c in CLASS_NAMES}))

    base = tuple(a.baseline.split())
    if base in table and table[base][0]:
        print(f"\n== {a.baseline} 대비 (같은 클래스·시드끼리 짝, 9클래스 × {len(a.seeds)}시드 = {len(need)}쌍, %p)")
        for g in groups:
            if g == base or not table[g][0]:
                continue
            for key, label in (("rare_recall", "희소 recall"), ("non_rare_macro_f1", "희소 외 F1")):
                d = [(float(cell[g + x][key]) - float(cell[base + x][key])) * 100 for x in need]
                pv = paired_p(d)
                up = sum(1 for v in d if v > 0)
                print(f"  {g[0]} {g[1]:<17} {label:<8} {statistics.mean(d):+6.2f}  (p={pv:.3g}, 올라간 쌍 {up}/{len(d)})"
                      if pv is not None else f"  {g[0]} {g[1]:<17} {label:<8} {statistics.mean(d):+6.2f}  (p 계산 불가)")
    else:
        print(f"\n[비교 생략] 기준 {a.baseline!r}이 없거나 미완성입니다")
    if a.out:
        with open(a.out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
            w.writeheader()
            w.writerows(out_rows)
        print(f"\n저장: {a.out}")


if __name__ == "__main__":
    main()
