#!/usr/bin/env python3
"""노출 계획(plan) CSV + 메타(JSON, plan_hash)를 만든다. 학습기는 같은 함수(v2.plans.build_plan)로 plan을 만들어
plan_hash를 run.json에 기록하므로 이 파일은 검토·공유용 파생물이다 (GitHub 커밋은 선택).

    python tools/build_exposure_plan.py --manifests data_manifests/pm224_v2_p11 --subset r101 --cond tum_0050 \
        --exposure 4 --out plans/r101/tum_0050_x04
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "code"))

from v2.ids import atomic_write_text, exposure_label, write_json  # noqa: E402
from v2.manifests import V2Manifests  # noqa: E402
from v2.plans import build_plan, plan_csv_text  # noqa: E402


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifests", required=True)
    p.add_argument("--subset", required=True)
    p.add_argument("--cond", required=True)
    p.add_argument("--exposure", type=int, required=True)
    p.add_argument("--out", required=True, help="출력 경로 접두사 (.csv와 .json이 생김)")
    a = p.parse_args(argv)
    m = V2Manifests(a.manifests)
    meta, rows = build_plan(m, a.subset, a.cond, a.exposure)
    for ext in (".csv", ".json"):
        if os.path.exists(a.out + ext):
            raise SystemExit(f"{a.out + ext} exists; plans are never overwritten")
    atomic_write_text(a.out + ".csv", plan_csv_text(rows))
    write_json(a.out + ".json", meta)
    print(f"{exposure_label(a.exposure)} {a.subset}/{a.cond}: {meta['n_items']} items, plan_hash={meta['plan_hash'][:12]}")


if __name__ == "__main__":
    main()
