#!/usr/bin/env python3
"""희소 클래스 돌리기용 클래스별 순서 파일을 만든다: data_manifests/<dv>/rare_orders/<subset>.json

TUM 외 8개 클래스(ADI..STR)마다 전달본 1,000장의 순서를 TUM과 같은 규칙으로 정한다:
    sorted(source_index) -> numpy Generator(PCG64(SeedSequence([subset 번호, class_id]))) 순열
조건 str_0050이면 STR 순서의 앞 50장을 쓴다. 같은 규칙에 class_id=8을 넣으면 기존 tum_order.json과 같아야 하므로
만들 때마다 그것을 먼저 확인한다 (numpy 버전 차이 검출).

    python tools/build_rare_orders.py --manifests data_manifests/pm224_v2_p11 --subsets r101
    python tools/build_rare_orders.py --manifests data_manifests/pm224_v2_p11 --subsets r101 --verify-existing

작은 JSON(숫자 목록)만 쓰고 이미지는 읽지 않는다. 커밋된 파일은 덮어쓰지 않는다 (tum_order.json과 같은 동결 원칙).
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "code"))

from v2.ids import TUM, read_json, write_json  # noqa: E402
from v2.manifests import make_rare_order, rare_orders_record, read_legacy  # noqa: E402


def build(manifest_dir, subset):
    import numpy as np
    meta = read_json(os.path.join(manifest_dir, "metadata.json"))
    legacy = read_legacy(os.path.join(manifest_dir, "legacy"))
    tum = read_json(os.path.join(manifest_dir, "subsets", subset, "tum_order.json"))["tum_source_indices"]
    if make_rare_order(legacy["selection"], subset, TUM) != tum:
        raise SystemExit(f"{subset}: 같은 규칙으로 만든 TUM 순서가 커밋된 tum_order.json과 다릅니다 (numpy 버전?)")
    orders = {c: make_rare_order(legacy["selection"], subset, c) for c in range(TUM)}
    return rare_orders_record(meta["data_version"], subset, orders, np.__version__)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifests", required=True)
    p.add_argument("--subsets", nargs="+", default=["r101"])
    p.add_argument("--verify-existing", action="store_true")
    a = p.parse_args()
    out_dir = os.path.join(a.manifests, "rare_orders")
    for s in a.subsets:
        rec = build(a.manifests, s)
        path = os.path.join(out_dir, f"{s}.json")
        if os.path.exists(path):
            old = read_json(path)
            if not a.verify_existing:
                raise SystemExit(f"{path} 이미 있음. 다시 쓰지 않습니다 (--verify-existing으로 비교만)")
            same = old["orders_hash"] == rec["orders_hash"] and old["orders"] == rec["orders"]
            print(f"[{s}] {'같음' if same else '다름!'} (orders_hash {old['orders_hash'][:12]})")
            if not same:
                raise SystemExit(1)
            continue
        if a.verify_existing:
            raise SystemExit(f"{path} 없음")
        write_json(path, rec, indent=None)
        print(f"[{s}] 저장: {path} (orders_hash {rec['orders_hash'][:12]}, numpy {rec['numpy_version']})")


if __name__ == "__main__":
    main()
