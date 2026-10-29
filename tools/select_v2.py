#!/usr/bin/env python3
"""검증(val_select) 결과만으로 k* 또는 최종 후보를 고르고 selection_lock.json을 쓴다. test 지표는 읽지 않는다.

    python tools/select_v2.py --selection k_star --comparisons configs/comparisons_v2.json \
        --results results --out results/analysis/selection_lock_k_star.json
    python tools/select_v2.py --selection final --k-star-lock results/analysis/selection_lock_k_star.json ...

이미 잠긴 파일이 있으면 바꾸지 않는다 (같은 결과면 'already locked', 다르면 실패). 잠근 뒤 시드 66-110을
추가해도 k*를 다시 고르지 않는다. 유효 후보가 없으면 status=no_eligible_candidate로 끝난다.
"""
import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "code"))

from v2.ids import read_json, sha256_file, sha256_json, write_json  # noqa: E402
from v2.results import now  # noqa: E402
from v2.selection import select, validation_view  # noqa: E402


def load_views(results_root):
    views = []
    for p in glob.glob(os.path.join(results_root, "**", "run.json"), recursive=True):
        with open(p, encoding="utf-8") as f:
            rec = json.load(f)
        if rec.get("schema") == 2 and rec.get("record_kind") == "run":
            views.append(validation_view(rec))
    return views


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--selection", required=True, choices=["k_star", "final"])
    p.add_argument("--comparisons", required=True)
    p.add_argument("--results", default="results")
    p.add_argument("--k-star-lock", default=None)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    reg = read_json(a.comparisons)
    sel = reg["selections"][a.selection]
    seeds = reg["seeds"]["selection"]
    k_star, k_lock_hash = None, None
    if sel.get("requires") == "k_star":
        if not a.k_star_lock:
            raise SystemExit("--k-star-lock is required for this selection")
        kl = read_json(a.k_star_lock)
        if kl.get("status") != "locked":
            raise SystemExit("k_star lock is not locked")
        k_star, k_lock_hash = int(kl["selected"]["exposure"]), sha256_file(a.k_star_lock)
    res = select(load_views(a.results), sel, seeds, k_star)
    lock = dict(schema=2, record_kind="selection_lock", selection_id=a.selection,
                status="locked" if res["selected"] else "no_eligible_candidate",
                data_version=reg["data_version"], registry_id=reg["registry_id"],
                comparisons_sha256=sha256_file(a.comparisons), rule=sel, metric=sel["metric"],
                checkpoint=sel["checkpoint"], seeds=seeds, k_star=k_star, k_star_lock_sha256=k_lock_hash,
                candidates=res["candidates"], control=res["control"], selected=res["selected"],
                protocol_hashes=res["protocol_hashes"], inputs_hash=res["inputs_hash"],
                preregistration=("partial: the selection rule was fixed before these runs, but the project had "
                                 "already looked at validation and test results during development"),
                created=now())
    core = {k: v for k, v in lock.items() if k != "created"}
    if os.path.exists(a.out):
        old = read_json(a.out)
        if sha256_json({k: v for k, v in old.items() if k != "created"}) == sha256_json(core):
            print(f"already locked (unchanged): {a.out}")
            return old
        raise SystemExit(f"{a.out} already exists with a different content; a lock is never re-selected")
    write_json(a.out, lock)
    print(f"{lock['status']}: {a.selection} -> {res['selected'] and {k: res['selected'][k] for k in ('method', 'sample_source', 'exposure')}}")
    if not res["selected"]:
        sys.exit(2)
    return lock


if __name__ == "__main__":
    main()
