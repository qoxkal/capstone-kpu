#!/usr/bin/env python3
"""전달본(pathmnist224_TUM_seed11)의 고정 풀을 v2 manifest로 가져오고, 필요하면 기존 로더용 링크 폴더를 만든다.
새 풀을 뽑지 않는다 (tools/prepare_pathmnist_splits.py와 다른 도구).

1) build: 전달본 기록 파일 -> data_manifests/<data_version>/  (GitHub에 올리는 작은 파일)
    python tools/build_data_v2.py build --legacy-dir <전달본 루트(selection_indices.json, manifests/ 포함)> \
        --tar-sums <SHA256SUMS.txt> --out data_manifests/pm224_v2_p11
   이미 만든 폴더가 있으면 덮어쓰지 않는다. --verify-existing 을 주면 다시 계산해 같은지만 확인한다.

2) link: 계산 노드에서 기존 로더(현아 dataset_path.py, 보민 common/data.py)용 상대 symlink 폴더를 만든다.
    python tools/build_data_v2.py link --manifests data_manifests/pm224_v2_p11 \
        --pool-root /local_datasets/$USER/pathmnist224_TUM_seed11 --link-root /local_datasets/$USER/pm224_v2_p11/links
   결과: <link-root>/subsets/<r>/conditions/<cond>/{train,val,test}/<00_ADI..08_TUM>/
   val 폴더는 공식 val 전체다 (P2의 val 역할 분할은 manifest 기반 로더 code/v2가 적용).

Seraph에서는 할당받은 계산 노드에서만 실행한다 (master 노드 금지).
"""
import argparse
import csv
import io
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "code"))

from v2.ids import CLASS_FOLDERS, CONDITIONS, NUM_CLASSES, read_json, sha256_file, sha256_json, write_json  # noqa: E402
from v2.manifests import (LEGACY_EVIDENCE_FILES, LEGACY_SUBSET, OPTIONAL_EVIDENCE_FILES, V2Manifests,  # noqa: E402
                          canonical_pool, check_val_roles, make_tum_order, make_val_roles, overlap_rows,
                          pool_manifest_hash, read_legacy, tum_order_record, val_roles_record)

DEFAULT_SUBSETS = ["r011", "r101", "r102", "r103", "r104", "r105"]


def git_rev():
    import subprocess
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=os.path.dirname(HERE), capture_output=True,
                              text=True, timeout=10).stdout.strip() or None
    except Exception:
        return None


def build_into(staging, a):
    import numpy as np
    legacy = read_legacy(a.legacy_dir)
    dv = a.data_version
    shape = [a.image_size, a.image_size, 3]
    os.makedirs(os.path.join(staging, "legacy", "manifests"), exist_ok=True)
    copied = []
    for rel in LEGACY_EVIDENCE_FILES + OPTIONAL_EVIDENCE_FILES:
        src = os.path.join(a.legacy_dir, rel)
        if os.path.isfile(src):
            shutil.copyfile(src, os.path.join(staging, "legacy", rel))
            copied.append(rel)
    if a.tar_sums:
        shutil.copyfile(a.tar_sums, os.path.join(staging, "legacy", "SHA256SUMS.txt"))
        if "SHA256SUMS.txt" not in copied:
            copied.append("SHA256SUMS.txt")
    pool = canonical_pool(legacy, dv)
    for r in pool:
        r["image_shape"] = shape
    roles = make_val_roles(legacy["rows"]["val"])
    check_val_roles(roles, [r["source_index"] for r in legacy["rows"]["val"]])
    write_json(os.path.join(staging, "val_roles.json"), val_roles_record(dv, roles, np.__version__), indent=None)
    orders = {}
    for s in a.subsets:
        orders[s] = make_tum_order(legacy["selection"], s)
        write_json(os.path.join(staging, "subsets", s, "tum_order.json"),
                   tum_order_record(dv, s, orders[s], np.__version__), indent=None)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=["n", "subset_a", "subset_b", "shared"], lineterminator="\n")
    w.writeheader()
    w.writerows(overlap_rows(orders))
    with open(os.path.join(staging, "overlap_report.csv"), "w", encoding="utf-8", newline="") as f:
        f.write(buf.getvalue())
    files = {}
    for root, _, names in os.walk(staging):
        for n in names:
            p = os.path.join(root, n)
            rel = os.path.relpath(p, staging).replace(os.sep, "/")
            files[rel] = sha256_file(p)
    counts = {s: [sum(1 for r in legacy["rows"][s] if r["class_id"] == c) for c in range(NUM_CLASSES)]
              for s in ("train", "val", "test")}
    meta = dict(
        schema="pm224_v2_metadata", data_version=dv, image_shape=shape,
        delivery=dict(name="pathmnist224_TUM_seed11", evidence_files=sorted(copied),
                      selection_rule_from_delivery="NumPy PCG64 with SeedSequence([11, class_id]); first 1000 of a per-class permutation"),
        subsets=list(a.subsets), main_subset="r101" if "r101" in a.subsets else a.subsets[0],
        pool_manifest_hash=pool_manifest_hash(pool), val_roles_hash=sha256_json(roles),
        tum_order_hashes={s: sha256_json(o) for s, o in orders.items()},
        class_counts=counts, conditions=list(CONDITIONS),
        canonical_files=["legacy/manifests/{train,val,test}_pool.csv", "legacy/selection_indices.json",
                         "subsets/*/tum_order.json", "val_roles.json"],
        derived_not_committed=["condition member lists", "exposure plans", "link folders", "image caches"],
        patient_independence_verified=False,
        verification=dict(
            manifest_internal_consistency="passed (tools/build_data_v2.py read_legacy)",
            delivery_tar_sha256=a.tar_check,
            pixels_vs_manifest="not_run (tools/check_data_v2.py --pool-root ... --level pixels)",
            official_npz="not_run (needs pathmnist_224.npz)"),
        generator=dict(tool="tools/build_data_v2.py", git_commit=git_rev(), numpy_version=np.__version__),
        files=files)
    write_json(os.path.join(staging, "metadata.json"), meta)
    return meta


def cmd_build(a):
    out = os.path.abspath(a.out)
    if os.path.exists(out):
        if not a.verify_existing:
            raise SystemExit(f"{out} exists. Committed tum_order.json files are authoritative; use --verify-existing "
                             "to recompute and compare, never to rewrite.")
        tmp = tempfile.mkdtemp(prefix=".verify-", dir=os.path.dirname(out))
        try:
            meta = build_into(tmp, a)
            old = read_json(os.path.join(out, "metadata.json"))
            diff = [k for k in ("pool_manifest_hash", "val_roles_hash", "tum_order_hashes") if old[k] != meta[k]]
            if diff:
                raise SystemExit(f"recomputed manifests differ from {out}: {diff} (numpy version? committed files stay authoritative)")
            print(f"verified: recomputation matches {out}")
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        return
    os.makedirs(os.path.dirname(out), exist_ok=True)
    staging = tempfile.mkdtemp(prefix=".build-", dir=os.path.dirname(out))
    try:
        meta = build_into(staging, a)
        os.rename(staging, out)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    V2Manifests(out)  # 다시 읽어 일관성 확인
    print(f"built {out}: subsets={meta['subsets']} pool_hash={meta['pool_manifest_hash'][:12]}")


def _rel_link(target, link):
    os.makedirs(os.path.dirname(link), exist_ok=True)
    os.symlink(os.path.relpath(target, os.path.dirname(link)), link, target_is_directory=os.path.isdir(target))


def cmd_link(a):
    m = V2Manifests(a.manifests)
    pool_root = os.path.realpath(a.pool_root)
    link_root = os.path.abspath(a.link_root)
    done = os.path.join(link_root, ".complete.json")
    sig = dict(data_version=m.data_version, pool_manifest_hash=m.pool_hash,
               tum_order_hashes=m.meta["tum_order_hashes"], pool_root_name=os.path.basename(pool_root))
    if os.path.exists(link_root):
        if os.path.isfile(done) and read_json(done) == sig:
            print(f"links already complete for this manifest: {link_root}")
            return
        raise SystemExit(f"{link_root} exists without a matching completion signature; remove it deliberately")
    for split, folder in (("val", "pool/val"), ("test", "pool/test")):
        for c in CLASS_FOLDERS:
            if not os.path.isdir(os.path.join(pool_root, folder, c)):
                raise SystemExit(f"pool folder missing: {os.path.join(pool_root, folder, c)}")
    os.makedirs(os.path.dirname(link_root), exist_ok=True)
    staging = tempfile.mkdtemp(prefix=".links-", dir=os.path.dirname(link_root))
    try:
        for s in m.meta["subsets"]:
            for cond in CONDITIONS:
                base = os.path.join(staging, "subsets", s, "conditions", cond)
                for oid in m.train_ids(s, cond):
                    r = m.by_id[oid]
                    src = os.path.join(pool_root, r["relative_path"])
                    if not os.path.isfile(src):
                        raise SystemExit(f"pool image missing: {src}")
                    _rel_link(src, os.path.join(base, "train", CLASS_FOLDERS[r["class_id"]], os.path.basename(src)))
                for split in ("val", "test"):
                    for c in CLASS_FOLDERS:
                        _rel_link(os.path.join(pool_root, "pool", split, c), os.path.join(base, split, c))
        os.rename(staging, link_root)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    # 링크가 승인된 pool 안을 가리키는지 확인 (이동 후 상대 경로가 깨지지 않았는지도 같은 검사로 확인 가능)
    bad = check_links(link_root, pool_root)
    if bad:
        shutil.rmtree(link_root, ignore_errors=True)
        raise SystemExit(f"links resolve outside the pool root: {bad[:3]}")
    write_json(done, sig)
    print(f"links created under {link_root}")


def check_links(link_root, pool_root):
    pool_root = os.path.realpath(pool_root)
    bad = []
    for root, dirs, names in os.walk(link_root):
        for n in dirs + names:
            p = os.path.join(root, n)
            if os.path.islink(p):
                real = os.path.realpath(p)
                if not os.path.exists(real) or os.path.commonpath([pool_root, real]) != pool_root:
                    bad.append(p)
    return bad


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--legacy-dir", required=True)
    b.add_argument("--tar-sums", default=None, help="전달본 tar의 SHA256SUMS.txt (증거로 복사)")
    b.add_argument("--tar-check", default="not_run", help="tar sha256sum -c 결과를 사람이 적는다 (예: 'passed on <date>, <where>')")
    b.add_argument("--out", required=True)
    b.add_argument("--data-version", default="pm224_v2_p11")
    b.add_argument("--subsets", default=",".join(DEFAULT_SUBSETS))
    b.add_argument("--image-size", type=int, default=224)
    b.add_argument("--verify-existing", action="store_true")
    l_ = sub.add_parser("link")
    l_.add_argument("--manifests", required=True)
    l_.add_argument("--pool-root", required=True)
    l_.add_argument("--link-root", required=True)
    a = p.parse_args(argv)
    if a.cmd == "build":
        a.subsets = [s for s in a.subsets.split(",") if s]
        if LEGACY_SUBSET not in a.subsets:
            raise SystemExit("r011 (delivered order) must be kept")
        cmd_build(a)
    else:
        cmd_link(a)


if __name__ == "__main__":
    main()
