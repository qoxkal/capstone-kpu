#!/usr/bin/env python3
"""v2 데이터 검사. 검사 수준을 나눠서 실행하고, 각 수준을 passed/failed/not_run으로 보고한다.

    python tools/check_data_v2.py --manifests data_manifests/pm224_v2_p11                       # logic만
    python tools/check_data_v2.py --manifests ... --tar-dir <tar 7개 + SHA256SUMS.txt 폴더>       # tar 해시·내부 경로
    python tools/check_data_v2.py --manifests ... --pool-root <pathmnist224_TUM_seed11> --pixels   # 파일 + 픽셀 해시
    python tools/check_data_v2.py --manifests ... --npz pathmnist_224.npz                         # 공식 원본 대조
    python tools/check_data_v2.py --manifests ... --link-root <links>  --pool-root ...              # 링크 폴더
    python tools/check_data_v2.py --manifests ... --gen-manifest G.csv --gen-binding B.json --subset r101 --cond tum_0050 --exposure 4
    --report data_manifests/pm224_v2_p11/verification/<이름>.json 으로 결과를 남긴다.

수준: logic(내부 논리) / tar / files / pixels / npz / links / generated. 수준끼리 서로를 대신하지 않는다.
예: pixels 통과는 '전달본 PNG = manifest 해시'이지 '공식 NPZ와 같다'(npz)는 뜻이 아니다.
"""
import argparse
import hashlib
import os
import platform
import sys
import tarfile
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "code"))

from v2.ids import CLASS_FOLDERS, CONDITIONS, TUM, read_json, sha256_file, write_json  # noqa: E402
from v2.manifests import V2Manifests, load_binding, read_generated, validate_generated  # noqa: E402

DELIVERY_ROOT = "pathmnist224_TUM_seed11"


class Report:
    def __init__(self):
        self.levels = {}

    def run(self, name, fn):
        try:
            detail = fn()
            self.levels[name] = dict(status="passed", detail=detail)
        except Exception as e:  # 검사 실패는 보고서에 남기고 계속한다
            self.levels[name] = dict(status="failed", error=f"{type(e).__name__}: {e}")
        print(f"[{self.levels[name]['status']}] {name}", self.levels[name].get("error", ""), flush=True)


def check_logic(m):
    nontum = None
    for s, order in m.tum_orders.items():
        prev = set()
        for cond in CONDITIONS:
            ids = m.train_ids(s, cond)
            tum = {i for i in ids if m.label(i) == TUM}
            non = [i for i in ids if m.label(i) != TUM]
            if nontum is None:
                nontum = non
            if non != nontum:
                raise ValueError(f"{s}/{cond}: non-TUM list differs")
            if cond != "balanced_1000" and not prev <= tum:
                raise ValueError(f"{s}: nesting broken at {cond}")
            prev = tum if cond != "balanced_1000" else prev
            if ids != sorted(ids, key=lambda o: (m.label(o), int(o.split(':')[2]))):
                raise ValueError("train ids are not sorted by (class_id, source_index)")
        n_full = len(m.train_ids(s, "balanced_1000"))
        if n_full != 9000:
            raise ValueError(f"{s}: balanced_1000 has {n_full}")
    import csv
    with open(os.path.join(m.dir, "overlap_report.csv"), encoding="utf-8") as f:
        ov = {(int(r["n"]), r["subset_a"], r["subset_b"]): int(r["shared"]) for r in csv.DictReader(f)}
    for (n, a, b), v in ov.items():
        if ov[(n, b, a)] != v:
            raise ValueError("overlap report is not symmetric")
        if a == b and v != n:
            raise ValueError("overlap diagonal must equal n")
    test_ids = m.eval_ids("test")
    vt = {r: len(m.eval_ids("val", r)) for r in ("val_select", "val_cal", "val_feedback")}
    return dict(subsets=sorted(m.tum_orders), nontum_train=len(nontum), test=len(test_ids), val_roles=vt,
                pixel_hashes_unique=True, patient_independence_verified=False)


def check_tar(tar_dir):
    sums = os.path.join(tar_dir, "SHA256SUMS.txt")
    lines = [ln.split() for ln in open(sums, encoding="utf-8") if ln.strip()]
    out = {}
    for h, name in lines:
        got = sha256_file(os.path.join(tar_dir, name))
        if got != h:
            raise ValueError(f"{name}: sha256 mismatch")
        with tarfile.open(os.path.join(tar_dir, name)) as t:
            for mem in t.getmembers():
                p = mem.name
                if p.startswith("/") or ".." in p.split("/") or not (p == DELIVERY_ROOT or p.startswith(DELIVERY_ROOT + "/")):
                    raise ValueError(f"{name}: unsafe member path {p}")
                if mem.issym() or mem.islnk():
                    target = os.path.normpath(os.path.join(os.path.dirname(p), mem.linkname)) if mem.issym() else mem.linkname
                    if target.startswith("..") or not target.startswith(DELIVERY_ROOT):
                        raise ValueError(f"{name}: link {p} -> {mem.linkname} leaves the delivery folder")
                elif not (mem.isfile() or mem.isdir()):
                    raise ValueError(f"{name}: unsupported member type {p}")
        out[name] = "sha256 ok, members inside delivery folder"
    return out


def check_files(m, pool_root, pixels, sample):
    from v2.data import load_rgb, pixel_sha256
    root = os.path.realpath(pool_root)
    shape = m.meta["image_shape"]
    rows = m.pool_rows if not sample else m.pool_rows[::max(1, len(m.pool_rows) // sample)]
    n_ok = 0
    for r in rows:
        p = os.path.join(root, r["relative_path"])
        real = os.path.realpath(p)
        if os.path.commonpath([root, real]) != root or not os.path.isfile(real):
            raise ValueError(f"missing or outside pool root: {p}")
        if pixels:
            got = pixel_sha256(load_rgb(real, shape))
            if got != r["pixel_sha256"]:
                raise ValueError(f"pixel hash mismatch: {r['relative_path']}")
        n_ok += 1
    return dict(checked=n_ok, of=len(m.pool_rows), pixels=bool(pixels), sampled=bool(sample))


def check_npz(m, npz):
    import numpy as np
    md5 = hashlib.md5()
    with open(npz, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            md5.update(b)
    want_md5 = read_json(os.path.join(m.dir, "legacy", "dataset_config.json")).get("source_md5")
    if want_md5 and md5.hexdigest() != want_md5:
        raise ValueError(f"NPZ md5 {md5.hexdigest()} != delivery config {want_md5}")
    by_split = {}
    for r in m.pool_rows:
        by_split.setdefault(r["official_split"], {})[r["source_index"]] = r
    n = 0
    with zipfile.ZipFile(npz) as z:
        for split in ("train", "val", "test"):
            with z.open(f"{split}_labels.npy") as f:
                labels = np.load(f).reshape(-1)
            with z.open(f"{split}_images.npy") as stream:
                version = np.lib.format.read_magic(stream)
                shape, fortran, dtype = (np.lib.format.read_array_header_1_0(stream) if version == (1, 0)
                                         else np.lib.format.read_array_header_2_0(stream))
                row = int(np.prod(shape[1:]))
                want = by_split[split]
                for i in range(shape[0]):
                    raw = stream.read(row)
                    if i in want:
                        if hashlib.sha256(raw).hexdigest() != want[i]["pixel_sha256"]:
                            raise ValueError(f"{split}[{i}] pixels differ from manifest")
                        if int(labels[i]) != want[i]["class_id"]:
                            raise ValueError(f"{split}[{i}] label differs")
                        n += 1
    if n != len(m.pool_rows):
        raise ValueError(f"matched {n} of {len(m.pool_rows)} manifest rows")
    return dict(md5=md5.hexdigest(), matched=n)


def check_links(m, link_root, pool_root):
    sys.path.insert(0, HERE)
    from build_data_v2 import check_links as bad_links
    bad = bad_links(link_root, pool_root)
    if bad:
        raise ValueError(f"{len(bad)} links resolve outside the pool or are broken, e.g. {bad[:2]}")
    for s in m.tum_orders:
        for cond in CONDITIONS:
            base = os.path.join(link_root, "subsets", s, "conditions", cond, "train")
            counts = [len(os.listdir(os.path.join(base, c))) for c in CLASS_FOLDERS]
            n = 1000 if cond == "balanced_1000" else int(cond[4:])
            if counts != [1000] * 8 + [n]:
                raise ValueError(f"{s}/{cond}: link counts {counts}")
    return dict(link_root_checked=True)


def check_generated(m, a):
    rows = read_generated(a.gen_manifest)
    binding = load_binding(a.gen_binding)
    chosen = validate_generated(rows, binding, m.tum_parents(a.subset, a.cond), m.by_id, a.exposure)
    return dict(accepted_used=len(chosen), rows=len(rows))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifests", required=True)
    p.add_argument("--tar-dir")
    p.add_argument("--pool-root")
    p.add_argument("--pixels", action="store_true")
    p.add_argument("--sample", type=int, default=0, help="pixels를 N장만 표본 검사 (0=전체)")
    p.add_argument("--npz")
    p.add_argument("--link-root")
    p.add_argument("--gen-manifest")
    p.add_argument("--gen-binding")
    p.add_argument("--subset")
    p.add_argument("--cond")
    p.add_argument("--exposure", type=int)
    p.add_argument("--report")
    a = p.parse_args(argv)
    rep = Report()
    m = None
    try:
        m = V2Manifests(a.manifests)
        rep.levels["load"] = dict(status="passed")
    except Exception as e:
        rep.levels["load"] = dict(status="failed", error=f"{type(e).__name__}: {e}")
        print("[failed] load", e)
    if m is not None:
        rep.run("logic", lambda: check_logic(m))
        if a.tar_dir:
            rep.run("tar", lambda: check_tar(a.tar_dir))
        if a.pool_root and not a.link_root:
            rep.run("pixels" if a.pixels else "files", lambda: check_files(m, a.pool_root, a.pixels, a.sample))
        if a.npz:
            rep.run("npz", lambda: check_npz(m, a.npz))
        if a.link_root:
            rep.run("links", lambda: check_links(m, a.link_root, a.pool_root))
        if a.gen_manifest:
            rep.run("generated", lambda: check_generated(m, a))
    for lvl in ("tar", "files", "pixels", "npz", "links", "generated"):
        rep.levels.setdefault(lvl, dict(status="not_run"))
    out = dict(schema="pm224_v2_check_report", data_version=m.data_version if m else None,
               created=time.strftime("%Y-%m-%d %H:%M:%S"), host_os=platform.system(),
               python=platform.python_version(), levels=rep.levels)
    if a.report:
        write_json(a.report, out)
    failed = [k for k, v in rep.levels.items() if v["status"] == "failed"]
    if failed:
        print("FAILED:", failed)
        sys.exit(1)
    print("checks passed:", [k for k, v in rep.levels.items() if v["status"] == "passed"])


if __name__ == "__main__":
    main()
