"""이미지 읽기와 CPU 캐시. 학습 입력은 manifest가 허용한 ID로만 정한다 (디렉터리 glob 금지).

- ImageStore: original_id/generated_id -> 승인된 root 안의 실제 파일 (상대 symlink는 resolve 후 root 안인지 검사).
- build_cache: 필요한 이미지를 한 번 디코딩해 pixel_sha256을 확인한 뒤 uint8 배열 파일(np.memmap)로 저장.
  캐시 키 = data_version + (ID, pixel_sha256) 목록 + shape 의 SHA256. subset 이름이 같아도 내용이 다르면 다른 캐시다.
- PlanImages / EvalImages: plan item 또는 평가 ID -> 캐시 행.
GPU 전체 상주는 하지 않는다 (배치마다 CPU 배열을 GPU로 옮긴다).
"""
import hashlib
import json
import os
import tempfile

import numpy as np

from v2.ids import atomic_write_text, sha256_json


def pixel_sha256(arr):
    a = np.ascontiguousarray(arr, dtype=np.uint8)
    return hashlib.sha256(a.tobytes()).hexdigest()


def load_rgb(path, shape):
    from PIL import Image
    with Image.open(path) as im:
        if im.mode != "RGB":
            raise ValueError(f"{path}: mode {im.mode}, expected RGB (no silent conversion)")
        a = np.asarray(im, dtype=np.uint8)
    if list(a.shape) != list(shape):
        raise ValueError(f"{path}: shape {a.shape} != {tuple(shape)}")
    return np.ascontiguousarray(a)


class ImageStore:
    def __init__(self, manifests, pool_root, gen_root=None, gen_rows=None):
        if not pool_root or not os.path.isdir(pool_root):
            raise FileNotFoundError(f"pool root not found: {pool_root!r} (전달본을 푼 pathmnist224_TUM_seed11 폴더)")
        self.m = manifests
        self.pool_root = os.path.realpath(pool_root)
        self.gen_root = os.path.realpath(gen_root) if gen_root else None
        self.gen = {r["generated_id"]: r for r in (gen_rows or [])}

    @staticmethod
    def _inside(root, path):
        real = os.path.realpath(path)
        if os.path.commonpath([root, real]) != root:
            raise ValueError(f"{path} resolves outside the approved root {root}")
        return real

    def entry(self, key):
        """(key, 실제 경로, 기대 pixel_sha256)."""
        if key in self.m.by_id:
            r = self.m.by_id[key]
            return key, self._inside(self.pool_root, os.path.join(self.pool_root, r["relative_path"])), r["pixel_sha256"]
        if key in self.gen:
            if self.gen_root is None:
                raise ValueError("generated images requested but no gen_root given")
            g = self.gen[key]
            return key, self._inside(self.gen_root, os.path.join(self.gen_root, g["relative_path"])), g["pixel_sha256"]
        raise KeyError(f"unknown image key {key}")


def cache_fingerprint(data_version, entries, shape):
    return sha256_json(dict(data_version=data_version, shape=list(shape), images=[[k, h] for k, _, h in entries]))


def build_cache(store, keys, cache_root, shape, log=print):
    """keys 순서대로 이미지를 담은 memmap을 돌려준다. 이미 같은 fingerprint 캐시가 완성돼 있으면 재사용."""
    entries = [store.entry(k) for k in keys]
    fp = cache_fingerprint(store.m.data_version, entries, shape)
    os.makedirs(cache_root, exist_ok=True)
    data_path = os.path.join(cache_root, f"{fp}.u8")
    meta_path = os.path.join(cache_root, f"{fp}.json")
    n, per = len(entries), int(np.prod(shape))
    if os.path.isfile(meta_path) and os.path.isfile(data_path):
        meta = json.load(open(meta_path, encoding="utf-8"))
        if meta.get("fingerprint") != fp or meta.get("complete") is not True or meta.get("n") != n:
            raise ValueError(f"stale or incomplete cache {meta_path}; delete it and rebuild")
        if os.path.getsize(data_path) != n * per:
            raise ValueError(f"cache size mismatch {data_path}")
        return np.memmap(data_path, dtype=np.uint8, mode="r", shape=(n, *shape)), fp
    fd, tmp = tempfile.mkstemp(prefix=".cache-", dir=cache_root)
    os.close(fd)
    try:
        mm = np.memmap(tmp, dtype=np.uint8, mode="w+", shape=(n, *shape))
        for i, (key, path, want) in enumerate(entries):
            a = load_rgb(path, shape)
            got = pixel_sha256(a)
            if got != want:
                raise ValueError(f"pixel hash mismatch for {key} ({path}): {got} != {want}")
            mm[i] = a
            if log and (i + 1) % 5000 == 0:
                log(f"[cache] {i + 1}/{n}")
        mm.flush()
        del mm
        os.replace(tmp, data_path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    atomic_write_text(meta_path, json.dumps(dict(fingerprint=fp, n=n, shape=list(shape), complete=True,
                                                 keys_hash=sha256_json(list(keys)))))
    return np.memmap(data_path, dtype=np.uint8, mode="r", shape=(n, *shape)), fp


class PlanImages:
    """plan item -> 이미지 key. orig: 모든 slot이 원본. gen: slot 0 원본, slot j>=1 생성본(parent, j)."""

    def __init__(self, plan_rows, sample_source, gen_map=None):
        self.rows = plan_rows
        keys = []
        for r in plan_rows:
            if sample_source == "orig" or r["slot_j"] == 0:
                keys.append(r["original_id"])
            elif sample_source == "gen":
                g = gen_map[(r["original_id"], r["slot_j"])]
                keys.append(g["generated_id"])
            else:
                raise ValueError("sample_source must be orig or gen")
        self.item_keys = keys
        self.unique_keys = sorted(set(keys))
        pos = {k: i for i, k in enumerate(self.unique_keys)}
        self.item_row = np.asarray([pos[k] for k in keys], dtype=np.int64)
        self.labels = np.asarray([r["class_id"] for r in plan_rows], dtype=np.int64)
        self.original = [r["original_id"] for r in plan_rows]

    def attach(self, array):
        self.array = array

    def batch(self, items):
        rows = self.item_row[items]
        return np.asarray(self.array[rows]), self.labels[items]


class EvalImages:
    def __init__(self, manifests, ids):
        self.ids = list(ids)
        self.labels = np.asarray([manifests.label(i) for i in self.ids], dtype=np.int64)

    def attach(self, array):
        self.array = array

    def batches(self, bs):
        for lo in range(0, len(self.ids), bs):
            yield np.asarray(self.array[lo:lo + bs])
