"""전달본(pathmnist224_TUM_seed11) adapter, 부분집합·val 역할·조건 목록, 생성본 manifest 검증.

Torch를 import하지 않는다. NumPy는 r101-r105 순서와 val 역할을 만들 때만 쓴다.
새 풀을 뽑지 않는다: 이미지 집합은 항상 전달본의 selection_indices.json과 풀 CSV다.
"""
import csv
import json
import math
import os
import re

from v2.ids import (CLASS_FOLDERS, CLASS_NAMES, NUM_CLASSES, SPLITS, TUM, TUM_BUDGETS, VAL_ROLES,
                    check_subset_id, cond_n, original_id, parse_original_id, rare_class, read_json, sha256_file,
                    sha256_json)

LEGACY_COLUMNS = ["path", "split", "source_index", "class_id", "class_name", "selection_rank", "pixel_sha256"]
LEGACY_CLASS_NAMES = ("adipose", "background", "debris", "lymphocytes", "mucus", "smooth muscle",
                      "normal colon mucosa", "cancer-associated stroma", "colorectal adenocarcinoma epithelium")
LEGACY_SUBSET = "r011"
LEGACY_EVIDENCE_FILES = ("selection_indices.json", "dataset_config.json", "validation_report.json",
                         "manifests/train_pool.csv", "manifests/val_pool.csv", "manifests/test_pool.csv")
OPTIONAL_EVIDENCE_FILES = ("SHA256SUMS.txt", "rebuild_from_official_npz.py", "verify_dataset.py", "README_ko.txt")
IMAGE_SHAPE = [224, 224, 3]
VAL_ROLE_SEED = 7
VAL_ROLE_FRACTIONS = (0.6, 0.2)
HEX64 = re.compile(r"^[0-9a-f]{64}$")


class MissingAssets(RuntimeError):
    """실물 자료가 없어 진행할 수 없음. 필요한 파일 목록을 메시지에 담는다."""


# ---------------------------------------------------------------- legacy adapter
def legacy_path(split, class_id, source_index):
    return f"pool/{split}/{CLASS_FOLDERS[class_id]}/{split}_{source_index:06d}.png"


def read_legacy(legacy_dir):
    """전달본 기록 파일을 명시적 열 이름으로 읽고 내부 일관성을 검사한다."""
    missing = [f for f in LEGACY_EVIDENCE_FILES if not os.path.isfile(os.path.join(legacy_dir, f))]
    if missing:
        raise MissingAssets(f"전달본 기록 파일이 없음 ({legacy_dir}): {missing}")
    sel_raw = read_json(os.path.join(legacy_dir, "selection_indices.json"))
    if sorted(sel_raw) != [str(c) for c in range(NUM_CLASSES)]:
        raise ValueError("selection_indices.json must have keys '0'..'8'")
    selection = {}
    for c in range(NUM_CLASSES):
        v = sel_raw[str(c)]
        if len(v) != 1000 or len(set(v)) != 1000 or not all(isinstance(i, int) and i >= 0 for i in v):
            raise ValueError(f"selection_indices[{c}] must be 1000 distinct non-negative ints")
        selection[c] = list(v)
    rows = {}
    seen_hash = {}
    for split in SPLITS:
        path = os.path.join(legacy_dir, "manifests", f"{split}_pool.csv")
        with open(path, encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != LEGACY_COLUMNS:
                raise ValueError(f"{path}: columns {reader.fieldnames} != expected {LEGACY_COLUMNS}")
            out = []
            for r in reader:
                if r["split"] != split:
                    raise ValueError(f"{path}: split {r['split']!r} in {split} manifest")
                idx, cid = int(r["source_index"]), int(r["class_id"])
                if not 0 <= cid < NUM_CLASSES:
                    raise ValueError(f"{path}: class_id {cid} out of range")
                if r["class_name"] != LEGACY_CLASS_NAMES[cid]:
                    raise ValueError(f"{path}: class_name {r['class_name']!r} does not match class_id {cid}")
                if r["path"] != legacy_path(split, cid, idx):
                    raise ValueError(f"{path}: unexpected path {r['path']!r}")
                if not HEX64.match(r["pixel_sha256"]):
                    raise ValueError(f"{path}: bad pixel_sha256 for {r['path']}")
                if r["pixel_sha256"] in seen_hash:
                    raise ValueError(f"duplicate pixel hash: {r['path']} and {seen_hash[r['pixel_sha256']]}")
                seen_hash[r["pixel_sha256"]] = r["path"]
                rank = r["selection_rank"]
                out.append(dict(split=split, source_index=idx, class_id=cid, relative_path=r["path"],
                                pixel_sha256=r["pixel_sha256"], selection_rank=int(rank) if rank else None))
            if len({x["source_index"] for x in out}) != len(out):
                raise ValueError(f"{path}: duplicate source_index")
            rows[split] = out
    by_class = {c: {} for c in range(NUM_CLASSES)}
    for r in rows["train"]:
        by_class[r["class_id"]][r["source_index"]] = r["selection_rank"]
    for c in range(NUM_CLASSES):
        want = {i: k + 1 for k, i in enumerate(selection[c])}
        if by_class[c] != want:
            raise ValueError(f"train_pool.csv class {c} does not match selection_indices order/ranks")
    for split in ("val", "test"):
        if any(r["selection_rank"] is not None for r in rows[split]):
            raise ValueError(f"{split}_pool.csv must not carry selection_rank")
    return dict(selection=selection, rows=rows)


def canonical_pool(legacy, data_version):
    """정규화한 풀 행 (adapter 경계에서만 이름을 바꾼다)."""
    out = []
    for split in SPLITS:
        for r in sorted(legacy["rows"][split], key=lambda x: x["source_index"]):
            out.append(dict(data_version=data_version, official_split=split, source_index=r["source_index"],
                            original_id=original_id(data_version, split, r["source_index"]),
                            class_id=r["class_id"], class_name=CLASS_NAMES[r["class_id"]],
                            relative_path=r["relative_path"], pixel_sha256=r["pixel_sha256"],
                            image_shape=IMAGE_SHAPE, source_filename=None))
    return out


def pool_manifest_hash(pool_rows):
    return sha256_json([[r["original_id"], r["class_id"], r["relative_path"], r["pixel_sha256"]] for r in pool_rows])


# ---------------------------------------------------------------- subsets, conditions, roles
def make_tum_order(selection, subset_id):
    """r011 = 전달본 TUM 순서 그대로. rNNN(N>=100) = source_index 오름차순에 PCG64(SeedSequence([N, 8])) 순열."""
    import numpy as np
    check_subset_id(subset_id)
    tum = list(selection[TUM])
    if subset_id == LEGACY_SUBSET:
        return tum
    seed = int(subset_id[1:])
    if seed < 100:
        raise ValueError("new subsets must use seeds >= 100 (r011 is reserved for the delivered order)")
    base = sorted(tum)
    perm = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, TUM]))).permutation(len(base))
    return [base[int(i)] for i in perm]


def make_rare_order(selection, subset_id, class_id):
    """희소 클래스 돌리기용 클래스별 순서. make_tum_order와 같은 규칙(sorted -> PCG64(SeedSequence([N, class_id])))이라
    class_id=8이면 기존 TUM 순서와 같다. r011(전달본 순서)은 TUM에만 있으므로 rNNN(N>=100)만 받는다."""
    import numpy as np
    check_subset_id(subset_id)
    seed = int(subset_id[1:])
    if seed < 100:
        raise ValueError("rare-class orders exist only for rNNN subsets with N >= 100")
    base = sorted(selection[class_id])
    perm = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, int(class_id)]))).permutation(len(base))
    return [base[int(i)] for i in perm]


RARE_ORDER_SCHEMA = "pm224_v2_rare_orders"


def rare_orders_record(data_version, subset_id, orders, numpy_version):
    """TUM 외 8개 클래스의 순서 (키 '0'..'7'). TUM은 subsets/<s>/tum_order.json을 그대로 쓴다."""
    body = {str(c): orders[c] for c in sorted(orders)}
    return dict(schema=RARE_ORDER_SCHEMA, data_version=data_version, subset_id=subset_id,
                rule="per class c: sorted(source_index) permuted by numpy Generator(PCG64(SeedSequence([seed, c])))",
                numpy_version=numpy_version, n=1000, orders_hash=sha256_json(body), orders=body)


def tum_order_record(data_version, subset_id, order, numpy_version):
    rule = ("delivered selection_indices['8'] order" if subset_id == LEGACY_SUBSET else
            "sorted(source_index) permuted by numpy Generator(PCG64(SeedSequence([seed, 8])))")
    return dict(schema="pm224_v2_tum_order", data_version=data_version, subset_id=subset_id, rule=rule,
                numpy_version=numpy_version, n=len(order), tum_source_indices=order)


def make_val_roles(val_rows, seed=VAL_ROLE_SEED):
    """공식 val만 사용. 클래스별 source_index 오름차순 -> PCG64(SeedSequence([7, c])) 순열 -> 60/20/나머지."""
    import numpy as np
    roles = {r: [] for r in VAL_ROLES}
    for c in range(NUM_CLASSES):
        idx = sorted(r["source_index"] for r in val_rows if r["class_id"] == c)
        n = len(idx)
        if n < 3:
            raise ValueError(f"class {c} has {n} val images; each role needs a positive")
        perm = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, c]))).permutation(n)
        shuffled = [idx[int(i)] for i in perm]
        a = math.floor(VAL_ROLE_FRACTIONS[0] * n)
        b = math.floor(VAL_ROLE_FRACTIONS[1] * n)
        if min(a, b, n - a - b) < 1:
            raise ValueError(f"class {c}: val role sizes {a},{b},{n - a - b} must all be >= 1")
        roles["val_select"] += shuffled[:a]
        roles["val_cal"] += shuffled[a:a + b]
        roles["val_feedback"] += shuffled[a + b:]
    return {k: sorted(v) for k, v in roles.items()}


def val_roles_record(data_version, roles, numpy_version):
    return dict(schema="pm224_v2_val_roles", data_version=data_version, seed=VAL_ROLE_SEED,
                rule="per class: sorted source_index, PCG64(SeedSequence([7, class_id])) permutation, "
                     "select=floor(0.6N), cal=floor(0.2N), feedback=rest",
                numpy_version=numpy_version, patient_independence_verified=False,
                roles=roles)


def check_val_roles(roles, val_indices):
    sets = {k: set(v) for k, v in roles.items()}
    if set(sets) != set(VAL_ROLES):
        raise ValueError(f"val roles must be exactly {VAL_ROLES}")
    for i, a in enumerate(VAL_ROLES):
        if len(sets[a]) != len(roles[a]):
            raise ValueError(f"duplicate index inside {a}")
        for b in VAL_ROLES[i + 1:]:
            if sets[a] & sets[b]:
                raise ValueError(f"val roles {a} and {b} overlap")
    union = set().union(*sets.values())
    if union != set(val_indices):
        raise ValueError("val roles must cover the official val set exactly")


def condition_members(train_rows, order, cond):
    """조건의 학습 원본 (class_id, source_index) 정렬 목록. order는 조건의 희소 클래스(rare_class(cond)) 순서이고,
    희소 클래스 외 8개 클래스는 항상 전달본 1,000장 그대로다. TUM 조건이면 기존과 같은 목록이 나온다."""
    n = cond_n(cond)
    rc = rare_class(cond)
    keepset = set(order[:n])
    if len(keepset) != n:
        raise ValueError("rare-class order shorter than condition")
    keep = [r for r in train_rows if r["class_id"] != rc or r["source_index"] in keepset]
    return sorted(keep, key=lambda r: (r["class_id"], r["source_index"]))


def overlap_rows(orders):
    """조건별 부분집합 쌍의 TUM 공유 장수 (대칭)."""
    names = sorted(orders)
    out = []
    for n in TUM_BUDGETS + (1000,):
        for a in names:
            for b in names:
                out.append(dict(n=n, subset_a=a, subset_b=b,
                                shared=len(set(orders[a][:n]) & set(orders[b][:n]))))
    return out


# ---------------------------------------------------------------- v2 manifest bundle
class V2Manifests:
    """data_manifests/<data_version>/ 를 읽어 학습·평가에 필요한 ID 목록과 해시를 준다."""

    def __init__(self, manifest_dir):
        self.dir = manifest_dir
        meta_path = os.path.join(manifest_dir, "metadata.json")
        if not os.path.isfile(meta_path):
            raise MissingAssets(f"{meta_path} 없음: tools/build_data_v2.py로 먼저 만든다")
        self.meta = read_json(meta_path)
        if self.meta.get("schema") != "pm224_v2_metadata":
            raise ValueError("unsupported metadata schema")
        self.data_version = self.meta["data_version"]
        for rel, h in self.meta["files"].items():
            p = os.path.join(manifest_dir, rel)
            if not os.path.isfile(p):
                raise MissingAssets(f"manifest file missing: {p}")
            if sha256_file(p) != h:
                raise ValueError(f"manifest file changed after metadata was written: {rel}")
        self.legacy = read_legacy(os.path.join(manifest_dir, "legacy"))
        self.pool_rows = canonical_pool(self.legacy, self.data_version)
        self.pool_hash = pool_manifest_hash(self.pool_rows)
        if self.pool_hash != self.meta["pool_manifest_hash"]:
            raise ValueError("pool manifest hash differs from metadata.json")
        self.by_id = {r["original_id"]: r for r in self.pool_rows}
        vr = read_json(os.path.join(manifest_dir, "val_roles.json"))
        self.val_roles = vr["roles"]
        check_val_roles(self.val_roles, [r["source_index"] for r in self.legacy["rows"]["val"]])
        self.val_roles_hash = sha256_json(self.val_roles)
        self.tum_orders = {}
        for s in self.meta["subsets"]:
            rec = read_json(os.path.join(manifest_dir, "subsets", s, "tum_order.json"))
            order = rec["tum_source_indices"]
            if sorted(order) != sorted(self.legacy["selection"][TUM]):
                raise ValueError(f"{s}: tum order is not a permutation of the delivered TUM pool")
            if s == LEGACY_SUBSET and order != self.legacy["selection"][TUM]:
                raise ValueError("r011 must equal the delivered TUM order")
            self.tum_orders[s] = order
        # 희소 클래스 돌리기 순서 (선택). metadata.json(동결)에 넣지 않고 파일 안의 orders_hash로 검사한다.
        self.rare_orders = {}
        rdir = os.path.join(manifest_dir, "rare_orders")
        if os.path.isdir(rdir):
            for name in sorted(os.listdir(rdir)):
                if not name.endswith(".json"):
                    continue
                rec = read_json(os.path.join(rdir, name))
                s = rec.get("subset_id")
                if rec.get("schema") != RARE_ORDER_SCHEMA or name != f"{s}.json" or rec.get("data_version") != self.data_version:
                    raise ValueError(f"rare_orders/{name}: wrong schema, subset name or data_version")
                if s not in self.tum_orders:
                    raise ValueError(f"rare_orders/{name}: subset {s} is not in metadata subsets")
                if sha256_json(rec["orders"]) != rec["orders_hash"]:
                    raise ValueError(f"rare_orders/{name}: orders_hash mismatch (file edited)")
                if sorted(rec["orders"]) != [str(c) for c in range(TUM)]:
                    raise ValueError(f"rare_orders/{name}: needs keys '0'..'7' (TUM uses tum_order.json)")
                orders = {}
                for c in range(TUM):
                    o = rec["orders"][str(c)]
                    if sorted(o) != sorted(self.legacy["selection"][c]):
                        raise ValueError(f"rare_orders/{name}: class {c} order is not a permutation of the delivered pool")
                    orders[c] = o
                self.rare_orders[s] = orders

    def _oid(self, split, idx):
        return original_id(self.data_version, split, idx)

    def class_order(self, subset_id, cond):
        """조건의 희소 클래스 순서. TUM·balanced는 tum_order.json, 다른 클래스는 rare_orders/<subset>.json."""
        if subset_id not in self.tum_orders:
            raise KeyError(f"unknown subset {subset_id}; have {sorted(self.tum_orders)}")
        rc = rare_class(cond)
        if rc == TUM:
            return self.tum_orders[subset_id]
        if subset_id not in self.rare_orders:
            raise KeyError(f"{cond} needs rare_orders/{subset_id}.json (have {sorted(self.rare_orders)}); "
                           "tools/build_rare_orders.py로 만든다")
        return self.rare_orders[subset_id][rc]

    def train_ids(self, subset_id, cond):
        rows = condition_members(self.legacy["rows"]["train"], self.class_order(subset_id, cond), cond)
        return [self._oid("train", r["source_index"]) for r in rows]

    def tum_parents(self, subset_id, cond):
        if rare_class(cond) != TUM:
            raise ValueError(f"{cond}: generated images (TUM parents) are defined only for TUM conditions")
        n = cond_n(cond)
        return [self._oid("train", i) for i in self.tum_orders[subset_id][:n]]

    def rare_parents(self, subset_id, cond):
        """조건의 희소 클래스 원본 id (TUM 조건이면 tum_parents와 같다)."""
        n = cond_n(cond)
        return [self._oid("train", i) for i in self.class_order(subset_id, cond)[:n]]

    def eval_ids(self, split, role=None):
        if split == "val":
            if role not in VAL_ROLES and role != "val_all":
                raise ValueError("val needs a role (val_select/val_cal/val_feedback)")
            allowed = None if role == "val_all" else set(self.val_roles[role])
            rows = [r for r in self.legacy["rows"]["val"] if allowed is None or r["source_index"] in allowed]
        elif split == "test":
            if role not in (None, "test"):
                raise ValueError("test has no roles")
            rows = self.legacy["rows"]["test"]
        else:
            raise ValueError("eval split must be val or test")
        rows = sorted(rows, key=lambda r: (r["class_id"], r["source_index"]))
        return [self._oid(split, r["source_index"]) for r in rows]

    def label(self, oid):
        return self.by_id[oid]["class_id"]

    def condition_hash(self, subset_id, cond):
        return sha256_json(self.train_ids(subset_id, cond))

    def eval_hash(self, split, role=None):
        return sha256_json(self.eval_ids(split, role))

    def class_counts_unique(self, ids):
        counts = [0] * NUM_CLASSES
        for oid in set(ids):
            counts[self.label(oid)] += 1
        return counts


# ---------------------------------------------------------------- generated manifests
GEN_COLUMNS = ["generated_id", "gen_version", "generation_config_hash", "parent_original_id", "slot_j",
               "attempt", "gen_seed", "model_name", "model_sha256", "prompt", "params_json",
               "parent_pixel_sha256", "pixel_sha256", "qc_auto", "qc_human_a", "qc_human_b",
               "qc_model_agree", "status", "replaced_from", "relative_path"]
QC_HUMAN = ("accepted", "rejected", "not_reviewed")
GEN_STATUS = ("accepted", "rejected")


def read_generated(path):
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != GEN_COLUMNS:
            raise ValueError(f"{path}: columns must be {GEN_COLUMNS}")
        return list(reader)


def validate_generated(rows, binding, allowed_parents, pool_by_id, k, fixture_mode=False):
    """C 학습 전에 생성본 manifest를 검사하고 (parent_id, slot) -> row 를 돌려준다. 하나라도 어긋나면 실패."""
    req = ["gen_version", "generation_config_hash", "subset_id", "cond", "max_attempts_per_parent_slot",
           "max_slot", "provenance"]
    miss = [x for x in req if x not in binding]
    if miss:
        raise ValueError(f"condition binding missing {miss}")
    max_att = binding["max_attempts_per_parent_slot"]
    if not isinstance(max_att, int) or isinstance(max_att, bool) or max_att < 1:
        raise ValueError("max_attempts_per_parent_slot must be a positive int fixed before generation")
    if k - 1 > int(binding["max_slot"]):
        raise ValueError(f"exposure x{k} needs slots 1..{k - 1}; binding provides up to {binding['max_slot']}")
    allowed = set(allowed_parents)
    prov = binding["provenance"]
    for key in ("generator_finetune_original_ids", "qc_selection_original_ids"):
        ids = prov.get(key)
        if ids is None:
            raise ValueError(f"provenance.{key} must be a list ('[]' if none)")
        for oid in ids:
            _, split, _ = parse_original_id(oid)
            if split != "train":
                raise ValueError(f"provenance.{key} uses {split} image {oid}: val/test are not allowed")
            row = pool_by_id.get(oid)
            if row is None:
                raise ValueError(f"provenance.{key}: {oid} not in pool")
            if row["class_id"] == TUM and oid not in allowed:
                raise ValueError(f"provenance.{key}: TUM {oid} is outside the condition's allowed parents")
    for key in ("pretrained_model_history",):
        if key not in prov:
            raise ValueError(f"provenance.{key} required ('unknown' if not verified)")
    by_id, chosen = {}, {}
    for r in rows:
        gid = r["generated_id"]
        if gid in by_id:
            if by_id[gid] != r:
                raise ValueError(f"generated_id {gid} appears with different content")
            raise ValueError(f"duplicate generated_id {gid}")
        by_id[gid] = r
        if r["gen_version"] != binding["gen_version"]:
            raise ValueError(f"{gid}: gen_version {r['gen_version']} != binding {binding['gen_version']}")
        if r["generation_config_hash"] != binding["generation_config_hash"]:
            raise ValueError(f"{gid}: generation_config_hash differs from binding")
        if r["status"] not in GEN_STATUS:
            raise ValueError(f"{gid}: status must be accepted/rejected")
        for q in ("qc_human_a", "qc_human_b"):
            if r[q] not in QC_HUMAN:
                raise ValueError(f"{gid}: {q} must be one of {QC_HUMAN} (never auto-filled)")
        if not HEX64.match(r["pixel_sha256"]) or not HEX64.match(r["parent_pixel_sha256"]):
            raise ValueError(f"{gid}: bad pixel hash")
        att = int(r["attempt"])
        if not 1 <= att <= max_att:
            raise ValueError(f"{gid}: attempt {att} exceeds max_attempts_per_parent_slot={max_att}")
        if r["status"] != "accepted":
            continue
        parent = r["parent_original_id"]
        if parent not in allowed:
            raise ValueError(f"{gid}: parent {parent} is outside the condition's allowed TUM parents")
        prow = pool_by_id[parent]
        if prow["pixel_sha256"] != r["parent_pixel_sha256"]:
            raise ValueError(f"{gid}: parent_pixel_sha256 does not match the pool")
        if r["qc_auto"] != "pass":
            raise ValueError(f"{gid}: accepted rows need qc_auto=pass")
        if r["pixel_sha256"] == prow["pixel_sha256"] and not fixture_mode:
            raise ValueError(f"{gid}: generated image is an exact copy of its parent (allowed only in fixture_mode)")
        slot = int(r["slot_j"])
        if slot < 1:
            raise ValueError(f"{gid}: slot_j must be >= 1 (slot 0 is the original)")
        key = (parent, slot)
        if key in chosen:
            raise ValueError(f"two accepted rows for parent {parent} slot {slot}")
        chosen[key] = r
    need = [(p, j) for p in allowed for j in range(1, k)]
    missing = [x for x in need if x not in chosen]
    if missing:
        raise ValueError(f"{len(missing)} accepted (parent, slot) entries missing for x{k}, e.g. {missing[:3]}")
    return {key: chosen[key] for key in need}


def generated_manifest_hash(rows):
    return sha256_json(sorted([[r[c] for c in GEN_COLUMNS] for r in rows]))


def load_binding(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
