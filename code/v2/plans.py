"""노출 계획(plan): 조건의 원본마다 slot 0..k-1 행을 만든다. A/B/C/D가 같은 plan을 공유한다.

행 = (item_id, class_id, original_id, slot_j). 비TUM은 slot 0 하나, TUM은 slot 0..k-1. 길이 = 8000 + k*n.
희소 클래스 돌리기 조건(str_0050 등)은 그 클래스가 희소 클래스이고 exposure 1만 쓴다.
slot을 무엇으로 채울지(원본/생성본)는 plan이 아니라 학습 시 sample_source가 정한다.
"""
import csv
import io

from v2.ids import (CLASS_NAMES, NUM_CLASSES, TUM, canonical_json, cond_n, exposure_label, rare_class,
                    scientific_condition, sha256_bytes)

PLAN_COLUMNS = ["item_id", "class_id", "original_id", "slot_j"]


def build_plan(manifests, subset_id, cond, k):
    exposure_label(k)
    if cond == "balanced_1000" and k != 1:
        raise ValueError("balanced_1000 reference uses k=1 only")
    rc = rare_class(cond)
    if rc != TUM and k != 1:
        raise ValueError(f"{cond}: rare-class rotation conditions use exposure 1 only")
    ids = manifests.train_ids(subset_id, cond)
    rows = []
    for oid in ids:
        c = manifests.label(oid)
        for j in range(k if c == rc else 1):
            rows.append(dict(item_id=len(rows), class_id=c, original_id=oid, slot_j=j))
    n = cond_n(cond)
    n_non = sum(1 for oid in ids if manifests.label(oid) != rc)
    if len(rows) != n_non + k * n:
        raise AssertionError("plan length mismatch")
    n_tum = n if rc == TUM else sum(1 for oid in ids if manifests.label(oid) == TUM)
    meta = dict(schema="pm224_v2_plan", data_version=manifests.data_version,
                subset_id="pool1000" if cond == "balanced_1000" else subset_id,
                cond=cond, scientific_condition=scientific_condition(cond), exposure=k,
                n_items=len(rows), n_originals=len(ids), n_tum_originals=n_tum,
                condition_manifest_hash=manifests.condition_hash(subset_id, cond))
    if rc != TUM:  # TUM 조건의 meta(= plan_hash)는 기존과 똑같이 둔다
        meta.update(rare_class=CLASS_NAMES[rc], n_rare_originals=n)
    meta["plan_hash"] = plan_hash(meta, rows)
    return meta, rows


def plan_hash(meta, rows):
    core = {k: v for k, v in meta.items() if k != "plan_hash"}
    body = canonical_json(core) + "\n" + "\n".join(f"{r['item_id']},{r['class_id']},{r['original_id']},{r['slot_j']}" for r in rows)
    return sha256_bytes(body.encode("utf-8"))


def plan_csv_text(rows):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=PLAN_COLUMNS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue()


def read_plan_csv(path, meta):
    with open(path, encoding="utf-8", newline="") as f:
        r = csv.DictReader(f)
        if r.fieldnames != PLAN_COLUMNS:
            raise ValueError(f"{path}: plan columns must be {PLAN_COLUMNS}")
        rows = [dict(item_id=int(x["item_id"]), class_id=int(x["class_id"]), original_id=x["original_id"],
                     slot_j=int(x["slot_j"])) for x in r]
    if plan_hash(meta, rows) != meta["plan_hash"]:
        raise ValueError(f"{path}: plan hash mismatch (file edited or wrong metadata)")
    return rows


def class_counts(rows, basis):
    """weight basis: unique = 고유 원본 수, items = plan 항목 수."""
    counts = [0] * NUM_CLASSES
    if basis == "unique":
        seen = set()
        for r in rows:
            if r["original_id"] not in seen:
                seen.add(r["original_id"])
                counts[r["class_id"]] += 1
    elif basis == "items":
        for r in rows:
            counts[r["class_id"]] += 1
    else:
        raise ValueError("weight basis must be unique or items")
    return counts
