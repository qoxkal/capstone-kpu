"""schema 2 결과 레코드: 정체성(run_uid), 상태 전이, 원자적 저장, 검사. (표준 라이브러리만 사용)

상태: trained -> evaluated (assessment 추가)   |   invalid_amp_skip, failed (종료 상태, 비교에서 제외)
run_uid = 학습 정체성(데이터·처리·프로토콜·시드·코드 상태)의 정규 JSON SHA256. owner·시간·경로는 넣지 않는다.
experiment_key = run_uid에서 코드 상태만 뺀 것. 같은 experiment_key의 다른 run_uid는 audit replicate다.
run.json에는 서버 절대경로·계정·원시 logits/특징을 넣지 않는다 (비공개 artifact는 이름과 SHA256만).
"""
import json
import math
import os
import time

from v2.config import amp_skip_policy_caps
from v2.ids import ALL_CONDITIONS, METHODS, SAMPLE_SOURCES, check_finite_tree, read_json, sha256_json, write_json

SCHEMA = 2
STATUSES = ("trained", "evaluated", "invalid_amp_skip", "failed")
CHECKPOINTS = ("best", "last")
POSTPROCESS = ("raw", "la", "ts")
OWNERS = ("hyeona", "cheolmin", "bomin")
RUN_KEYS = ["schema", "record_kind", "status", "run_uid", "run_id", "experiment_key", "owner", "method", "cond",
            "scientific_condition", "seed", "data", "treatment", "protocol", "provenance", "validation",
            "exposure", "artifacts", "assessments", "config"]
DATA_KEYS = ["data_version", "pool_manifest_hash", "subset_id", "condition_manifest_hash", "val_roles_hash",
             "eval_manifest_hashes"]
TREAT_KEYS = ["label", "sample_source", "exposure", "plan_hash", "mixup", "gen_version", "gen_manifest_hash",
              "gen_binding_hash", "loss_params", "weight_basis"]
PROTO_KEYS = ["protocol_id", "protocol_hash", "budget_type", "total_updates", "successful_updates",
              "attempted_steps", "skipped_steps", "checkpoints", "seed_policy"]
UNIT_METRICS = ["acc", "macro_f1", "non_tum_macro_f1", "tum_recall", "tum_precision", "tum_f1", "ece15"]


def identity(rec, with_code=True):
    d, t, p = rec["data"], rec["treatment"], rec["protocol"]
    ident = dict(
        data={k: d[k] for k in DATA_KEYS},
        treatment={k: t[k] for k in TREAT_KEYS if k != "label"},
        method=rec["method"], scientific_condition=rec["scientific_condition"],
        protocol_hash=p["protocol_hash"], seed=int(rec["seed"]))
    if with_code:
        pv = rec["provenance"]
        ident["code"] = dict(revision=pv.get("code_revision"), dirty_diff_hash=pv.get("dirty_diff_hash"))
    return ident


def run_uid(rec):
    return sha256_json(identity(rec, True))


def experiment_key(rec):
    return sha256_json(identity(rec, False))


def readable_run_id(rec, uid):
    t = rec["treatment"]
    sub = rec["data"]["subset_id"]
    return f"{rec['method']}_{rec['cond']}_s{rec['seed']}_{sub}_{t['label'].replace('+', '-')}_{rec['protocol']['protocol_id']}_{uid[:10]}"


def finalize_identity(rec):
    uid = run_uid(rec)
    rec["run_uid"] = uid
    rec["experiment_key"] = experiment_key(rec)
    rec["run_id"] = readable_run_id(rec, uid)
    return rec


def run_dir(root, rec):
    return os.path.join(root, rec["owner"], rec["method"], rec["run_id"])


def validate_run(rec):
    """schema 2 run 레코드 검사. 오류 문자열 목록을 돌려준다 (빈 목록 = 통과)."""
    e = []
    for k in RUN_KEYS:
        if k not in rec:
            e.append(f"missing '{k}'")
    if e:
        return e
    if rec["schema"] != SCHEMA or rec["record_kind"] != "run":
        e.append("schema must be 2 and record_kind 'run'")
    if rec["status"] not in STATUSES:
        e.append(f"status must be one of {STATUSES}")
    if rec["owner"] not in OWNERS:
        e.append(f"owner must be one of {OWNERS}")
    if rec["method"] not in METHODS:
        e.append(f"method must be one of {METHODS}")
    if rec["cond"] not in ALL_CONDITIONS:
        e.append(f"cond must be one of {ALL_CONDITIONS}")
    for k in DATA_KEYS:
        if k not in rec["data"]:
            e.append(f"data.{k} missing")
    for k in TREAT_KEYS:
        if k not in rec["treatment"]:
            e.append(f"treatment.{k} missing")
    for k in PROTO_KEYS:
        if k not in rec["protocol"]:
            e.append(f"protocol.{k} missing")
    if e:
        return e
    if rec["treatment"]["sample_source"] not in SAMPLE_SOURCES:
        e.append("treatment.sample_source must be orig or gen")
    if rec["protocol"]["budget_type"] != "updates":
        e.append("protocol.budget_type must be 'updates'")
    if "epochs" in rec["config"]:
        e.append("schema 2 must not carry config.epochs (budget is in updates)")
    try:
        check_finite_tree(rec)
    except ValueError as x:
        e.append(str(x))
    if rec["status"] in ("trained", "evaluated"):
        p = rec["protocol"]
        if p["attempted_steps"] != p["successful_updates"] + p["skipped_steps"]:
            e.append("protocol.attempted_steps must equal successful_updates + skipped_steps")
        s = rec["provenance"].get("amp_skips")
        if isinstance(s, dict) and s.get("max_skips") not in amp_skip_policy_caps():
            # 해시 밖 값이라, 실측용 상한(--max-amp-skips)으로 돌린 run이 본 결과에 섞이는 것을 여기서 막는다
            e.append("provenance.amp_skips.max_skips is not a value in configs/amp_skip_policy.json (measurement run?)")
        if p["skipped_steps"]:  # AMP skip을 허용한 run은 어느 update에서 몇 번 건너뛰었는지 남아 있어야 한다
            s = rec["provenance"].get("amp_skips")
            if not isinstance(s, dict) or not isinstance(s.get("updates"), list) or len(s["updates"]) != p["skipped_steps"]:
                e.append("skipped_steps > 0 needs provenance.amp_skips.updates with one entry per skip")
            elif p["skipped_steps"] > s.get("max_skips", -1):
                e.append("skipped_steps exceeds provenance.amp_skips.max_skips")
    if run_uid(rec) != rec["run_uid"]:
        e.append("run_uid does not match the record's identity fields")
    if experiment_key(rec) != rec["experiment_key"]:
        e.append("experiment_key does not match")
    if rec["status"] == "trained" and rec["assessments"]:
        e.append("status 'trained' must not have assessments")
    if rec["status"] == "evaluated" and not rec["assessments"]:
        e.append("status 'evaluated' needs at least one assessment")
    seen = set()
    for a in rec["assessments"]:
        key = (a.get("checkpoint"), a.get("postprocess"), a.get("split"))
        if key in seen:
            e.append(f"duplicate assessment {key}")
        seen.add(key)
        if a.get("checkpoint") not in CHECKPOINTS or a.get("postprocess") not in POSTPROCESS:
            e.append(f"assessment checkpoint/postprocess invalid: {key}")
        if a.get("parent_run_uid") != rec["run_uid"]:
            e.append("assessment.parent_run_uid mismatch")
        e += [f"assessment {key}: {x}" for x in metric_errors(a.get("metrics", {}))]
    for v in rec["validation"].get("history", []):
        e += [f"validation@{v.get('update')}: {x}" for x in metric_errors(v.get("val_select", {}), partial=True)]
    if _has_abs_path(rec):
        e.append("absolute paths must not appear in public records")
    return e


def metric_errors(m, partial=False):
    e = []
    for k in UNIT_METRICS:
        if k not in m:
            if not partial:
                e.append(f"metrics.{k} missing")
            continue
        v = m[k]
        if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) or not 0 <= v <= 1:
            e.append(f"metrics.{k} must be a finite number in [0,1]: {v!r}")
    for k, hi in (("nll", None), ("brier", 2.0)):
        if k in m:
            v = m[k]
            if not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 or (hi is not None and v > hi + 1e-9):
                e.append(f"metrics.{k} out of range: {v!r}")
    for k in ("balanced_acc", "tum_ap"):
        if k in m and m[k] is not None and not (isinstance(m[k], (int, float)) and 0 <= m[k] <= 1):
            e.append(f"metrics.{k} must be null or in [0,1]")
        if k in m and m[k] is None and k not in m.get("undefined", {}):
            e.append(f"metrics.{k} is null without an 'undefined' reason")
    return e


def _has_abs_path(obj):
    if isinstance(obj, str):
        return (len(obj) > 2 and obj[1:3] in (":\\", ":/")) or obj.startswith(("/data/", "/local_datasets/", "/home/"))
    if isinstance(obj, dict):
        return any(_has_abs_path(v) for v in obj.values())
    if isinstance(obj, list):
        return any(_has_abs_path(v) for v in obj)
    return False


def write_run(root, rec, resume=False):
    """trained/invalid 레코드를 쓴다. 같은 run_uid가 이미 있으면 resume일 때만 같은 상태로 덮어쓴다."""
    rec = finalize_identity(rec)
    errs = validate_run(rec)
    if errs:
        raise ValueError("invalid schema 2 record: " + "; ".join(errs[:5]))
    d = run_dir(root, rec)
    path = os.path.join(d, "run.json")
    parent = os.path.dirname(d)
    if os.path.isdir(parent):
        for name in os.listdir(parent):
            if name != rec["run_id"] and name.endswith(rec["run_uid"][:10]):
                raise ValueError(f"run_uid prefix collision with {name}")
    if os.path.exists(path):
        old = read_json(path)
        if old.get("run_uid") != rec["run_uid"]:
            raise ValueError(f"{path} exists with a different run_uid (same name, different settings)")
        if old.get("status") == "evaluated":
            raise ValueError(f"{path} is already evaluated; refusing to overwrite")
        if not resume and old != rec:
            raise ValueError(f"{path} exists; pass --resume to continue the same run")
    write_json(path, rec)
    return path


def add_assessment(run_path, assessment):
    """trained/evaluated run에 test assessment 하나를 추가한다 (같은 checkpoint·postprocess가 있으면 실패)."""
    rec = read_json(run_path)
    if rec.get("schema") != SCHEMA:
        raise ValueError("not a schema 2 run")
    if rec["status"] not in ("trained", "evaluated"):
        raise ValueError(f"cannot evaluate a run with status {rec['status']}")
    assessment = dict(assessment, parent_run_uid=rec["run_uid"])
    key = (assessment["checkpoint"], assessment["postprocess"], assessment["split"])
    for a in rec["assessments"]:
        if (a["checkpoint"], a["postprocess"], a["split"]) == key:
            raise ValueError(f"assessment {key} already exists for {rec['run_id']}")
    assessment["assessment_id"] = sha256_json({k: v for k, v in assessment.items() if k not in ("created",)})
    rec["assessments"].append(assessment)
    rec["status"] = "evaluated"
    errs = validate_run(rec)
    if errs:
        raise ValueError("assessment makes the record invalid: " + "; ".join(errs[:5]))
    write_json(run_path, rec)
    return rec


def write_viz(run_path, rec, assessment):
    """대시보드 혼동행렬 파일. checkpoint·postprocess마다 따로 (legacy viz와 같은 필수 키 포함)."""
    v = dict(schema=2, owner=rec["owner"], run_id=rec["run_id"], run_uid=rec["run_uid"], method=rec["method"],
             cond=rec["cond"], checkpoint=assessment["checkpoint"], postprocess=assessment["postprocess"],
             confusion=assessment["metrics"]["confusion"])
    p = os.path.join(os.path.dirname(run_path), f"{assessment['checkpoint']}_{assessment['postprocess']}.viz.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(v, f, separators=(",", ":"))
    return p


def now():
    return time.strftime("%Y-%m-%d %H:%M:%S")
