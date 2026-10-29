"""검증 데이터(val_select)만으로 k*·최종 후보를 고르는 규칙. test 지표는 읽지 않는다. (표준 라이브러리만 사용)

입력은 schema 2 run 레코드에서 뽑은 '검증 요약'뿐이다 (validation_view). assessments 키는 복사하지 않는다.
규칙: 후보별 last@T(마지막 검증점) val_select TUM F1의 시드 평균 최대.
      같은 조건 A 대비 비TUM Macro-F1 평균이 max_drop(1%p) 넘게 떨어지면 제외.
      동점: exposure 작은 후보 -> loss_order. 유효 후보가 없으면 no_eligible_candidate (규칙을 완화하지 않음).
"""
from v2.ids import sha256_json

VIEW_KEYS = ("run_uid", "experiment_key", "method", "cond", "seed", "status", "protocol_id", "protocol_hash",
             "data_version", "subset_id", "sample_source", "exposure", "mixup", "weight_basis", "last_update",
             "total_updates", "val_last")


def validation_view(rec):
    """run.json -> 선택에 필요한 검증 정보만 (assessments·test 정보는 가져오지 않음)."""
    if rec.get("schema") != 2 or rec.get("record_kind") != "run":
        raise ValueError("selection reads schema 2 run records only")
    hist = rec["validation"].get("history") or []
    last = hist[-1] if hist else None
    T = rec["protocol"]["total_updates"]
    t = rec["treatment"]
    return dict(run_uid=rec["run_uid"], experiment_key=rec["experiment_key"], method=rec["method"], cond=rec["cond"],
                seed=int(rec["seed"]), status=rec["status"], protocol_id=rec["protocol"]["protocol_id"],
                protocol_hash=rec["protocol"]["protocol_hash"], data_version=rec["data"]["data_version"],
                subset_id=rec["data"]["subset_id"], sample_source=t["sample_source"], exposure=int(t["exposure"]),
                mixup=bool(t["mixup"].get("enabled")), weight_basis=t.get("weight_basis"),
                last_update=last["update"] if last else None, total_updates=T,
                val_last=dict(tum_f1=last["val_select"]["tum_f1"],
                              non_tum_macro_f1=last["val_select"]["non_tum_macro_f1"]) if last else None)


def _matches(v, spec, sel, k_star=None):
    exp = spec["exposure"]
    if exp == "k*":
        if k_star is None:
            raise ValueError("candidate uses k* but no k_star lock was given")
        exp = k_star
    return (v["method"] == spec["method"] and v["sample_source"] == spec["sample_source"] and v["exposure"] == int(exp)
            and v["mixup"] == bool(spec["mixup"]) and v["cond"] == sel["cond"] and v["subset_id"] == sel["subset"]
            and v["protocol_id"] == sel["protocol_id"]
            and (spec.get("weight_basis") is None or v["weight_basis"] == spec["weight_basis"]))


def _collect(views, spec, sel, seeds, k_star):
    rows = [v for v in views if _matches(v, spec, sel, k_star)]
    by_seed = {}
    problems = []
    for v in rows:
        if v["seed"] not in seeds:
            continue
        if v["status"] not in ("trained", "evaluated") or v["last_update"] != v["total_updates"]:
            problems.append(f"seed {v['seed']} incomplete ({v['status']})")
            continue
        if v["seed"] in by_seed and by_seed[v["seed"]]["experiment_key"] == v["experiment_key"]:
            problems.append(f"seed {v['seed']} has audit replicates; resolve before selection")
            continue
        if v["seed"] in by_seed:
            problems.append(f"seed {v['seed']} matched two different experiments")
            continue
        by_seed[v["seed"]] = v
    missing = [s for s in seeds if s not in by_seed]
    return by_seed, missing, problems


def select(views, sel, seeds, k_star=None):
    protocol_hashes = sorted({v["protocol_hash"] for v in views if v["protocol_id"] == sel["protocol_id"]})
    if len(protocol_hashes) > 1:
        raise ValueError(f"several protocol hashes for {sel['protocol_id']}: {protocol_hashes}")
    ctrl, cmiss, cprob = _collect(views, sel["guard"]["control"], sel, seeds, k_star)
    out = []
    ctrl_ok = not cmiss and not cprob
    ctrl_mean = (sum(v["val_last"]["non_tum_macro_f1"] for v in ctrl.values()) / len(ctrl)) if ctrl_ok else None
    order = sel["loss_order"]
    for spec in sel["candidates"]:
        by_seed, miss, prob = _collect(views, spec, sel, seeds, k_star)
        c = dict(spec, exposure=k_star if spec["exposure"] == "k*" else spec["exposure"])
        if miss or prob:
            c.update(eligible=False, reason="incomplete", missing_seeds=miss, problems=prob)
        elif not ctrl_ok:
            c.update(eligible=False, reason="control_incomplete")
        else:
            m = sum(v["val_last"][sel["metric"]] for v in by_seed.values()) / len(by_seed)
            g = sum(v["val_last"][sel["guard"]["metric"]] for v in by_seed.values()) / len(by_seed)
            drop = ctrl_mean - g
            c.update(mean_metric=m, mean_guard=g, guard_drop=drop, eligible=drop <= sel["guard"]["max_drop"] + 1e-12,
                     reason=None if drop <= sel["guard"]["max_drop"] + 1e-12 else "guard_violation",
                     run_uids=sorted(v["run_uid"] for v in by_seed.values()))
        out.append(c)
    elig = [c for c in out if c["eligible"]]
    chosen = None
    if elig:
        best = max(c["mean_metric"] for c in elig)
        tied = [c for c in elig if c["mean_metric"] == best]
        tied.sort(key=lambda c: (int(c["exposure"]), order.index(c["method"])))
        chosen = tied[0]
    used = [v for v in views if any(_matches(v, s, sel, k_star) for s in sel["candidates"] + [sel["guard"]["control"]])
            and v["seed"] in seeds]
    return dict(candidates=out, control=dict(missing_seeds=cmiss, problems=cprob, mean_guard=ctrl_mean),
                selected=chosen, protocol_hashes=protocol_hashes,
                inputs_hash=sha256_json(sorted(used, key=lambda v: v["run_uid"])))
