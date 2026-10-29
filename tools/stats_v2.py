#!/usr/bin/env python3
"""비교 명세(configs/comparisons_v2.json)대로 run을 짝짓고 J1-J4 판정과 보조 분석을 만든다.

    python tools/stats_v2.py --comparisons configs/comparisons_v2.json --results results \
        --k-star-lock results/analysis/selection_lock_k_star.json --final-lock results/analysis/selection_lock_final.json \
        --out results/analysis/baseline_v2_confirmatory [--artifacts-root <비공개 artifact 위치>  (McNemar용)]

짝짓기는 seed 번호만으로 하지 않는다. 비교마다 pair_fields 중 allowed_differences 밖의 값이 모두 같아야 한다.
같은 seed에 후보가 둘 이상이거나 audit replicate가 있으면 그 비교는 pending이다.
"""
import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "code"))

from v2.ids import atomic_write_text, read_json, sha256_file, sha256_json, write_json  # noqa: E402
from v2.results import now  # noqa: E402
from v2 import stats as S  # noqa: E402


def pair_view(rec, a):
    t, d = rec["treatment"], rec["data"]
    return dict(run_uid=rec["run_uid"], run_id=rec["run_id"], experiment_key=rec["experiment_key"], seed=int(rec["seed"]),
                cond=rec["cond"], protocol_id=rec["protocol"]["protocol_id"],
                data_version=d["data_version"], pool_manifest_hash=d["pool_manifest_hash"], subset_id=d["subset_id"],
                condition_manifest_hash=d["condition_manifest_hash"], val_roles_hash=d["val_roles_hash"],
                test_eval_hash=d["eval_manifest_hashes"]["test"], plan_hash=t["plan_hash"],
                protocol_hash=rec["protocol"]["protocol_hash"], method=rec["method"],
                loss_params_hash=sha256_json(t["loss_params"]), weight_basis=t.get("weight_basis"),
                sample_source=t["sample_source"], exposure=int(t["exposure"]), mixup=sha256_json(t["mixup"]),
                mixup_enabled=bool(t["mixup"].get("enabled")), gen_version=t.get("gen_version"),
                gen_manifest_hash=t.get("gen_manifest_hash"), gen_binding_hash=t.get("gen_binding_hash"),
                checkpoint=a["checkpoint"], postprocess=a["postprocess"], sample_order_hash=a["sample_order_hash"],
                metrics=a["metrics"], private_artifact=a.get("private_artifact"), owner=rec["owner"])


def load_rows(results_root):
    rows = []
    for p in glob.glob(os.path.join(results_root, "**", "run.json"), recursive=True):
        with open(p, encoding="utf-8") as f:
            rec = json.load(f)
        if rec.get("schema") != 2 or rec.get("status") != "evaluated":
            continue
        for a in rec["assessments"]:
            if a["split"] == "test":
                rows.append(pair_view(rec, a))
    return rows


def resolve(spec, comp, k_star, final):
    if spec.get("ref") == "final":
        if final is None:
            return None
        s = final["selected"]
        spec = dict(cond=final["rule"]["cond"], method=s["method"], sample_source=s["sample_source"],
                    exposure=int(s["exposure"]), mixup=bool(s["mixup"]), weight_basis=s.get("weight_basis"))
    spec = dict(spec)
    if spec.get("exposure") == "k*":
        if k_star is None:
            return None
        spec["exposure"] = k_star
    spec.setdefault("subset", "pool1000" if spec["cond"] == "balanced_1000" else comp["subset"])
    return spec


def matches(r, spec, comp, checkpoint):
    return (r["cond"] == spec["cond"] and r["subset_id"] == spec["subset"] and r["method"] == spec["method"]
            and r["sample_source"] == spec["sample_source"] and r["exposure"] == int(spec["exposure"])
            and r["mixup_enabled"] == bool(spec["mixup"]) and r["protocol_id"] == comp["protocol_id"]
            and r["checkpoint"] == checkpoint and r["postprocess"] == comp["postprocess"]
            and (spec.get("weight_basis") is None or r["weight_basis"] == spec["weight_basis"]))


def pair_up(rows, comp, cand, ctrl, seeds, pair_fields, checkpoint):
    out, problems = [], []
    for seed in seeds:
        cs = [r for r in rows if r["seed"] == seed and matches(r, cand, comp, checkpoint)]
        ks = [r for r in rows if r["seed"] == seed and matches(r, ctrl, comp, checkpoint)]
        if len(cs) != 1 or len(ks) != 1:
            problems.append(dict(seed=seed, candidates=len(cs), controls=len(ks),
                                 reason="missing" if not cs or not ks else "ambiguous (audit replicates or duplicates)"))
            continue
        c, k = cs[0], ks[0]
        bad = [f for f in pair_fields if f not in comp["allowed_differences"] and c[f] != k[f]]
        if bad:
            problems.append(dict(seed=seed, reason=f"fields differ outside allowed_differences: {bad}"))
            continue
        out.append((seed, c, k))
    return out, problems


def analyse(comp, pairs, problems, reg, metrics=None):
    st = reg["stats"]
    metrics = metrics or comp["metrics"]
    res = dict(id=comp["id"], kind=comp["kind"], question=comp.get("question"), n_pairs=len(pairs),
               pairs=[dict(seed=s, candidate=c["run_uid"], control=k["run_uid"]) for s, c, k in pairs],
               problems=problems)
    if problems:
        res.update(status="pending", metrics={}, claim_p=None)
        return res
    ms = {}
    for i, mname in enumerate(metrics):
        d = [c["metrics"][mname] - k["metrics"][mname] for _, c, k in pairs]
        ms[mname] = S.metric_stats(d, comp["kind"], reg["margins"].get(mname, 0.0), st["bootstrap_resamples"],
                                   [st["stats_seed"], i], st["ci_level"])
    res.update(status="complete", metrics=ms, claim_p=S.claim_p(comp["kind"], ms))
    return res


def mcnemar(pairs, artifacts_root):
    import numpy as np
    out = []
    for seed, c, k in pairs:
        arrs = []
        for r in (c, k):
            pa = r["private_artifact"]
            path = os.path.join(artifacts_root, r["run_id"], pa["name"])
            if sha256_file(path) != pa["sha256"]:
                raise SystemExit(f"{path}: hash differs from run.json")
            z = np.load(path, allow_pickle=False)
            arrs.append({sid: (int(y), int(p)) for sid, y, p in
                         zip(z["sample_ids"].tolist(), z["labels"], z["postprocessed_logits"].argmax(1))})
        if set(arrs[0]) != set(arrs[1]):
            raise SystemExit("candidate/control predictions cover different sample IDs")
        ids = sorted(i for i, (y, _) in arrs[0].items() if y == 8)
        cc = [arrs[0][i][1] == 8 for i in ids]
        kc = [arrs[1][i][1] == 8 for i in ids]
        out.append(dict(seed=seed, n_tum=len(ids), **S.mcnemar_exact(cc, kc)))
    return out


def markdown(an):
    L = [f"# {an['registry_id']} 분석 ({an['created']})", "", "지표는 0~1로 저장, 아래 차이는 %p.", ""]
    L.append("| ID | 종류 | 상태 | 쌍 | 지표: 평균 Δ (95% CI) | 주장 p | Holm p | 판정 |")
    L.append("|---|---|---|---|---|---|---|---|")
    for c in an["family"]:
        cells = "; ".join(f"{k}: {s['mean'] * 100:+.2f} ({s['ci_low'] * 100:+.2f}, {s['ci_high'] * 100:+.2f})"
                          if s.get("ci_low") is not None else f"{k}: n<2" for k, s in c["metrics"].items()) or "-"
        fmt = lambda p: "-" if p is None else f"{p:.4f}"  # noqa: E731
        L.append(f"| {c['id']} | {c['kind']} | {c['status']} | {c['n_pairs']} | {cells} | {fmt(c['claim_p'])} | "
                 f"{fmt(c.get('holm_p'))} | {c['decision']} |")
    L += ["", f"가족 판정: **{an['family_status']}**. p>=0.05는 '같다'는 뜻이 아니다. "
          "부트스트랩 CI는 Holm 동시 구간이 아니다. 임상적 동등성 기준이 아니다.", ""]
    if an.get("subset_check"):
        L.append("## 부분집합 검증 (고정 subset 10시드 표와 별도, 15개를 하나로 묶지 않음)")
        L.append("| subset | 쌍 | 평균 Δ | 최소 | 최대 | 방향 | 상태 |")
        L.append("|---|---|---|---|---|---|---|")
        for s in an["subset_check"]:
            if s["status"] == "complete":
                L.append(f"| {s['subset']} | {s['n_pairs']} | {s['mean'] * 100:+.2f} | {s['min'] * 100:+.2f} | "
                         f"{s['max'] * 100:+.2f} | {s['direction']} | complete |")
            else:
                L.append(f"| {s['subset']} | {s['n_pairs']} | - | - | - | - | pending |")
    return "\n".join(L) + "\n"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--comparisons", required=True)
    p.add_argument("--results", default="results")
    p.add_argument("--k-star-lock")
    p.add_argument("--final-lock")
    p.add_argument("--artifacts-root", default=None)
    p.add_argument("--out", required=True, help="출력 접두사 (.json, .md)")
    a = p.parse_args(argv)
    reg = read_json(a.comparisons)
    k_lock = read_json(a.k_star_lock) if a.k_star_lock else None
    f_lock = read_json(a.final_lock) if a.final_lock else None
    k_star = int(k_lock["selected"]["exposure"]) if k_lock and k_lock.get("status") == "locked" else None
    final = f_lock if f_lock and f_lock.get("status") == "locked" else None
    rows = load_rows(a.results)
    seeds = reg["seeds"]["confirmatory"]
    fam, pmap = [], {}
    for comp in reg["comparisons"]:
        cand, ctrl = resolve(comp["candidate"], comp, k_star, final), resolve(comp["control"], comp, k_star, final)
        if cand is None or ctrl is None:
            res = dict(id=comp["id"], kind=comp["kind"], question=comp.get("question"), status="pending",
                       n_pairs=0, pairs=[], problems=["selection lock missing"], metrics={}, claim_p=None)
            pairs = []
        else:
            pairs, probs = pair_up(rows, comp, cand, ctrl, seeds, reg["pair_fields"], comp["checkpoint"])
            res = analyse(comp, pairs, probs, reg)
            if a.artifacts_root and pairs and not probs and "tum_recall" in comp["metrics"]:
                res["mcnemar_tum"] = mcnemar(pairs, a.artifacts_root)
        fam.append(res)
        pmap[comp["id"]] = res["claim_p"]
    family_ids = reg["stats"]["family"]
    adj = S.holm({k: pmap[k] for k in family_ids})
    for res in fam:
        res["holm_p"] = adj.get(res["id"])
        res["decision"] = S.decide(res["kind"], res["metrics"], res["holm_p"], reg["stats"]["alpha"], reg["margins"]) \
            if res["status"] == "complete" else "pending"
    family_status = "pending" if any(r["decision"] == "pending" for r in fam) else "complete"
    secondary = []
    for sec in reg.get("secondary", []):
        base = next(c for c in reg["comparisons"] if c["id"] == sec["like"])
        comp = dict(base, id=sec["id"], checkpoint=sec["checkpoint"])
        cand, ctrl = resolve(comp["candidate"], comp, k_star, final), resolve(comp["control"], comp, k_star, final)
        if cand is None:
            secondary.append(dict(id=sec["id"], status="pending"))
            continue
        pairs, probs = pair_up(rows, comp, cand, ctrl, seeds, reg["pair_fields"], comp["checkpoint"])
        secondary.append(dict(analyse(comp, pairs, probs, reg), note=sec.get("note"), in_family=False))
    subset_rows = []
    sc = reg.get("subset_check")
    if sc:
        base = next(c for c in reg["comparisons"] if c["id"] == sc["like"])
        for sub in sc["subsets"]:
            comp = dict(base, subset=sub)
            cand, ctrl = resolve(comp["candidate"], comp, k_star, final), resolve(comp["control"], comp, k_star, final)
            if cand is None:
                subset_rows.append(dict(subset=sub, status="pending", n_pairs=0))
                continue
            pairs, probs = pair_up(rows, comp, cand, ctrl, reg["seeds"][sc["seeds"]], reg["pair_fields"], comp["checkpoint"])
            m = base["metrics"][0]
            d = [c["metrics"][m] - k["metrics"][m] for _, c, k in pairs]
            if probs or not d:
                subset_rows.append(dict(subset=sub, status="pending", n_pairs=len(d), problems=probs))
            else:
                mean = sum(d) / len(d)
                subset_rows.append(dict(subset=sub, status="complete", n_pairs=len(d), metric=m, mean=mean, min=min(d),
                                        max=max(d), direction="+" if mean > 0 else "-" if mean < 0 else "0", deltas=d))
    an = dict(schema=2, record_kind="analysis", registry_id=reg["registry_id"],
              comparisons_sha256=sha256_file(a.comparisons),
              k_star_lock_sha256=sha256_file(a.k_star_lock) if a.k_star_lock else None,
              final_lock_sha256=sha256_file(a.final_lock) if a.final_lock else None, k_star=k_star,
              checkpoint_policy="primary = raw last@T; best-val reported separately", family=fam,
              family_status=family_status, secondary=secondary, subset_check=subset_rows, created=now())
    write_json(a.out + ".json", an)
    atomic_write_text(a.out + ".md", markdown(an))
    print(f"family {family_status}: " + ", ".join(f"{r['id']}={r['decision']}" for r in fam))
    return an


if __name__ == "__main__":
    main()
