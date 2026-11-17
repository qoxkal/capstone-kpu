"""results/ 아래의 run.json을 모두 읽어 runs.json 하나로 합친다.
    python3 collect.py results runs.json
results/ 안의 *.runs.json(여러 run 묶음)도 같이 읽는다.
results/<작성자>/csv/ 안의 CSV(train_path_v5/v6 형식)도 자동으로 읽는다(변환 필요 없음).
같은 run_id가 여러 곳에 있으면 먼저 읽은 것 하나만 쓴다(run.json > 묶음 > CSV 순).
기존 CSV를 바로 합칠 수도 있다(내 컴퓨터 확인용, 자동 배포에는 안 들어감):
    python3 collect.py results runs.json --csv results_a.csv results_b.csv

baseline v2(schema 2) run.json은 legacy 표에 섞지 않고 출력의 "v2" 묶음에 따로 담는다(run_uid 기준).
같은 run_uid의 같은 내용은 하나로 합치고, 내용이 다르면 두 경로를 알려 주고 실패한다.
results/analysis/*.json(통계 분석·선택 잠금)도 v2 묶음에 담는다. 파일 출처 필드는 result_source다.
reports/*/stain_jitter_*/analysis/{per_run_sigma,ensemble}.csv는 "stain"에, reports/<작성자>/loss_metrics.csv의 val 행만 "loss"에 담는다.
results와 같은 위치의 reports/*/rare_rotation/*/*.json(희소 클래스 돌리기 평가)은 출력의 "rotation"에 담는다.
"""
import csv, glob, json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import import_csv  # results/<작성자>/csv/*.csv 를 직접 읽을 때 같은 변환 규칙을 쓴다

REFERENCE = dict(opt="adamw", lr=0.0003, wd=0.0001, sched="cosine_warmup", aug="flip_rot",
                 batch_size=64, ckpt_rule="best_val_macro_f1")


NAMES = {"ldam_drw": "LDAM-DRW", "arce": "ARCE", "pcgrad": "PCGrad", "augment": "Augment", "ce_drw": "CE+DRW", "balanced_softmax": "Balanced Softmax"}


def method_label(loss, beta, gamma):
    if loss in NAMES:
        return NAMES[loss]
    if loss == "ce":
        return "CE"
    if loss == "wce":
        return f"Weighted CE (p={beta:g})"
    if loss == "cb":
        return f"CB (β={beta:g})"
    if loss == "focal":
        return f"Focal (γ={gamma:g})"
    if loss == "cbfocal":
        return f"CB×Focal (β={beta:g}, γ={gamma:g})"
    return loss


def exposure_suffix(cfg, tum_count):
    """학습 자료 조건(A 기본 / B 원본 반복 / C 생성본 추가)을 이름 뒤에 붙인다. 기본(A)이면 빈 문자열.
    cfg 에 repeat_tum(원본 TUM 반복 횟수), extra_n(추가한 생성본 장수), count_mode 가 있을 때만 쓴다."""
    parts = []
    rep = int(cfg.get("repeat_tum", 1) or 1)
    if rep > 1:
        parts.append(f"반복 m={rep - 1}")
    extra = int(cfg.get("extra_n", 0) or 0)
    if extra > 0 and tum_count:
        parts.append(f"DiffuseMix m={round(extra / tum_count)}")
    if cfg.get("mixup_m"):  # 철민 실험2의 C 조건(Mixup)
        parts.append(f"Mixup m={int(cfg['mixup_m'])}, ×{int(cfg.get('mixup_x', 1))}")
    if cfg.get("color_aug"):  # 철민 실험3의 색 증강 조건
        parts.append(f"색 증강 {cfg['color_aug']}")
    if cfg.get("count_mode") == "pool":
        parts.append("n_c=pool")
    return (" + " + ", ".join(parts)) if parts else ""


def tum_n(cond):
    m = re.search(r"tum_(\d+)", cond)
    if m:
        return int(m.group(1))
    if cond == "balanced_1000":  # TUM도 1,000장인 기준선 조건
        return 1000
    return None


def from_csv(path):
    out = []
    for r in csv.DictReader(open(path, encoding="utf-8")):
        if "cond" not in r or tum_n(r["cond"]) is None:
            continue
        beta, gamma = float(r["beta"]), float(r["gamma"])
        cfg = dict(opt=r["opt"], lr=float(r["lr"]), wd=float(r["wd"]), sched=r["sched"], aug=r["aug"],
                   batch_size=int(r["batch_size"]), total_updates=int(r["total_updates"]),
                   ckpt_rule="best_val_macro_f1")
        for k in ("repeat_tum", "extra_n"):  # v7 이후 CSV 에만 있는 열
            if r.get(k):
                cfg[k] = int(r[k])
        if r.get("count_mode"):
            cfg["count_mode"] = r["count_mode"]
        out.append(dict(
            run_id=f'{r["loss"]}_{r["cond"]}_s{r["seed"]}_{os.path.basename(path)}',
            method=method_label(r["loss"], beta, gamma) + exposure_suffix(cfg, tum_n(r["cond"])), loss=r["loss"],
            tum_n=tum_n(r["cond"]), seed=int(r["seed"]), config=cfg,
            metrics=dict(macro_f1=float(r["test_f1"]), acc=float(r["test_acc"]),
                         tum_recall=float(r["tum_recall"]), tum_precision=float(r["tum_precision"]),
                         tum_f1=float(r["tum_f1"])),
            last=dict(macro_f1=float(r["last_test_f1"]), tum_recall=float(r["last_tum_recall"])),
            result_source=os.path.basename(path), owner="csv", era="legacy"))
    return out


def from_record(r, source, owner=None):
    cfg = r["config"]
    lp = cfg.get("loss_params", {})
    label = method_label(r["method"], lp.get("beta", 0.0), lp.get("gamma", 0.0)) + exposure_suffix(cfg, tum_n(r["cond"]))
    return dict(confusion=r["metrics"].get("confusion"), run_id=r["run_id"], method=label, loss=r["method"], tum_n=tum_n(r["cond"]),
                owner=r.get("owner") or owner or "unknown", seed=r["seed"], config=cfg,
                metrics=r["metrics"], result_source=source, era="legacy")


def from_json(path, root):
    rel = os.path.relpath(path, root).split(os.sep)
    owner = rel[0] if len(rel) > 2 else None  # results/<작성자>/<방법>/<run_id>/run.json
    return from_record(json.load(open(path, encoding="utf-8")), os.path.relpath(path), owner)


def from_bundle(path):
    """여러 run을 한 파일에 담은 묶음(*.runs.json). tools/import_csv.py가 만든다."""
    recs = json.load(open(path, encoding="utf-8"))
    return [from_record(r, os.path.basename(path)) for r in recs]


def from_owner_csv(path, root):
    """results/<작성자>/csv/*.csv. 열이 맞지 않으면 건너뛰고 이유를 출력한다(tools/validate.py가 실패로 알려 줌)."""
    rel = os.path.relpath(path, root).split(os.sep)
    owner = rel[0]
    try:
        recs = list(import_csv.rows(path, owner))
    except (KeyError, ValueError) as e:
        print(f"건너뜀: {path} ({type(e).__name__}: {e})")
        return []
    return [from_record(r, os.path.relpath(path)) for r in recs]


V2_PUBLIC_METRICS = ("acc", "macro_f1", "non_tum_macro_f1", "balanced_acc", "tum_recall", "tum_precision", "tum_f1",
                     "tum_ap", "nll", "brier", "ece15", "per_class_recall", "per_class_f1", "errors", "undefined")


def from_v2(rec, path):
    """schema 2 run -> 대시보드용 공개 행. 서버 경로·비공개 artifact·provenance 상세는 넣지 않는다."""
    t, d, p = rec["treatment"], rec["data"], rec["protocol"]
    hist = rec["validation"].get("history") or []
    best_u = rec["validation"].get("best_update")
    val = dict(last=hist[-1]["val_select"] if hist else None,
               best=next((h["val_select"] for h in hist if h["update"] == best_u), None))
    for k in ("last", "best"):
        if val[k]:
            val[k] = {m: val[k][m] for m in V2_PUBLIC_METRICS if m in val[k]}
    assessments = [dict(checkpoint=a["checkpoint"], postprocess=a["postprocess"], split=a["split"],
                        checkpoint_update=a.get("checkpoint_update"),
                        metrics={m: a["metrics"][m] for m in V2_PUBLIC_METRICS if m in a["metrics"]},
                        confusion=a["metrics"].get("confusion"), sample_order_hash=a["sample_order_hash"],
                        calibration={k: v for k, v in (a.get("calibration") or {}).items() if k != "grid"} or None,
                        lock_scope=(a.get("lock") or {}).get("scope"))
                   for a in rec["assessments"]]
    return dict(era="v2", run_uid=rec["run_uid"], run_id=rec["run_id"], experiment_key=rec["experiment_key"],
                owner=rec["owner"], method=rec["method"], method_label=NAMES.get(rec["method"], rec["method"].upper()),
                cond=rec["cond"], scientific_condition=rec["scientific_condition"], tum_n=tum_n(rec["cond"]),
                seed=rec["seed"], status=rec["status"], data_version=d["data_version"], subset_id=d["subset_id"],
                protocol_id=p["protocol_id"], protocol_hash=p["protocol_hash"], treatment=t["label"],
                sample_source=t["sample_source"], exposure=t["exposure"], mixup=bool(t["mixup"].get("enabled")),
                weight_basis=t.get("weight_basis"), gen_version=t.get("gen_version"),
                successful_updates=p["successful_updates"], best_update=best_u, val=val,
                assessments=assessments, failure=rec.get("failure"), result_source=os.path.relpath(path))


def collect_v2(root):
    """schema 2 run과 분석 레코드. 같은 run_uid: 내용이 같으면 하나만, 다르면 문제로 보고(호출자가 실패 처리)."""
    runs, by_uid, problems = [], {}, []
    for p in sorted(glob.glob(os.path.join(root, "**", "run.json"), recursive=True)):
        rec = json.load(open(p, encoding="utf-8"))
        if rec.get("schema") != 2:
            continue
        key = json.dumps(rec, sort_keys=True)
        if rec["run_uid"] in by_uid:
            prev_path, prev_key = by_uid[rec["run_uid"]]
            if prev_key != key:
                problems.append(f"같은 run_uid {rec['run_uid'][:12]}가 다른 내용으로 두 곳에 있음: {prev_path} / {p}")
            continue
        by_uid[rec["run_uid"]] = (p, key)
        runs.append(from_v2(rec, p))
    groups = {}
    for r in runs:
        groups.setdefault(r["experiment_key"], []).append(r)
    for g in groups.values():  # 코드 상태만 다른 재실행은 독립 반복이 아니라 audit replicate
        g.sort(key=lambda r: r["run_id"])
        for i, r in enumerate(g):
            r["audit_replicate"] = len(g) > 1
            r["counted"] = len(g) == 1 and r["status"] == "evaluated"
    analyses, locks = [], []
    for p in sorted(glob.glob(os.path.join(root, "analysis", "*.json"))):
        a = json.load(open(p, encoding="utf-8"))
        if a.get("record_kind") == "analysis":
            analyses.append(dict(a, result_source=os.path.relpath(p)))
        elif a.get("record_kind") == "selection_lock":
            locks.append(dict(selection_id=a["selection_id"], status=a["status"], selected=a["selected"],
                              k_star=a.get("k_star"), created=a.get("created"), result_source=os.path.relpath(p)))
    return dict(runs=runs, analyses=analyses, locks=locks), problems


ROT_SPLITS = ("val_select", "val_select_cs", "ext_val")
ROT_KEYS = ("rare_recall", "rare_f1", "rare_precision", "non_rare_macro_f1", "macro_f1")


def collect_rotation(reports):
    """reports/<작성자>/rare_rotation/<방법>_<프로토콜>/*.json (희소 클래스 돌리기 평가 결과)을 읽는다.
    run 하나 = 희소 클래스 하나 x 시드 하나. 공개 payload라 해시·경로는 넣지 않고 지표 숫자만 담는다."""
    out = []
    for p in sorted(glob.glob(os.path.join(reports, "*", "rare_rotation", "*", "*.json"))):
        d = json.load(open(p, encoding="utf-8"))
        if "rare_class" not in d or "method" not in d:
            continue
        out.append(dict(run_id=d["run_id"], owner=os.path.relpath(p, reports).split(os.sep)[0],
                        method=d["method"], protocol=d["protocol_id"], seed=d["seed"], cls=d["rare_class"],
                        ckpt=d.get("checkpoint"), update=d.get("checkpoint_update"),
                        **{sp: {k: d[sp][k] for k in ROT_KEYS if k in d.get(sp, {})} for sp in ROT_SPLITS if sp in d}))
    return out


CONF_CLS = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]


def collect_confusion(reports):
    """reports/<작성자>/confusion/confusion_ext_val.csv (희소 클래스 돌리기의 혼동행렬, ext_val 시드 평균)을 읽는다.
    행 = 진짜 클래스, 값 = 그 클래스 사진이 각 클래스로 예측된 비율(%). 장수(n_true)와 숫자만 담는다.
    같은 (방법, 프로토콜, 조건, 클래스)가 여러 작성자에 있으면 현아 것을 쓴다(CE 기준 묶음 규칙)."""
    out, seen = [], set()
    paths = sorted(glob.glob(os.path.join(reports, "*", "confusion", "confusion_ext_val.csv")),
                   key=lambda p: (os.path.relpath(p, reports).split(os.sep)[0] != "hyeona", p))
    for p in paths:
        for r in csv.DictReader(open(p, encoding="utf-8")):
            key = (r["method"], r["protocol"], r["cond"], r["true"])
            if key in seen:
                continue
            seen.add(key)
            out.append(dict(method=r["method"], protocol=r["protocol"], cond=r["cond"], true=r["true"], n=int(r["n_true"]),
                            v=[float(r["pred_" + c]) if r.get("pred_" + c, "") != "" else 0.0 for c in CONF_CLS]))
    return out


def collect_examples(reports):
    """reports/<작성자>/confusion/examples/examples.csv 와 같은 폴더의 썸네일(jpg)을 읽는다 (헷갈린 사진 미리보기).
    ext_val 사진만 있다. 썸네일은 data URI로 payload에 넣고, 원본 이미지 번호(source_index)와 숫자만 담는다."""
    import base64
    out = []
    for p in sorted(glob.glob(os.path.join(reports, "*", "confusion", "examples", "examples.csv"))):
        base = os.path.dirname(p)
        for r in csv.DictReader(open(p, encoding="utf-8")):
            f = os.path.join(base, f"{r['method']}_{r['protocol']}", f"{r['true']}_as_{r['pred']}_{r['k']}.jpg")
            if not os.path.exists(f):
                continue
            out.append(dict(method=r["method"], protocol=r["protocol"], true=r["true"], pred=r["pred"], k=int(r["k"]),
                            si=int(r["source_index"]), sw=int(r["seeds_wrong"]), ns=int(r["n_seeds"]), nc=int(r["n_candidates"]),
                            img="data:image/jpeg;base64," + base64.b64encode(open(f, "rb").read()).decode()))
    return out


def collect_refs(reports):
    """reports/<작성자>/confusion/examples/refs.csv 와 refs/<클래스>_<k>.jpg (클래스별 기준 사진, ext_val). 번호와 썸네일만 담는다."""
    import base64
    out = []
    for p in sorted(glob.glob(os.path.join(reports, "*", "confusion", "examples", "refs.csv"))):
        base = os.path.dirname(p)
        for r in csv.DictReader(open(p, encoding="utf-8")):
            f = os.path.join(base, "refs", f"{r['cls']}_{r['k']}.jpg")
            if os.path.exists(f):
                out.append(dict(cls=r["cls"], k=int(r["k"]), si=int(r["source_index"]),
                                img="data:image/jpeg;base64," + base64.b64encode(open(f, "rb").read()).decode()))
    return out


def collect_stain(reports):
    """reports/*/stain_jitter_*/analysis/{per_run_sigma,ensemble}.csv (스키마 밖 분석표)를 읽는다. 숫자 열만 담는다."""
    sig, ens = [], []
    for d in sorted(glob.glob(os.path.join(reports, "*", "stain_jitter_*", "analysis"))):
        owner = os.path.relpath(d, reports).split(os.sep)[0]
        p = os.path.join(d, "per_run_sigma.csv")
        if os.path.exists(p):
            for r in csv.DictReader(open(p, encoding="utf-8")):
                sig.append(dict(owner=owner, method=r["method"], protocol=r["protocol"], seed=int(r["seed"]), sigma=float(r["sigma"]),
                                tum_recall=float(r["tum_recall"]), tum_precision=float(r["tum_precision"]), macro_f1=float(r["macro_f1"])))
        p = os.path.join(d, "ensemble.csv")
        if os.path.exists(p):
            for r in csv.DictReader(open(p, encoding="utf-8")):
                ens.append(dict(owner=owner, group=r["group"], n_runs=int(r["n_runs"]), split=r["split"],
                                **{k: float(r[k]) for k in ("ens_tum_recall", "single_mean_tum_recall", "ens_macro_f1", "single_mean_macro_f1")}))
    return dict(sigma=sig, ensemble=ens)


def collect_loss(reports):
    """reports/<작성자>/loss_metrics.csv (손실 비교 분석표)에서 split=val 행만 담는다.
    test 행·해시·signature는 공개 payload에 넣지 않는다(공식 test를 읽은 과거 분석이라 화면에서 쓰지 않음)."""
    out = []
    for p in sorted(glob.glob(os.path.join(reports, "*", "loss_metrics.csv"))):
        owner = os.path.relpath(p, reports).split(os.sep)[0]
        for r in csv.DictReader(open(p, encoding="utf-8")):
            if r.get("split") != "val":
                continue
            out.append(dict(owner=owner, source=r["source"], arm=r["arm"], seed=int(r["seed"]),
                            **{k: float(r[k]) for k in ("tum_recall", "tum_precision", "tum_f1", "non_tum_macro_f1", "macro_f1")}))
    return out


def main():
    root, out = sys.argv[1], sys.argv[2]
    csvs = sys.argv[sys.argv.index("--csv") + 1:] if "--csv" in sys.argv else []
    runs = []
    for p in glob.glob(os.path.join(root, "**", "run.json"), recursive=True):
        if json.load(open(p, encoding="utf-8")).get("schema") == 2:
            continue  # v2는 collect_v2가 따로 읽는다
        runs.append(from_json(p, root))
    for p in glob.glob(os.path.join(root, "**", "*.runs.json"), recursive=True):
        runs.extend(from_bundle(p))
    for p in sorted(glob.glob(os.path.join(root, "*", "csv", "*.csv"))):
        runs.extend(from_owner_csv(p, root))
    seen, uniq = set(), []
    for r in runs:  # legacy: 같은 run이 여러 곳에 있으면 하나만 (run.json > 묶음 > CSV, 기존 규칙 유지)
        key = (r["owner"], r["run_id"])
        if key in seen:
            continue
        seen.add(key)
        uniq.append(r)
    runs = uniq
    for c in csvs:
        runs.extend(from_csv(c))
    viz = {}
    for p in glob.glob(os.path.join(root, "**", "*viz.json"), recursive=True):  # 혼동행렬·t-SNE 파일
        v = json.load(open(p, encoding="utf-8"))
        if v.get("schema") == 2:
            continue  # v2 혼동행렬은 assessment에 들어 있다
        viz[(v["owner"], v["run_id"])] = v
    for r in runs:
        v = viz.get((r["owner"], r["run_id"]))
        if v:
            r["confusion"] = r.get("confusion") or v.get("confusion")
            r["tsne"] = "xy" in v
        r["metrics"] = {k: x for k, x in r["metrics"].items() if k != "confusion"}
    status_path = os.path.join(root, "status.json")
    status = json.load(open(status_path, encoding="utf-8")) if os.path.exists(status_path) else {}
    runs = [r for r in runs if r["tum_n"] is not None]
    v2, problems = collect_v2(root)
    if problems:
        for x in problems:
            print("충돌:", x)
        sys.exit(1)
    rotation = collect_rotation(os.path.join(os.path.dirname(os.path.abspath(root)), "reports"))
    loss = collect_loss(os.path.join(os.path.dirname(os.path.abspath(root)), "reports"))
    stain = collect_stain(os.path.join(os.path.dirname(os.path.abspath(root)), "reports"))
    rconf = collect_confusion(os.path.join(os.path.dirname(os.path.abspath(root)), "reports"))
    rex = collect_examples(os.path.join(os.path.dirname(os.path.abspath(root)), "reports"))
    rref = collect_refs(os.path.join(os.path.dirname(os.path.abspath(root)), "reports"))
    json.dump(dict(reference=REFERENCE, demo=bool(csvs), status=status, runs=runs, v2=v2, rotation=rotation, stain=stain, loss=loss, rconf=rconf, rex=rex, rref=rref),
              open(out, "w", encoding="utf-8"), ensure_ascii=False, allow_nan=False)
    print(f"{len(runs)} legacy runs + {len(v2['runs'])} v2 runs + {len(rotation)} rotation evals + {len(loss)} loss(val) rows -> {out}")


if __name__ == "__main__":
    main()
