"""results/ 아래의 run.json을 모두 읽어 runs.json 하나로 합친다.
    python3 collect.py results runs.json
results/ 안의 *.runs.json(여러 run 묶음)도 같이 읽는다.
results/<작성자>/csv/ 안의 CSV(train_path_v5/v6 형식)도 자동으로 읽는다(변환 필요 없음).
같은 run_id가 여러 곳에 있으면 먼저 읽은 것 하나만 쓴다(run.json > 묶음 > CSV 순).
기존 CSV를 바로 합칠 수도 있다(내 컴퓨터 확인용, 자동 배포에는 안 들어감):
    python3 collect.py results runs.json --csv results_a.csv results_b.csv
"""
import csv, glob, json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import import_csv  # results/<작성자>/csv/*.csv 를 직접 읽을 때 같은 변환 규칙을 쓴다

REFERENCE = dict(opt="adamw", lr=0.0003, wd=0.0001, sched="cosine_warmup", aug="flip_rot",
                 batch_size=64, ckpt_rule="best_val_macro_f1")


NAMES = {"ldam_drw": "LDAM-DRW", "arce": "ARCE", "pcgrad": "PCGrad", "augment": "Augment"}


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
            source=os.path.basename(path), owner="csv"))
    return out


def from_record(r, source, owner=None):
    cfg = r["config"]
    lp = cfg.get("loss_params", {})
    label = method_label(r["method"], lp.get("beta", 0.0), lp.get("gamma", 0.0)) + exposure_suffix(cfg, tum_n(r["cond"]))
    return dict(confusion=r["metrics"].get("confusion"), run_id=r["run_id"], method=label, loss=r["method"], tum_n=tum_n(r["cond"]),
                owner=r.get("owner") or owner or "unknown", seed=r["seed"], config=cfg,
                metrics=r["metrics"], source=source)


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


def main():
    root, out = sys.argv[1], sys.argv[2]
    csvs = sys.argv[sys.argv.index("--csv") + 1:] if "--csv" in sys.argv else []
    runs = []
    for p in glob.glob(os.path.join(root, "**", "run.json"), recursive=True):
        runs.append(from_json(p, root))
    for p in glob.glob(os.path.join(root, "**", "*.runs.json"), recursive=True):
        runs.extend(from_bundle(p))
    for p in sorted(glob.glob(os.path.join(root, "*", "csv", "*.csv"))):
        runs.extend(from_owner_csv(p, root))
    seen, uniq = set(), []
    for r in runs:  # 같은 run이 여러 곳에 있으면 하나만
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
    json.dump(dict(reference=REFERENCE, demo=bool(csvs), status=status, runs=runs), open(out, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"{len(runs)} runs -> {out}")


if __name__ == "__main__":
    main()
