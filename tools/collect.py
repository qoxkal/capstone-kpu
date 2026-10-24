"""results/ 아래의 run.json을 모두 읽어 runs.json 하나로 합친다.
    python3 collect.py results runs.json
기존 CSV(내 train_path_v5/v6 결과)도 합칠 수 있다:
    python3 collect.py results runs.json --csv results_a.csv results_b.csv
"""
import csv, glob, json, os, re, sys

REFERENCE = dict(opt="adamw", lr=0.0003, wd=0.0001, sched="cosine_warmup", aug="flip_rot",
                 batch_size=64, ckpt_rule="best_val_macro_f1")


def method_label(loss, beta, gamma):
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


def tum_n(cond):
    m = re.search(r"tum_(\d+)", cond)
    return int(m.group(1)) if m else None


def from_csv(path):
    out = []
    for r in csv.DictReader(open(path, encoding="utf-8")):
        if "cond" not in r or tum_n(r["cond"]) is None:
            continue
        beta, gamma = float(r["beta"]), float(r["gamma"])
        cfg = dict(opt=r["opt"], lr=float(r["lr"]), wd=float(r["wd"]), sched=r["sched"], aug=r["aug"],
                   batch_size=int(r["batch_size"]), total_updates=int(r["total_updates"]),
                   ckpt_rule="best_val_macro_f1")
        out.append(dict(
            run_id=f'{r["loss"]}_{r["cond"]}_s{r["seed"]}_{os.path.basename(path)}',
            method=method_label(r["loss"], beta, gamma), loss=r["loss"],
            tum_n=tum_n(r["cond"]), seed=int(r["seed"]), config=cfg,
            metrics=dict(macro_f1=float(r["test_f1"]), acc=float(r["test_acc"]),
                         tum_recall=float(r["tum_recall"]), tum_precision=float(r["tum_precision"]),
                         tum_f1=float(r["tum_f1"])),
            last=dict(macro_f1=float(r["last_test_f1"]), tum_recall=float(r["last_tum_recall"])),
            source=os.path.basename(path)))
    return out


def from_json(path):
    r = json.load(open(path, encoding="utf-8"))
    cfg = r["config"]
    lp = cfg.get("loss_params", {})
    known = ("ce", "wce", "cb", "focal", "cbfocal")
    label = method_label(r["method"], lp.get("beta", 0.0), lp.get("gamma", 0.0)) if r["method"] in known else r["method"]
    return dict(run_id=r["run_id"], method=label,
        loss=r["method"], tum_n=tum_n(r["cond"]), seed=r["seed"], config=cfg,
        metrics={k: v for k, v in r["metrics"].items() if k != "per_class_recall"},
        source=os.path.relpath(path))


def main():
    root, out = sys.argv[1], sys.argv[2]
    csvs = sys.argv[sys.argv.index("--csv") + 1:] if "--csv" in sys.argv else []
    runs = []
    for p in glob.glob(os.path.join(root, "**", "run.json"), recursive=True):
        runs.append(from_json(p))
    for c in csvs:
        runs.extend(from_csv(c))
    json.dump(dict(reference=REFERENCE, demo=bool(csvs), runs=runs), open(out, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"{len(runs)} runs -> {out}")


if __name__ == "__main__":
    main()
