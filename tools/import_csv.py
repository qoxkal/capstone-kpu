"""train_path_v5/v6가 만든 결과 CSV를 results/ 에 넣을 수 있는 묶음 파일(*.runs.json)로 바꾼다.
    python3 tools/import_csv.py results/imported/hyeona_loss.runs.json --owner hyeona 파일1.csv 파일2.csv ...
작성자(owner): hyeona, cheolmin, bomin 중 하나(대시보드의 사람별 탭).
같은 설정의 run이 여러 CSV에 중복되면 하나만 남긴다 (값이 다르면 경고를 출력).
schema 1(legacy) 전용이다. CSV에 없는 설정은 추정해서 채우지 않으며, v2 레코드로 승격하지 않는다.
"""
import csv, json, os, re, sys


def variant(loss, beta, gamma, cfg, tum_count=None):
    parts = []
    rep = cfg.get("repeat_tum", 1)  # v7 이후 CSV: 원본 TUM 반복(B), 생성본 추가(C)
    if rep > 1:
        parts.append(f"repeat_m{rep - 1}")
    if cfg.get("extra_n", 0) > 0 and tum_count:
        parts.append(f"diffusemix_m{round(cfg['extra_n'] / tum_count)}")
    if cfg.get("count_mode") == "pool":
        parts.append("cnt-pool")
    if loss in ("cb", "cbfocal", "wce"):
        parts.append(f"b{beta:g}")
    if loss in ("focal", "cbfocal"):
        parts.append(f"g{gamma:g}")
    if cfg["aug"] != "flip_rot":
        parts.append("aug-" + cfg["aug"])
    if cfg["sched"] != "cosine_warmup":
        parts.append("sched-" + cfg["sched"])
    if abs(cfg["lr"] - 0.0003) > 1e-12:
        parts.append(f"lr{cfg['lr']:g}")
    return "_".join(parts)


def rows(path, owner):
    for r in csv.DictReader(open(path, encoding="utf-8")):
        if "cond" not in r or not re.search(r"tum_\d+|balanced_1000", r["cond"]):
            continue
        beta, gamma = float(r["beta"]), float(r["gamma"])
        cfg = dict(opt=r["opt"], lr=float(r["lr"]), wd=float(r["wd"]), sched=r["sched"], aug=r["aug"],
                   batch_size=int(r["batch_size"]), total_updates=int(r["total_updates"]),
                   ckpt_rule="best_val_macro_f1", loss_params=dict(beta=beta, gamma=gamma),
                   code="train_path_v5/v6/v7 (CSV 가져오기)")
        for k in ("repeat_tum", "extra_n"):
            if r.get(k):
                cfg[k] = int(r[k])
        if r.get("count_mode"):
            cfg["count_mode"] = r["count_mode"]
        m = re.search(r"tum_(\d+)", r["cond"])
        tum_count = int(m.group(1)) if m else (1000 if r["cond"] == "balanced_1000" else None)
        v = variant(r["loss"], beta, gamma, cfg, tum_count)
        run_id = f'{r["loss"]}_{r["cond"]}_s{r["seed"]}' + (f"_{v}" if v else "")
        yield dict(
            schema=1, owner=owner, run_id=run_id, method=r["loss"], cond=r["cond"], seed=int(r["seed"]), config=cfg,
            metrics=dict(acc=float(r["test_acc"]), macro_f1=float(r["test_f1"]),
                         tum_recall=float(r["tum_recall"]), tum_precision=float(r["tum_precision"]),
                         tum_f1=float(r["tum_f1"]), others_recall=float(r["others_recall"]),
                         per_class_recall=[float(r[f"recall_c{i}"]) for i in range(9)]),
            extra=dict(source_csv=os.path.basename(path),
                       last_epoch=dict(macro_f1=float(r["last_test_f1"]), tum_recall=float(r["last_tum_recall"]),
                                       tum_precision=float(r["last_tum_precision"])),
                       best_val_macro_f1=float(r["best_val_f1"])))


def main():
    args = sys.argv[1:]
    owner = "unknown"
    if "--owner" in args:
        i = args.index("--owner")
        owner = args[i + 1]
        del args[i:i + 2]
    out, csvs = args[0], args[1:]
    seen, recs = {}, []
    for c in csvs:
        for rec in rows(c, owner):
            if rec["run_id"] in seen:
                first = seen[rec["run_id"]]
                if first["metrics"] != rec["metrics"]:  # 기존 규칙(먼저 읽은 것 유지)은 그대로, 차이는 알린다
                    print(f"주의: {rec['run_id']}가 {first['extra']['source_csv']}와 {c}에서 값이 다름 -> 먼저 읽은 것 사용")
                continue
            seen[rec["run_id"]] = rec
            recs.append(rec)
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    json.dump(recs, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
    print(f"{len(recs)} runs -> {out}")


if __name__ == "__main__":
    main()
