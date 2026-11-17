"""철민의 실험2(오버샘플링) results/raw 를 results/ 에 넣을 수 있는 묶음 파일(*.runs.json, schema 1)로 바꾼다.
    python3 tools/import_exp2.py <results/raw 폴더> results/imported/cheolmin_oversampling.runs.json --owner cheolmin
입력: <raw>/<시드>/<조건>/{test.json, val_select.json}  (조건: A, B_x<N>, C_m<M>_x<N>)
- 지표는 철민 패키지가 이미 계산한 값을 그대로 옮긴다(혼동행렬 포함). 점수(logit)가 없어서 이 도구는 지표를 다시 계산하지 않는다.
- 설정은 철민 패키지의 configs/protocol_p2.json 값(우리 baseline v2 P2와 같은 값)을 쓴다. 패키지가 분류층(linear/cosine)을
  JSON에 남기지 않아 loss_params에 넣지 않고 extra에 "미확인"으로 적는다.
- 조건 이름: A 기본(CE 그대로) / B_x<N> 원본 반복(repeat_tum=N, variant repeat_m<N-1>) / C_m<M>_x<N> Mixup(variant mixup_m<M>_x<N>).
- schema 1(legacy) 전용이다. v2 레코드로 승격하지 않는다.
"""
import argparse, json, os, re, sys

KEEP = ("acc", "macro_f1", "tum_recall", "tum_precision", "tum_f1", "tum_ap", "per_class_recall", "confusion",
        "non_tum_macro_f1", "balanced_acc", "nll", "brier", "ece15")


def parse_arm(arm):
    if arm == "A":
        return dict(variant="", cfg={})
    m = re.fullmatch(r"B_x(\d+)", arm)
    if m:
        n = int(m.group(1))
        return dict(variant=f"repeat_m{n - 1}", cfg=dict(repeat_tum=n))
    m = re.fullmatch(r"C_m(\d+)_x(\d+)", arm)
    if m:
        mm, n = int(m.group(1)), int(m.group(2))
        return dict(variant=f"mixup_m{mm}_x{n}", cfg=dict(mixup_m=mm, mixup_x=n))
    raise ValueError(f"알 수 없는 조건 이름: {arm}")


def metrics_of(j):
    m = j["metrics"]
    out = {k: m[k] for k in KEEP if k in m}
    out["n_test"] = int(m["n"])
    out["n_tum_test"] = int(m["n_tum"])
    return out


def build(raw, owner):
    runs = []
    for seed in sorted(os.listdir(raw), key=int):
        for arm in os.listdir(os.path.join(raw, seed)):
            d = os.path.join(raw, seed, arm)
            tj, vj = os.path.join(d, "test.json"), os.path.join(d, "val_select.json")
            if not (os.path.exists(tj) and os.path.exists(vj)):
                print(f"건너뜀(파일 없음): {d}", file=sys.stderr)
                continue
            t, v = json.load(open(tj, encoding="utf-8")), json.load(open(vj, encoding="utf-8"))
            if t["seed"] != int(seed) or t["arm"] != arm or t["updates"] != 4200:
                raise SystemExit(f"{d}: seed/arm/updates가 폴더와 다름")
            a = parse_arm(arm)
            cfg = dict(opt="adamw", lr=0.0003, wd=0.0001, sched="linear_warmup_cosine", aug="hflip0.5_vflip0.5_rot90",
                       batch_size=64, total_updates=4200, warmup_steps=200, ckpt_rule="best_strict_first",
                       pretrained="IMAGENET1K_V1", loss_params={}, code="oversampling/worker.py (철민 실험2 패키지)")
            cfg.update(a["cfg"])
            runs.append(dict(
                schema=1, owner=owner, run_id=f"ce_tum_0050_s{seed}_{arm}", method="ce", cond="tum_0050", seed=int(seed),
                variant=a["variant"], config=cfg, metrics=metrics_of(t),
                val_metrics=dict(metrics_of(v), split="val_select"),
                extra=dict(source=f"철민 실험2 results/raw/{seed}/{arm}", plan_hash=t["plan_hash"],
                           config_source="철민 패키지 configs/protocol_p2.json 값(우리 baseline v2 P2와 같음). 분류층(linear/cosine) 미확인",
                           eval_note="val_select 6,000장은 우리 ext_val(3,587장)과 다른 평가 세트, test는 7,180장(공식 test 전체). "
                                     "test는 철민 패키지 안에서 이미 열렸고 우리 선택 잠금 절차와 별개",
                           metrics_source="철민 패키지가 계산한 값을 옮김(점수 없음)")))
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("out")
    ap.add_argument("--owner", required=True, choices=["hyeona", "cheolmin", "bomin"])
    a = ap.parse_args()
    runs = build(a.raw, a.owner)
    json.dump(runs, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"{len(runs)} runs -> {a.out}")


if __name__ == "__main__":
    main()
