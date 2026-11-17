"""철민의 실험3(색 증강) results/raw 를 results/ 에 넣을 수 있는 묶음 파일(*.runs.json, schema 1)로 바꾼다.
    python3 tools/import_exp3.py <results/raw 폴더> results/imported/cheolmin_coloraug.runs.json --owner cheolmin
입력: <raw>/<시드>/<조건>/{test.json, val.json}  (조건: CE, brightness, hed, hsv, stain_light, stain_strong)
- 지표는 철민 패키지가 이미 계산한 값을 그대로 옮긴다(점수 없음 → 다시 계산하지 않는다). tools/import_exp2.py 와 같은 방식.
- CE 조건은 실험2의 A와 시드별 혼동행렬이 같아(5시드 모두 확인) 중복이라 가져오지 않는다.
- 색 증강 조건의 세부 값(밝기 범위, σ 등)은 raw에 없어 만들어 넣지 않고 조건 이름만 variant/config.color_aug에 적는다.
- 검증 세트(val)는 10,004장으로 실험2의 val_select(6,000장)와 다르다. schema 1(legacy) 전용.
"""
import argparse, json, os, sys

sys.path.insert(0, os.path.dirname(__file__))
from import_exp2 import metrics_of  # noqa: E402

ARMS = ("brightness", "hed", "hsv", "stain_light", "stain_strong")


def build(raw, owner):
    runs = []
    for seed in sorted(os.listdir(raw), key=int):
        for arm in sorted(os.listdir(os.path.join(raw, seed))):
            if arm == "CE":
                continue
            if arm not in ARMS:
                raise SystemExit(f"알 수 없는 조건 이름: {arm}")
            d = os.path.join(raw, seed, arm)
            t = json.load(open(os.path.join(d, "test.json"), encoding="utf-8"))
            v = json.load(open(os.path.join(d, "val.json"), encoding="utf-8"))
            if t["seed"] != int(seed) or t["arm"] != arm or t["updates"] != 4200:
                raise SystemExit(f"{d}: seed/arm/updates가 폴더와 다름")
            cfg = dict(opt="adamw", lr=0.0003, wd=0.0001, sched="linear_warmup_cosine", aug="hflip0.5_vflip0.5_rot90",
                       batch_size=64, total_updates=4200, warmup_steps=200, ckpt_rule="best_strict_first",
                       pretrained="IMAGENET1K_V1", loss_params={}, color_aug=arm,
                       code="augmentation (철민 실험3 패키지)")
            runs.append(dict(
                schema=1, owner=owner, run_id=f"ce_tum_0050_s{seed}_{arm}", method="ce", cond="tum_0050", seed=int(seed),
                variant=f"color_{arm}", config=cfg, metrics=metrics_of(t),
                val_metrics=dict(metrics_of(v), split="val"),
                extra=dict(source=f"철민 실험3 results/raw/{seed}/{arm}", plan_hash=t["plan_hash"],
                           config_source="철민 패키지 값. 색 증강 세부 값과 분류층(linear/cosine) 미확인",
                           eval_note="val은 10,004장으로 우리 ext_val(3,587장)·실험2 val_select(6,000장)와 다름, test는 7,180장. "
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
