"""생성본 색 정규화 후처리 (Reinhard). 새로 생성하지 않고 이미 만든 raw를 원본(부모) 색에 맞춘다.

생성기(InstructPix2Pix)가 색을 바꿔서 TUM 유지율이 낮아지는지 확인하려는 1회 시도용이다.
방법: 생성본 raw와 부모 원본을 Lab 색공간으로 바꾸고, 채널별로 평균과 표준편차를
      생성본 -> 원본 값으로 맞춘다 (이미지 한 장 단위, 학습에 쓰지 않는 값은 쓰지 않음).
입력: gen_test.py 결과 폴더 (manifest.csv, raw/<프롬프트>/*.png)
출력: <결과폴더>_cn/ 아래 raw/, mix_nofrac/, manifest.csv (경로와 mask는 그대로 이어받고 tum_prob, label_kept는 비워 둠)
mix_nofrac는 정규화한 raw와 원본을 manifest의 mask로 다시 반반 합쳐 만든다 (gen_test.hybrid와 같은 함수).
mix_frac(프랙탈)은 시험에서 쓰지 않았으므로 만들지 않는다.
CPU만 쓰지만 master 노드에서 돌리지 않는다 (srun/sbatch로 받은 노드에서만).
사용: python color_norm.py --gen_dir /data/$USER/gen_test/v2
"""
import argparse
import csv
import json
import os

import numpy as np
from PIL import Image

from gen_test import hybrid

M_RGB2XYZ = np.array([[0.4124564, 0.3575761, 0.1804375],
                      [0.2126729, 0.7151522, 0.0721750],
                      [0.0193339, 0.1191920, 0.9503041]])
WHITE = np.array([0.95047, 1.0, 1.08883])
EPS = 216 / 24389
KAPPA = 24389 / 27


def rgb_to_lab(rgb_u8):
    c = rgb_u8.astype(np.float64) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    t = (lin @ M_RGB2XYZ.T) / WHITE
    f = np.where(t > EPS, np.cbrt(t), (KAPPA * t + 16) / 116)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def lab_to_rgb(lab):
    fy = (lab[..., 0] + 16) / 116
    fx = fy + lab[..., 1] / 500
    fz = fy - lab[..., 2] / 200
    f = np.stack([fx, fy, fz], -1)
    t = np.where(f ** 3 > EPS, f ** 3, (116 * f - 16) / KAPPA)
    lin = np.clip((t * WHITE) @ np.linalg.inv(M_RGB2XYZ).T, 0, 1)
    c = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - 0.055)
    return np.clip(c * 255.0, 0, 255).round().astype(np.uint8)


def reinhard(gen_u8, ref_u8):
    g, r = rgb_to_lab(gen_u8), rgb_to_lab(ref_u8)
    gm, gs = g.mean((0, 1)), g.std((0, 1))
    rm, rs = r.mean((0, 1)), r.std((0, 1))
    out = (g - gm) / np.maximum(gs, 1e-6) * rs + rm
    return lab_to_rgb(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--gen_dir", required=True, help="gen_test.py 결과 폴더")
    p.add_argument("--out_size", type=int, default=224)
    args = p.parse_args()
    src_dir = args.gen_dir.rstrip("/")
    out_dir = src_dir + "_cn"
    if os.path.exists(os.path.join(out_dir, "manifest.csv")):
        raise SystemExit(f"이미 결과가 있습니다: {out_dir}")
    rows = list(csv.DictReader(open(os.path.join(src_dir, "manifest.csv"), encoding="utf-8")))
    for sub in ("raw", "mix_nofrac"):
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)
    cols = list(rows[0].keys())
    fcsv = open(os.path.join(out_dir, "manifest.csv"), "w", newline="", encoding="utf-8")
    wr = csv.DictWriter(fcsv, fieldnames=cols)
    wr.writeheader()
    for r in rows:
        orig = Image.open(r["src_path"]).convert("RGB")
        if orig.size != (args.out_size, args.out_size):
            orig = orig.resize((args.out_size, args.out_size), Image.BICUBIC)
        orig = np.asarray(orig)
        gen = np.asarray(Image.open(r["raw_path"]).convert("RGB"))
        cn = reinhard(gen, orig)
        rel = os.path.relpath(r["raw_path"], src_dir)               # raw/<프롬프트>/<이름>.png
        raw_p = os.path.join(out_dir, rel)
        os.makedirs(os.path.dirname(raw_p), exist_ok=True)
        Image.fromarray(cn).save(raw_p)
        nof_p = os.path.join(out_dir, "mix_nofrac", *rel.split(os.sep)[1:])
        os.makedirs(os.path.dirname(nof_p), exist_ok=True)
        Image.fromarray(hybrid(orig, cn, r["mask"])).save(nof_p)
        r = dict(r, raw_path=raw_p, nofrac_path=nof_p, frac_path="", tum_prob="", label_kept="")
        wr.writerow(r)
    fcsv.close()
    json.dump(dict(source=src_dir, method="Reinhard(Lab, per-image mean/std -> parent original)", n=len(rows)),
              open(os.path.join(out_dir, "color_norm_config.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"[cn] 끝: {out_dir} ({len(rows)}장)")


if __name__ == "__main__":
    main()
