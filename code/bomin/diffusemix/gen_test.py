"""DiffuseMix 시험 생성 (프롬프트·해상도 확인용). GPU 노드의 job 안에서만 실행한다.

DiffuseMix (Islam et al., CVPR 2024) 순서
  1) InstructPix2Pix로 원본을 프롬프트대로 바꾼 생성본을 만든다.
     프롬프트 틀: "A transformed version of image into {prompt}"
  2) 원본과 생성본을 반씩 붙인다 (가로/세로 반, 좌우·상하 뒤집기 포함 4가지 마스크 중 하나).
  3) 프랙탈 이미지와 섞는다: A = lam * F + (1 - lam) * H, lam = 0.20
논문에 없는 값(생성 step 수, guidance, 해상도 처리, 원본당 장수)은 옵션으로 두고 manifest에 모두 기록한다.

해상도: InstructPix2Pix는 512px 기준이라 224 -> 512(bicubic)로 키워 생성하고 다시 224(Lanczos)로 줄인다.

사용 예 (run_gen_test.sh가 부른다)
  python gen_test.py --src /local_datasets/$USER/pathmnist224_TUM_seed11/conditions/tum_0050/train/08_TUM \
      --prompts prompts_test.txt --out /data/$USER/gen_test/v0 --n 10
  python gen_test.py --smoke ...   # 이미지 1장 x 프롬프트 1개만 (설치 확인용)

출력 (--out 아래)
  raw/<프롬프트>/        생성본 그대로 (224)
  mix_nofrac/<프롬프트>/ 원본 반 + 생성본 반
  mix_frac/<프롬프트>/   위에 프랙탈을 섞은 것 (--fractal_dir를 줄 때만)
  grid/<프롬프트>/       원본 | 생성본 | 반반 | 프랙탈 (눈으로 보는 용도)
  <프롬프트> 폴더 이름은 p00_mosaic처럼 번호_프롬프트 (라벨 검수에서 프롬프트별 보존율을 내기 위함)
  manifest.csv, run_config.json
test 이미지는 쓰지 않는다. --src에는 train 폴더만 넣는다.
"""
import argparse
import csv
import glob
import json
import os
import random
import re
import time

import numpy as np
from PIL import Image

TEMPLATE = "A transformed version of image into {}"
MODEL_ID = "timbrooks/instruct-pix2pix"
MASKS = ["left_orig", "right_orig", "top_orig", "bottom_orig"]


def half_mask(h, w, kind):
    """원본을 남길 위치가 1인 마스크 (h, w, 1)."""
    m = np.zeros((h, w, 1), dtype=np.float32)
    if kind == "left_orig":
        m[:, : w // 2] = 1
    elif kind == "right_orig":
        m[:, w // 2:] = 1
    elif kind == "top_orig":
        m[: h // 2] = 1
    elif kind == "bottom_orig":
        m[h // 2:] = 1
    else:
        raise ValueError(kind)
    return m


def hybrid(orig, gen, kind):
    """orig, gen: (h, w, 3) uint8 -> 반반 이미지 uint8."""
    o = orig.astype(np.float32)
    g = gen.astype(np.float32)
    m = half_mask(o.shape[0], o.shape[1], kind)
    return np.clip(o * m + g * (1 - m), 0, 255).round().astype(np.uint8)


def blend_fractal(h_img, frac, lam):
    """A = lam * F + (1 - lam) * H."""
    a = lam * frac.astype(np.float32) + (1 - lam) * h_img.astype(np.float32)
    return np.clip(a, 0, 255).round().astype(np.uint8)


def load_rgb(path, size=None):
    im = Image.open(path).convert("RGB")
    if size is not None and im.size != (size, size):
        im = im.resize((size, size), Image.BICUBIC)
    return im


def read_prompts(path):
    out = []
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if line and not line.startswith("#"):
            out.append(line)
    if not out:
        raise SystemExit(f"프롬프트가 없습니다: {path}")
    return out


def pick_images(src, n, pick_seed, part):
    files = sorted(glob.glob(os.path.join(src, "*.png")))
    if not files:
        raise SystemExit(f"png가 없습니다: {src}")
    rng = random.Random(pick_seed)
    chosen = sorted(rng.sample(files, min(n, len(files))))
    if part in ("0", "1"):           # 현아/보민이 반씩 나눌 때: 짝수번째 / 홀수번째
        chosen = chosen[int(part)::2]
    return chosen


def prompt_dir(pi, prompt):
    slug = re.sub(r"[^a-z0-9]+", "_", prompt.lower()).strip("_")[:40]
    return f"p{pi:02d}_{slug}"


def save_grid(path, ims, size=224):
    canvas = Image.new("RGB", (size * len(ims), size), (255, 255, 255))
    for i, im in enumerate(ims):
        canvas.paste(im.resize((size, size)), (i * size, 0))
    canvas.save(path)


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True, help="원본 TUM train png 폴더")
    p.add_argument("--prompts", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=10, help="원본 몇 장을 쓸지")
    p.add_argument("--pick_seed", type=int, default=0, help="원본 고르는 시드")
    p.add_argument("--part", choices=["all", "0", "1"], default="all", help="고른 원본을 둘로 나눌 때 0 또는 1")
    p.add_argument("--m", type=int, default=1, help="원본 x 프롬프트당 생성 장수")
    p.add_argument("--seed", type=int, default=0, help="생성 시드 기준값")
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--guidance", type=float, default=7.5, help="text guidance")
    p.add_argument("--img_guidance", type=float, default=1.5, help="image guidance (클수록 원본에 가깝게)")
    p.add_argument("--gen_size", type=int, default=512)
    p.add_argument("--out_size", type=int, default=224)
    p.add_argument("--fractal_dir", default=None, help="프랙탈 png/jpg 폴더 (없으면 프랙탈 단계 생략)")
    p.add_argument("--lam", type=float, default=0.20)
    p.add_argument("--smoke", action="store_true", help="1장 x 프롬프트 1개만")
    return p.parse_args()


def main():
    args = get_args()
    import torch
    from diffusers import EulerAncestralDiscreteScheduler, StableDiffusionInstructPix2PixPipeline

    if os.path.exists(os.path.join(args.out, "manifest.csv")):
        raise SystemExit(f"이미 결과가 있습니다. 새 폴더를 쓰세요: {args.out}")
    prompts = read_prompts(args.prompts)
    images = pick_images(args.src, args.n, args.pick_seed, args.part)
    if args.smoke:
        images, prompts, args.m = images[:1], prompts[:1], 1
    kinds = ("raw", "mix_nofrac", "grid") + (("mix_frac",) if args.fractal_dir else ())
    for pi, pr in enumerate(prompts):
        for d in kinds:
            os.makedirs(os.path.join(args.out, d, prompt_dir(pi, pr)), exist_ok=True)
    fractals = []
    if args.fractal_dir:
        fractals = sorted(f for f in glob.glob(os.path.join(args.fractal_dir, "*"))
                          if f.lower().endswith((".png", ".jpg", ".jpeg")))
        if not fractals:
            raise SystemExit(f"프랙탈 이미지가 없습니다: {args.fractal_dir}")
    print(f"[gen] 원본 {len(images)}장 x 프롬프트 {len(prompts)}개 x m={args.m}"
          f" = {len(images) * len(prompts) * args.m}장, 프랙탈 {len(fractals)}장", flush=True)

    device = "cuda"
    pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16, safety_checker=None, requires_safety_checker=False)
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)

    cfg = dict(vars(args), model=MODEL_ID, template=TEMPLATE, scheduler="EulerAncestralDiscrete",
               n_images=len(images), prompt_list=prompts, torch=torch.__version__)
    json.dump(cfg, open(os.path.join(args.out, "run_config.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)

    cols = ["raw_path", "nofrac_path", "frac_path", "src_path", "src_name", "k", "prompt_id", "prompt",
            "mask", "fractal_file", "lam", "gen_seed", "model", "steps", "guidance", "img_guidance",
            "gen_size", "out_size", "seconds", "tum_prob", "label_kept"]
    fcsv = open(os.path.join(args.out, "manifest.csv"), "w", newline="", encoding="utf-8")
    wr = csv.DictWriter(fcsv, fieldnames=cols)
    wr.writeheader()

    t_all = time.time()
    for ii, src in enumerate(images):
        orig = load_rgb(src, args.out_size)
        orig_big = orig.resize((args.gen_size, args.gen_size), Image.BICUBIC)
        stem = os.path.splitext(os.path.basename(src))[0]
        for pi, pr in enumerate(prompts):
            for k in range(args.m):
                gseed = args.seed + ii * 10000 + pi * 100 + k
                rng = random.Random(gseed)
                t0 = time.time()
                gen = pipe(TEMPLATE.format(pr), image=orig_big, num_inference_steps=args.steps,
                           guidance_scale=args.guidance, image_guidance_scale=args.img_guidance,
                           generator=torch.Generator(device=device).manual_seed(gseed)).images[0]
                gen = gen.resize((args.out_size, args.out_size), Image.LANCZOS)
                sec = time.time() - t0
                name = f"{stem}_p{pi:02d}_k{k}"
                pdir = prompt_dir(pi, pr)
                raw_p = os.path.join(args.out, "raw", pdir, name + ".png")
                gen.save(raw_p)
                mask = rng.choice(MASKS)
                hyb = Image.fromarray(hybrid(np.asarray(orig), np.asarray(gen), mask))
                nof_p = os.path.join(args.out, "mix_nofrac", pdir, name + ".png")
                hyb.save(nof_p)
                frac_p, frac_file, row_ims = "", "", [orig, gen, hyb]
                if fractals:
                    frac_file = rng.choice(fractals)
                    fr = load_rgb(frac_file, args.out_size)
                    mixed = Image.fromarray(blend_fractal(np.asarray(hyb), np.asarray(fr), args.lam))
                    frac_p = os.path.join(args.out, "mix_frac", pdir, name + ".png")
                    mixed.save(frac_p)
                    row_ims.append(mixed)
                save_grid(os.path.join(args.out, "grid", pdir, name + ".png"), row_ims, args.out_size)
                wr.writerow(dict(raw_path=raw_p, nofrac_path=nof_p, frac_path=frac_p, src_path=src,
                                 src_name=stem, k=k, prompt_id=pi, prompt=pr, mask=mask,
                                 fractal_file=os.path.basename(frac_file), lam=args.lam if fractals else "",
                                 gen_seed=gseed, model=MODEL_ID, steps=args.steps, guidance=args.guidance,
                                 img_guidance=args.img_guidance, gen_size=args.gen_size,
                                 out_size=args.out_size, seconds=f"{sec:.2f}", tum_prob="", label_kept=""))
                fcsv.flush()
        print(f"[gen] {ii + 1}/{len(images)} 완료 ({time.time() - t_all:.0f}s)", flush=True)
    fcsv.close()
    print(f"[gen] 끝: {args.out} ({time.time() - t_all:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
