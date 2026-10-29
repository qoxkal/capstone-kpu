"""시험 생성본 검수용 대조군. GPU 노드의 job 안에서만 실행한다.

gen_test.py와 같은 원본(--n, --pick_seed, --part가 같으면 같은 이미지)을 골라 세 가지를 저장한다.
  orig/         원본 그대로 (224)
  resize_only/  224 -> gen_size(bicubic) -> 224(Lanczos). 생성 없이 크기 변환만
  noprompt/     InstructPix2Pix에 빈 프롬프트("")를 넣어 생성 과정만 통과 (step, guidance, image guidance는 gen_test와 같음)
manifest_controls.csv, controls_config.json도 같이 저장한다.
--out에 gen_test.py 결과 폴더(예: v2)를 주면 그 안에 위 폴더가 추가된다 (기존 파일은 건드리지 않음).
"""
import argparse
import csv
import json
import os
import time

from PIL import Image

from gen_test import MODEL_ID, load_rgb, pick_images

NOPROMPT_SEED_OFFSET = 9900   # gen_test의 생성 seed(seed + ii*10000 + pi*100 + k)와 겹치지 않게


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--pick_seed", type=int, default=0)
    p.add_argument("--part", choices=["all", "0", "1"], default="all")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=int, default=20)
    p.add_argument("--guidance", type=float, default=7.5)
    p.add_argument("--img_guidance", type=float, default=1.5)
    p.add_argument("--gen_size", type=int, default=512)
    p.add_argument("--out_size", type=int, default=224)
    return p.parse_args()


def main():
    args = get_args()
    import torch
    from diffusers import EulerAncestralDiscreteScheduler, StableDiffusionInstructPix2PixPipeline

    if os.path.exists(os.path.join(args.out, "manifest_controls.csv")):
        raise SystemExit(f"이미 대조군이 있습니다: {args.out}")
    for d in ("orig", "resize_only", "noprompt"):
        os.makedirs(os.path.join(args.out, d), exist_ok=True)
    images = pick_images(args.src, args.n, args.pick_seed, args.part)
    print(f"[ctrl] 원본 {len(images)}장", flush=True)

    device = "cuda"
    pipe = StableDiffusionInstructPix2PixPipeline.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16, safety_checker=None, requires_safety_checker=False)
    pipe.scheduler = EulerAncestralDiscreteScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)

    json.dump(dict(vars(args), model=MODEL_ID, scheduler="EulerAncestralDiscrete", prompt="",
                   noprompt_seed_offset=NOPROMPT_SEED_OFFSET, torch=torch.__version__),
              open(os.path.join(args.out, "controls_config.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1)
    cols = ["src_path", "src_name", "orig_path", "resize_only_path", "noprompt_path", "gen_seed",
            "steps", "guidance", "img_guidance", "gen_size", "out_size", "seconds"]
    fcsv = open(os.path.join(args.out, "manifest_controls.csv"), "w", newline="", encoding="utf-8")
    wr = csv.DictWriter(fcsv, fieldnames=cols)
    wr.writeheader()

    t_all = time.time()
    for ii, src in enumerate(images):
        stem = os.path.splitext(os.path.basename(src))[0]
        orig = load_rgb(src, args.out_size)
        big = orig.resize((args.gen_size, args.gen_size), Image.BICUBIC)
        p_orig = os.path.join(args.out, "orig", stem + ".png")
        p_rs = os.path.join(args.out, "resize_only", stem + ".png")
        p_np = os.path.join(args.out, "noprompt", stem + ".png")
        orig.save(p_orig)
        big.resize((args.out_size, args.out_size), Image.LANCZOS).save(p_rs)
        gseed = args.seed + ii * 10000 + NOPROMPT_SEED_OFFSET
        t0 = time.time()
        gen = pipe("", image=big, num_inference_steps=args.steps, guidance_scale=args.guidance,
                   image_guidance_scale=args.img_guidance,
                   generator=torch.Generator(device=device).manual_seed(gseed)).images[0]
        gen.resize((args.out_size, args.out_size), Image.LANCZOS).save(p_np)
        wr.writerow(dict(src_path=src, src_name=stem, orig_path=p_orig, resize_only_path=p_rs, noprompt_path=p_np,
                         gen_seed=gseed, steps=args.steps, guidance=args.guidance, img_guidance=args.img_guidance,
                         gen_size=args.gen_size, out_size=args.out_size, seconds=f"{time.time() - t0:.2f}"))
        fcsv.flush()
    fcsv.close()
    print(f"[ctrl] 끝: {args.out} ({time.time() - t_all:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
