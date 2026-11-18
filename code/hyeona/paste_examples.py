"""희소 클래스 붙이기(CMO)가 실제로 어떤 사진을 만들었는지 본다: 학습과 같은 난수 순서로 앞쪽 update를 다시 뽑아서
  (1) 원본 / 붙인 조각의 원본 / 합성 사진 / 정답 비율 을 한 장에 그린 그림,
  (2) 붙인 조각이 비어 있는(흰 배경) 비율 통계
를 저장한다. 모델·학습은 쓰지 않는다(재학습 없음). test 이미지는 열지 않는다. 숫자를 지어내지 않고 학습 코드(train.py 331~364줄)와
같은 순서로 같은 함수(sample_fliprot, sample_stain, sample_cutmix, sample_cutmix_rare, paste_box)를 부른다.

가설(확인용): 코드는 조각 안에 조직이 있는지 보지 않고 사각형을 뽑는다. 그러면 "희소 클래스 30%"라는 정답을 주었는데
그 조각이 흰 배경뿐이거나 구분할 구조가 없을 수 있다. 이 스크립트는 그것이 실제로 얼마나 자주 일어나는지 센다.
(조직이 비었는지의 기준 --white-level, --white-frac는 눈으로 보기 위한 어림 기준이며 학습에는 쓰이지 않는다.)

GPU 노드에서 sbatch로 돌린다 (master 노드에서는 돌리지 않는다). 예:
  python code/hyeona/paste_examples.py --protocol configs/protocol_p2_cos_sj_strong.json --manifests data_manifests/pm224_v2_p11 \
      --pool-root /local_datasets/$USER/pathmnist224_TUM_seed11 --cache-root /local_datasets/$USER/pm224_v2_cache \
      --cond mus_0050 --seed 11 --cutmix-prob 0.5 --out /data/$USER/paste_examples
"""
import argparse
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))   # code/ (v2 패키지)

from v2.augment import (apply_fliprot, apply_stain, paste_box, sample_cutmix, sample_cutmix_rare,  # noqa: E402
                        sample_fliprot, sample_stain)
from v2.config import derive_seed, load_protocol, stain_config  # noqa: E402
from v2.data import ImageStore, PlanImages, build_cache  # noqa: E402
from v2.ids import CLASS_NAMES, NUM_CLASSES, rare_class  # noqa: E402
from v2.manifests import V2Manifests  # noqa: E402
from v2.plans import build_plan  # noqa: E402
from v2.rng import numpy_stream  # noqa: E402
from v2.sampling import PlanSampler  # noqa: E402


def to_input(x_u8, mean, std, stain_params=None):
    """train.py의 to_input과 같다 (CPU)."""
    import torch
    x = torch.from_numpy(np.ascontiguousarray(x_u8)).permute(0, 3, 1, 2).float().div_(255.0)
    if stain_params is not None:
        x = apply_stain(x, stain_params)
    return (x - mean) / std


def to_uint8(x, mean, std):
    """정규화 풀기 (B,3,H,W) -> (B,H,W,3) uint8."""
    img = (x * std + mean).clamp(0.0, 1.0).permute(0, 2, 3, 1).numpy()
    return (img * 255.0 + 0.5).astype(np.uint8)


def empty_fraction(patch_u8, level):
    """조각에서 세 채널이 모두 level(0~1)보다 밝은 화소의 비율 = 흰 배경에 가까운 정도."""
    p = patch_u8.astype(np.float32) / 255.0
    return float((p.min(axis=-1) > level).mean()) if p.size else float("nan")


def replay(a, protocol, rows_fn):
    import torch
    mean = torch.tensor(protocol["input"]["mean"]).view(1, 3, 1, 1)
    std = torch.tensor(protocol["input"]["std"]).view(1, 3, 1, 1)
    size = int(protocol["input"]["size"])
    plan_imgs, sampler, rare_items = rows_fn
    stain = stain_config(protocol)
    aug_gen, mix_gen = numpy_stream(a.seed, "augment"), numpy_stream(a.seed, "mixup")
    stain_gen = numpy_stream(a.seed, "stain") if stain is not None else None
    records, shown = [], []
    for u in range(a.updates):
        items = sampler.next_batch()
        x_u8, y = plan_imgs.batch(items)
        params = sample_fliprot(aug_gen, len(items), protocol["augment"]["hflip"], protocol["augment"]["vflip"])
        sp = (sample_stain(stain_gen, len(items), float(stain["sigma"]), float(stain["bias"]), float(stain["p"]))
              if stain is not None else None)
        x = apply_fliprot(to_input(x_u8, mean, std, sp), params)
        lam, perm, box = sample_cutmix(mix_gen, len(items), float(a.cutmix_alpha), size)
        src, src_fr, src_st = sample_cutmix_rare(mix_gen, len(items), len(rare_items), stain)
        cm_on = True if a.cutmix_prob >= 1.0 else bool(mix_gen.random() < a.cutmix_prob)   # train.py 349줄과 같은 순서
        if not cm_on:
            continue
        sx_u8, _ = plan_imgs.batch(rare_items[src])
        src_x = apply_fliprot(to_input(sx_u8, mean, std, src_st), src_fr)
        onehot = torch.nn.functional.one_hot(torch.from_numpy(y), NUM_CLASSES).float()
        src_oh = torch.nn.functional.one_hot(torch.full((len(items),), rare_class(a.cond)), NUM_CLASSES).float()
        mixed, soft = paste_box(x, onehot, lam, box, src_x, src_oh)
        y1, y2, x1, x2 = box
        patch = to_uint8(src_x, mean, std)[:, y1:y2, x1:x2]
        for i in range(len(items)):
            records.append(dict(update=u, i=i, true=CLASS_NAMES[int(y[i])], paste_area=round(1.0 - lam, 4),
                                patch_empty_frac=round(empty_fraction(patch[i], a.white_level), 4)))
        if len(shown) < a.batches:
            shown.append(dict(update=u, lam=lam, box=box, y=y, orig=to_uint8(x, mean, std), src=to_uint8(src_x, mean, std),
                              mixed=to_uint8(mixed, mean, std)))
    return records, shown


def draw_batch(sh, a, path):
    from PIL import Image, ImageDraw
    n, s = min(a.per_batch, len(sh["y"])), a.thumb
    head = 44
    canvas = Image.new("RGB", (3 * s + 4 * 6, head + n * (s + 22)), (255, 255, 255))
    dr = ImageDraw.Draw(canvas)
    y1, y2, x1, x2 = sh["box"]
    dr.text((6, 4), f"update {sh['update']}  조각 면적 {(1 - sh['lam']) * 100:.0f}%  (희소 {CLASS_NAMES[rare_class(a.cond)]})", fill=(0, 0, 0))
    for k, name in enumerate(("원본 사진(증강 뒤)", "붙인 조각의 원본", "합성 사진")):
        dr.text((6 + k * (s + 6), 24), name, fill=(0, 0, 0))
    for r in range(n):
        top = head + r * (s + 22)
        for k, key in enumerate(("orig", "src", "mixed")):
            im = Image.fromarray(sh[key][r]).resize((s, s), Image.BILINEAR)
            canvas.paste(im, (6 + k * (s + 6), top))
            if key in ("src", "mixed"):   # 붙인 사각형 위치를 테두리로 표시
                f = s / sh[key].shape[1]
                ImageDraw.Draw(canvas).rectangle([6 + k * (s + 6) + x1 * f, top + y1 * f, 6 + k * (s + 6) + x2 * f - 1, top + y2 * f - 1],
                                                 outline=(255, 0, 0))
        dr.text((6, top + s + 4), f"정답 {CLASS_NAMES[int(sh['y'][r])]} {sh['lam'] * 100:.0f}% + {CLASS_NAMES[rare_class(a.cond)]} {(1 - sh['lam']) * 100:.0f}%", fill=(0, 0, 0))
    canvas.save(path)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--protocol", required=True)
    p.add_argument("--manifests", required=True)
    p.add_argument("--pool-root", required=True)
    p.add_argument("--cache-root", required=True)
    p.add_argument("--cond", required=True, help="예: mus_0050 (희소 클래스 돌리기 조건)")
    p.add_argument("--subset", default="r101")
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--cutmix-prob", type=float, default=0.5)
    p.add_argument("--cutmix-alpha", type=float, default=1.0)
    p.add_argument("--updates", type=int, default=300, help="앞쪽 몇 update를 다시 뽑을지 (통계용)")
    p.add_argument("--batches", type=int, default=2, help="그림으로 그릴 붙인 배치 수")
    p.add_argument("--per-batch", type=int, default=6, help="배치마다 그릴 사진 수")
    p.add_argument("--thumb", type=int, default=160)
    p.add_argument("--white-level", type=float, default=0.85, help="'비었다'고 볼 밝기(세 채널 모두 이 값보다 밝음). 어림 기준")
    p.add_argument("--white-frac", type=float, default=0.5, help="조각의 이 비율 이상이 비면 '빈 조각'으로 센다. 어림 기준")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    protocol = load_protocol(a.protocol)[0]   # (프로토콜, 해시)
    m = V2Manifests(a.manifests)
    shape = m.meta["image_shape"]
    meta, rows = build_plan(m, a.subset, a.cond, 1)
    store = ImageStore(m, a.pool_root, None, None)
    plan_imgs = PlanImages(rows, "orig", None)
    arr, _ = build_cache(store, plan_imgs.unique_keys, a.cache_root, shape)
    plan_imgs.attach(arr)
    sampler = PlanSampler(len(rows), int(protocol["batch_size"]), derive_seed(a.seed, "shuffle"))
    rare_items = np.flatnonzero(plan_imgs.labels == rare_class(a.cond)).astype(np.int64)

    records, shown = replay(a, protocol, (plan_imgs, sampler, rare_items))
    os.makedirs(a.out, exist_ok=True)
    tag = f"{a.cond}_s{a.seed}_p{a.cutmix_prob:g}"
    for k, sh in enumerate(shown, 1):
        draw_batch(sh, a, os.path.join(a.out, f"paste_{tag}_{k}.png"))
    with open(os.path.join(a.out, f"paste_stats_{tag}.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["update", "i", "true", "paste_area", "patch_empty_frac"])
        w.writeheader()
        w.writerows(records)

    ef = np.array([r["patch_empty_frac"] for r in records])
    area = np.array([r["paste_area"] for r in records])
    empty = ef >= a.white_frac
    # 정답 양으로 본 비중: 희소 클래스 몫 중 '빈 조각'에서 온 만큼
    mass_empty = float((area * empty).sum() / max(area.sum(), 1e-9))
    nb = len({r["update"] for r in records})
    print(f"{a.cond} 시드 {a.seed} 확률 {a.cutmix_prob:g}: 앞 {a.updates} update 중 붙인 배치 {nb}개, 붙인 조각 {len(records)}개")
    print(f"  조각 면적(정답 몫) 평균 {area.mean() * 100:.1f}%")
    print(f"  조각 중 {a.white_level:.2f}보다 밝은 화소가 {a.white_frac * 100:.0f}% 이상인 '빈 조각' {empty.mean() * 100:.1f}%")
    print(f"  희소 클래스에 준 정답 몫 중 빈 조각에서 온 몫 {mass_empty * 100:.1f}%")
    print(f"  조각 속 흰 화소 비율: 평균 {ef.mean() * 100:.1f}%, 중앙값 {np.median(ef) * 100:.1f}%")
    print(f"저장: {a.out} (그림 {len(shown)}장, paste_stats_{tag}.csv)")


if __name__ == "__main__":
    main()
