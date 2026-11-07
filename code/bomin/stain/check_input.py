"""stain jitter 실행 점검 1: 학습 입력에 jitter가 실제로 적용되고 픽셀 값이 바뀌는지 숫자로 확인한다 (그림 없음).

학습과 같은 경로를 쓴다: 시드 스트림 "stain"에서 sample_stain으로 파라미터를 뽑고 apply_stain(torch)으로 바꾼다.
클래스마다 학습 사진 n장(source_index 오름차순 앞쪽)을 골라, 이미지별 평균 |변화량|(0~255 단위)을 출력한다.
GPU 노드 안에서 실행 (master 금지). 사용 예:
  python code/bomin/stain/check_input.py --pool-root /local_datasets/$USER/pathmnist224_TUM_seed11 \
      --cache-root /local_datasets/$USER/pm224_v2_cache \
      --protocols configs/protocol_p2_cos_sj_light.json configs/protocol_p2_cos_sj_strong.json
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "code"))

import torch  # noqa: E402

from v2.augment import apply_stain, sample_stain  # noqa: E402
from v2.config import load_protocol, stain_config  # noqa: E402
from v2.data import ImageStore, build_cache  # noqa: E402
from v2.ids import CLASS_NAMES, NUM_CLASSES  # noqa: E402
from v2.manifests import V2Manifests  # noqa: E402
from v2.rng import numpy_stream  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifests", default=os.path.join(REPO, "data_manifests", "pm224_v2_p11"))
    p.add_argument("--pool-root", required=True)
    p.add_argument("--cache-root", required=True)
    p.add_argument("--protocols", nargs="+", required=True)
    p.add_argument("--seed", type=int, default=11)
    p.add_argument("--per-class", type=int, default=8)
    a = p.parse_args()

    m = V2Manifests(a.manifests)
    rows = m.legacy["rows"]["train"]
    ids, labels = [], []
    for c in range(NUM_CLASSES):
        for si in sorted(r["source_index"] for r in rows if r["class_id"] == c)[:a.per_class]:
            ids.append(f"{m.data_version}:train:{si}")
            labels.append(c)
    labels = np.asarray(labels)
    arr, _ = build_cache(ImageStore(m, a.pool_root), ids, a.cache_root, m.meta["image_shape"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x01 = torch.from_numpy(np.ascontiguousarray(arr)).to(device).permute(0, 3, 1, 2).float().div_(255.0)
    print(f"[check] {len(ids)}장 ({a.per_class}장 x {NUM_CLASSES}클래스), device={device}", flush=True)
    ok = True
    for path in a.protocols:
        protocol, phash = load_protocol(path)
        st = stain_config(protocol)
        if st is None:
            print(f"[check] {path}: stain 설정 없음", flush=True)
            ok = False
            continue
        sp = sample_stain(numpy_stream(a.seed, "stain"), len(ids), float(st["sigma"]), float(st["bias"]), float(st["p"]))
        y = apply_stain(x01, sp)
        d = (y - x01).abs().mean(dim=(1, 2, 3)).cpu().numpy() * 255.0
        finite = bool(torch.isfinite(y).all())
        in_range = bool((y >= 0).all() and (y <= 1).all())
        changed = int((d > 0).sum())
        print(f"\n== {protocol['protocol_id']} (sigma {st['sigma']}, bias {st['bias']}, p {st['p']}, hash {phash[:12]})")
        print(f"적용된 이미지 {int(sp[0].sum())}/{len(ids)}, 픽셀이 바뀐 이미지 {changed}/{len(ids)}, "
              f"값 정상(NaN 없음) {finite}, 0~1 범위 {in_range}")
        print(f"이미지별 평균 |변화량| (0~255): 평균 {d.mean():.2f}, 최소 {d.min():.2f}, 최대 {d.max():.2f}")
        print("클래스별 평균 |변화량|: " + ", ".join(f"{CLASS_NAMES[c]} {d[labels == c].mean():.2f}" for c in range(NUM_CLASSES)))
        print(f"alpha 범위 [{sp[1].min():.3f}, {sp[1].max():.3f}], beta 범위 [{sp[2].min():.3f}, {sp[2].max():.3f}]")
        ok &= finite and in_range and changed == int(sp[0].sum())
    print("\n[check] " + ("통과" if ok else "확인 필요"), flush=True)


if __name__ == "__main__":
    main()
