"""stain jitter 변형 예시 그림: 클래스마다 학습 사진 몇 장을 [원본 | 약한 변화 | 강한 변화]로 나란히 붙인다.
한 줄 = 원본 | 약한-고정방향 4 | 약한-무작위 4 | 강한-고정방향 4 | 강한-무작위 4 (무작위는 학습과 같은 sample_stain, p=1).

육안 확인은 변형이 깨지지 않았는지(색 뒤집힘, 포화, 줄무늬 등) 점검하는 용도이며, 의료적 라벨 보존을 증명하지 않는다.
강도는 추측해서 정하지 않는다: --weak / --strong에 "sigma,bias" 형식으로 직접 넣는다 (논문 정리 후 결정한 값).
변형은 이미지 하나에 성분별 극단값(alpha=1±sigma, beta=±bias)을 몇 가지 조합으로 보여 준다 (무작위 한 번보다 범위가 잘 보임).

GPU 노드(srun/sbatch) 안에서 실행 (master 노드 금지). 사용 예:
  python code/bomin/stain/make_examples.py --pool-root /local_datasets/$USER/pathmnist224_TUM_seed11 \
      --out /data/$USER/stain_examples --weak <sigma,bias> --strong <sigma,bias> --per-class 3
  (강도 값은 Tellez 논문 정리 후 정한다. 정하기 전 시험용으로만 임의 값을 넣고, 그 값은 결과에 쓰지 않는다.)
출력: <out>/<클래스>.png (클래스마다 한 장), <out>/config.json
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "code"))

from v2.augment import sample_stain, stain_jitter_np  # noqa: E402
from v2.data import ImageStore  # noqa: E402
from v2.ids import CLASS_NAMES, NUM_CLASSES  # noqa: E402
from v2.manifests import V2Manifests  # noqa: E402

# 성분(H, E, D)별 방향 조합: 헤마톡실린↑에오신↓, 헤마톡실린↓에오신↑, 둘 다↑, 둘 다↓
DIRECTIONS = [(+1, -1, 0), (-1, +1, 0), (+1, +1, 0), (-1, -1, 0)]


def pair(s):
    a, b = (float(v) for v in s.split(","))
    return a, b


def variants(rgb01, sigma, bias, gen, n_random=4):
    out = []
    for d in DIRECTIONS:
        d = np.asarray(d, dtype=np.float64)
        out.append(stain_jitter_np(rgb01, 1.0 + sigma * d, bias * d))
    _, alpha, beta = sample_stain(gen, n_random, sigma, bias, 1.0)  # 학습과 같은 무작위 추출 (H·E·D 모두)
    for i in range(n_random):
        out.append(stain_jitter_np(rgb01, alpha[i], beta[i]))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--manifests", default=os.path.join(REPO, "data_manifests", "pm224_v2_p11"))
    p.add_argument("--pool-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--weak", type=pair, required=True, help='"sigma,bias"')
    p.add_argument("--strong", type=pair, required=True, help='"sigma,bias"')
    p.add_argument("--per-class", type=int, default=3)
    p.add_argument("--seed", type=int, default=0, help="예시로 고를 학습 사진 선택용")
    a = p.parse_args()

    m = V2Manifests(a.manifests)
    store = ImageStore(m, a.pool_root)
    rows = m.legacy["rows"]["train"]
    rng = np.random.default_rng(a.seed)
    jit = np.random.default_rng(a.seed + 1)
    os.makedirs(a.out, exist_ok=True)
    picked = {}
    for c in range(NUM_CLASSES):
        idx = sorted(r["source_index"] for r in rows if r["class_id"] == c)
        chosen = sorted(rng.choice(idx, size=a.per_class, replace=False).tolist())
        picked[CLASS_NAMES[c]] = chosen
        lines = []
        for si in chosen:
            _, path, _ = store.entry(f"{m.data_version}:train:{si}")
            rgb = np.asarray(Image.open(path).convert("RGB"), dtype=np.float64) / 255.0
            tiles = [rgb] + variants(rgb, *a.weak, jit) + variants(rgb, *a.strong, jit)
            gap = np.ones((rgb.shape[0], 6, 3))
            row = []
            for i, t in enumerate(tiles):
                row.append(t)
                if i in (0, 4, 8, 12):  # 묶음 사이에 굵은 간격
                    row.append(gap)
                    row.append(gap)
                row.append(gap)
            lines.append(np.concatenate(row[:-1], axis=1))
            lines.append(np.ones((6, lines[-1].shape[1], 3)))
        grid = np.concatenate(lines[:-1], axis=0)
        Image.fromarray((grid * 255).round().astype(np.uint8)).save(os.path.join(a.out, f"{c:02d}_{CLASS_NAMES[c]}.png"))
        print(f"[stain] {CLASS_NAMES[c]}: {len(chosen)}장", flush=True)
    with open(os.path.join(a.out, "config.json"), "w", encoding="utf-8") as f:
        json.dump(dict(weak=dict(sigma=a.weak[0], bias=a.weak[1]), strong=dict(sigma=a.strong[0], bias=a.strong[1]),
                       directions_HED=DIRECTIONS, layout="원본 | 약한-고정 4 | 약한-무작위 4 | 강한-고정 4 | 강한-무작위 4 (고정 방향 순서는 directions_HED)",
                       picked_train_source_index=picked, seed=a.seed), f, ensure_ascii=False, indent=1)
    print(f"[stain] 끝: {a.out}", flush=True)


if __name__ == "__main__":
    main()
