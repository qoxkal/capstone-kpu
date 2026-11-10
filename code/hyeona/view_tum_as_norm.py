"""추가 val(ext_val)에서 정답이 TUM인데 NORM으로 예측된 사진을 직접 보기 위한 그림을 만든다. 새 학습 없음.

저장된 logit(eval_extval.py의 <logits>/<run_id>.npz, 'ext_val' 키)로 run마다 예측을 구하고,
TUM 사진마다 base 그룹과 strong 그룹에서 "NORM으로 예측한 run 수"를 센다. 그림은 이 기준으로 묶는다.
  consistent   : base와 strong 모두 run의 --frac(기본 0.8) 이상이 NORM으로 예측 (jitter와 상관없이 계속 틀리는 사진)
  strong_fixes : base는 --frac 이상 NORM으로 예측, strong은 (1-frac) 이하만 NORM으로 예측 (jitter로 맞게 된 사진)
  strong_breaks: 위의 반대 (jitter 때문에 틀리게 된 사진)
  ref_tum_ok   : 모든 run이 TUM으로 맞힌 TUM 사진 (비교용)
  ref_norm_ok  : 모든 run이 NORM으로 맞힌 NORM 사진 (비교용)
각 묶음에서 --n장을 고정 시드로 무작위 추출한 그림을 만들고, consistent는 NORM 확률이 가장 높은 순 그림도 만든다
(골라 보이는 것을 피하려면 무작위 그림을 먼저 본다). 묶음별 전체 목록과 장수는 CSV에 남긴다.
이미지는 eval_extval.py와 같은 방법(ext_split.json의 ext_val, 같은 순서)으로 읽고, logit의 라벨과 순서가 같은지 확인한다.
최종 test의 나머지 절반(ext_test)은 읽지 않는다. 그림은 서버 --out에만 두고 저장소/대시보드에 올리지 않는다.
GPU 불필요하지만 master 노드에서 돌리지 않는다 (srun/sbatch로 받은 노드에서).
사용 예는 view_tum_as_norm.sbatch.
"""
import argparse
import csv
import fnmatch
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "code"))
sys.path.insert(0, os.path.join(REPO, "code", "bomin", "ext_val"))

from v2.ids import NORM, TUM  # noqa: E402


def members(runs, pats):
    return sorted({r for r in runs for p in pats if fnmatch.fnmatch(r, p)})


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def categorize(labels, pred_base, pred_strong, frac):
    """pred_*: (run 수, 사진 수) 예측 클래스. 반환: 묶음 이름 -> 사진 위치 배열."""
    nb, ns = pred_base.shape[0], pred_strong.shape[0]
    tum = labels == TUM
    norm_b = (pred_base == NORM).mean(0)
    norm_s = (pred_strong == NORM).mean(0)
    hi = lambda v: v >= frac - 1e-9
    lo = lambda v: v <= (1 - frac) + 1e-9
    cats = {
        "consistent": tum & hi(norm_b) & hi(norm_s),
        "strong_fixes": tum & hi(norm_b) & lo(norm_s),
        "strong_breaks": tum & lo(norm_b) & hi(norm_s),
        "ref_tum_ok": tum & (pred_base == TUM).all(0) & (pred_strong == TUM).all(0),
        "ref_norm_ok": (labels == NORM) & (pred_base == NORM).all(0) & (pred_strong == NORM).all(0),
    }
    return {k: np.flatnonzero(v) for k, v in cats.items()}, norm_b, norm_s


def make_grid(images, idx, cols, tile, labels_text):
    from PIL import Image, ImageDraw
    rows = (len(idx) + cols - 1) // cols
    canvas = Image.new("RGB", (cols * tile, max(rows, 1) * tile), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    for j, i in enumerate(idx):
        im = Image.fromarray(np.asarray(images[int(i)], dtype=np.uint8))
        if tile != im.size[0]:
            im = im.resize((tile, tile))
        x, y = (j % cols) * tile, (j // cols) * tile
        canvas.paste(im, (x, y))
        t = labels_text[j]
        d.rectangle([x, y, x + 8 * len(t) + 4, y + 12], fill=(0, 0, 0))
        d.text((x + 2, y + 1), t, fill=(255, 255, 255))
    return canvas


def load_ext_val(a):
    """eval_extval.py와 같은 방법으로 ext_val 이미지(캐시)와 라벨, 이미지 ID를 읽는다."""
    from v2.data import EvalImages, ImageStore, build_cache
    from v2.ids import read_json, sha256_json
    from v2.manifests import V2Manifests
    m = V2Manifests(a.manifests)
    sp = read_json(a.split)
    if sp["data_version"] != m.data_version or sp["test_eval_hash"] != m.eval_hash("test"):
        raise SystemExit("ext_split.json이 지금 manifest와 다릅니다")
    if sha256_json(sp["ext_val"]) != sp["ext_val_hash"] or set(sp["ext_val"]) & set(sp["ext_test"]):
        raise SystemExit("ext_split.json 손상 또는 val/test 겹침")
    allowed = set(sp["ext_val"])
    ext_ids = [i for i in m.eval_ids("test") if m.by_id[i]["source_index"] in allowed]
    assert len(ext_ids) == len(allowed)
    ev = EvalImages(m, ext_ids)
    store = ImageStore(m, a.pool_root)
    arr, _ = build_cache(store, ev.ids, a.cache_root, m.meta["image_shape"])
    return arr, ev.labels, ev.ids


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--logits", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--base", required=True, help='base 그룹 run_id 패턴(쉼표로 여러 개), 예: "wce_*_P2-cos_*,cb_*_P2-cos_*"')
    p.add_argument("--strong", required=True)
    p.add_argument("--manifests", default=os.path.join(REPO, "data_manifests", "pm224_v2_p11"))
    p.add_argument("--split", default=os.path.join(REPO, "code", "bomin", "ext_val", "ext_split.json"))
    p.add_argument("--pool-root", required=True)
    p.add_argument("--cache-root", required=True)
    p.add_argument("--frac", type=float, default=0.8)
    p.add_argument("--n", type=int, default=24)
    p.add_argument("--cols", type=int, default=6)
    p.add_argument("--tile", type=int, default=224)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()

    runs = sorted(f[:-4] for f in os.listdir(a.logits) if f.endswith(".npz"))
    mb, ms = members(runs, a.base.split(",")), members(runs, a.strong.split(","))
    if len(mb) < 2 or len(ms) < 2:
        raise SystemExit(f"run이 부족합니다 base {len(mb)}개, strong {len(ms)}개")
    print(f"base run {len(mb)}개, strong run {len(ms)}개", flush=True)
    images, labels, ids = load_ext_val(a)
    logit, prob_b, prob_s, preds = {}, [], [], {}
    for g, ml in (("base", mb), ("strong", ms)):
        pr = []
        for r in ml:
            d = np.load(os.path.join(a.logits, r + ".npz"))
            if not np.array_equal(d["ext_val__labels"], labels):
                raise SystemExit(f"{r}: logit의 ext_val 라벨이 지금 읽은 이미지 순서와 다릅니다")
            pr.append(softmax(d["ext_val"].astype(np.float64)))
        preds[g] = np.stack([x.argmax(1) for x in pr])
        logit[g] = np.mean(pr, axis=0)
    cats, norm_b, norm_s = categorize(labels, preds["base"], preds["strong"], a.frac)
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    rows = []
    for name, idx in cats.items():
        print(f"{name}: {len(idx)}장", flush=True)
        for i in idx:
            rows.append(dict(group=name, ext_val_pos=int(i), image_id=ids[int(i)], true_class=int(labels[i]),
                             base_runs_pred_norm=int(round(norm_b[i] * len(mb))), strong_runs_pred_norm=int(round(norm_s[i] * len(ms))),
                             base_mean_p_tum=float(logit["base"][i, TUM]), strong_mean_p_tum=float(logit["strong"][i, TUM]),
                             base_mean_p_norm=float(logit["base"][i, NORM]), strong_mean_p_norm=float(logit["strong"][i, NORM])))
        if len(idx) == 0:
            continue
        pick = np.sort(rng.choice(idx, size=min(a.n, len(idx)), replace=False))
        txt = [f"#{int(i)} N{norm_b[i]*len(mb):.0f}/{norm_s[i]*len(ms):.0f}" for i in pick]
        make_grid(images, pick, a.cols, a.tile, txt).save(os.path.join(a.out, f"{name}_random.png"))
        if name == "consistent":
            score = logit["base"][idx, NORM] + logit["strong"][idx, NORM]
            top = idx[np.argsort(-score)[:a.n]]
            txt = [f"#{int(i)} N{norm_b[i]*len(mb):.0f}/{norm_s[i]*len(ms):.0f}" for i in top]
            make_grid(images, top, a.cols, a.tile, txt).save(os.path.join(a.out, "consistent_most_confident.png"))
    with open(os.path.join(a.out, "tum_norm_images.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["group"])
        w.writeheader()
        w.writerows(rows)
    print(f"저장: {a.out}/ *_random.png, consistent_most_confident.png, tum_norm_images.csv", flush=True)
    print("그림 글자 '#번호 Nb/s' = ext_val 순서 번호, NORM으로 예측한 run 수(base/strong)", flush=True)


if __name__ == "__main__":
    main()
