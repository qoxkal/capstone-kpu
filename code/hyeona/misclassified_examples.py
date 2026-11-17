"""헷갈린 사진 미리보기: 희소 클래스 모델이 실제로 틀린 ext_val 사진을 몇 장 뽑아 작은 썸네일로 저장한다. 재학습 없음.

무엇을: 조건 T_0050(클래스 T를 50장만 학습한 모델)이 T 사진을 클래스 P로 예측한 사진을 (T -> P) 쌍마다 n장 뽑는다.
        시드 11·22·33 모두 P로 틀린 사진만 후보로 한다(우연히 틀린 사진이 아니라 꾸준히 헷갈리는 사진).
        후보 중 고르는 것은 고정 시드 무작위이고, 모델이 가장 크게 틀린 것 등을 골라 보여 주지 않는다.
평가 자료: ext_val(공식 test의 절반, 탐색용)만 쓴다. ext_test는 읽지 않는다 (ext_split.json의 ext_val 목록에 없는 사진은 쓰지 않음).
입력: eval_extval.py가 남긴 <logits-root>/<방법>_<프로토콜>/logits/<run_id>.npz (키 ext_val, ext_val__labels).
출력(--out): <방법>_<프로토콜>/<T>_as_<P>_<k>.jpg 와 examples.csv (사진 번호 source_index, 몇 개 시드에서 틀렸는지, 후보 수).
기준 사진(--refs N): 클래스마다 "원래 이렇게 생겼다"를 보여 주는 사진을 ext_val에서 고정 시드 무작위로 N장 뽑는다.
        모델 예측과 무관하다(맞힌 사진만 고르는 등의 선택을 하지 않음). refs/<클래스>_<k>.jpg 와 refs.csv. --refs-only면 logits 없이 이것만 만든다.
GPU 노드에서 sbatch로 돌린다 (code/hyeona/misclassified_examples.sbatch). master 노드에서는 돌리지 않는다.
"""
import argparse
import csv
import glob
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
CLASS_NAMES = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]
# 라벨: A(기본), CM_x1·CMO_x1처럼 <이름>_x<k> 꼴. 라벨 뒤 첫 "_" 다음이 프로토콜(P2...)이다.
RUN_RE = re.compile(r"^(?P<method>.+?)_(?P<cond>[a-z]+_0050)_s(?P<seed>\d+)_r101_(?P<label>A|[A-Za-z0-9]+_x\d+)_(?P<protocol>P2.+)_[0-9a-f]{10}$")


def select_examples(labels, preds_by_seed, true_c, pred_c, n, rng, min_seeds=None):
    """true_c 사진 중 모든 시드(또는 min_seeds개 이상)가 pred_c로 예측한 사진의 위치를 n개 고른다.
    돌려주는 것: (고른 위치 목록, 후보 수, 시드별 틀린 개수 목록). 고르는 방식은 rng 무작위뿐이다."""
    labels = np.asarray(labels)
    seeds = sorted(preds_by_seed)
    wrong = np.stack([np.asarray(preds_by_seed[s]) == pred_c for s in seeds], 0)   # (시드, N)
    k = len(seeds) if min_seeds is None else min_seeds
    cand = np.flatnonzero((labels == true_c) & (wrong.sum(0) >= k))
    pick = rng.permutation(cand)[:n] if len(cand) else cand
    return sorted(int(i) for i in pick), int(len(cand)), [int(wrong[:, i].sum()) for i in sorted(int(i) for i in pick)]


def load_logits(root, method, protocol, cond, label="A"):
    """방법·프로토콜·조건(·run 라벨)의 시드별 ext_val 점수와 라벨을 읽는다. label 기본 A(일반), CutMix는 CM_x1·CMO_x1."""
    out, labels = {}, None
    for p in sorted(glob.glob(os.path.join(root, f"{method}_{protocol}", "logits", f"{method}_{cond}_s*_r101_{label}_{protocol}_*.npz"))):
        m = RUN_RE.match(os.path.basename(p)[:-4])
        if not m or m["method"] != method or m["protocol"] != protocol or m["cond"] != cond or m["label"] != label:
            continue
        d = np.load(p)
        z, y = d["ext_val"], d["ext_val__labels"]
        if labels is not None and not np.array_equal(labels, y):
            raise SystemExit(f"{p}: 시드마다 ext_val 라벨 순서가 다릅니다")
        labels = y
        out[int(m["seed"])] = z.argmax(1)
    return out, labels


def select_refs(labels, cls, n, rng):
    """cls 클래스 사진 중 n장을 무작위로 고른다(모델 예측과 무관). 위치 목록을 돌려준다."""
    cand = np.flatnonzero(np.asarray(labels) == cls)
    return sorted(int(i) for i in rng.permutation(cand)[:n])


def get_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--logits-root", default=None, help="예: /data/$USER/rare_rotation_extval (--refs-only면 불필요)")
    p.add_argument("--refs", type=int, default=3, help="클래스마다 기준 사진 장수(0이면 안 만듦)")
    p.add_argument("--refs-only", action="store_true", help="기준 사진만 만든다")
    p.add_argument("--methods", nargs="+", default=["ce:P2-cos", "balanced_softmax:P2-cos"], help="방법:프로토콜[:run 라벨] (라벨 생략 시 A, 예: balanced_softmax:P2-cos-sj-strong:CMO_x1)")
    p.add_argument("--pairs", nargs="+", default=["STR:MUS", "MUS:STR", "TUM:NORM", "NORM:TUM", "LYM:DEB", "DEB:MUS"], help="진짜:예측")
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--size", type=int, default=112, help="썸네일 한 변(px)")
    p.add_argument("--seed", type=int, default=20261112, help="후보 중 고르는 고정 시드")
    p.add_argument("--manifests", default=os.path.join(REPO, "data_manifests", "pm224_v2_p11"))
    p.add_argument("--split", default=os.path.join(REPO, "code", "bomin", "ext_val", "ext_split.json"))
    p.add_argument("--pool-root", required=True)
    p.add_argument("--cache-root", required=True)
    p.add_argument("--out", required=True)
    return p.parse_args()


def main():
    a = get_args()
    sys.path.insert(0, os.path.join(REPO, "code"))
    from PIL import Image  # noqa: E402
    from v2.data import EvalImages, ImageStore, build_cache  # noqa: E402
    from v2.ids import read_json, sha256_json  # noqa: E402
    from v2.manifests import V2Manifests  # noqa: E402

    m = V2Manifests(a.manifests)
    sp = read_json(a.split)
    if sp["data_version"] != m.data_version or sp["test_eval_hash"] != m.eval_hash("test"):
        raise SystemExit("ext_split.json이 지금 manifest와 다릅니다")
    if sha256_json(sp["ext_val"]) != sp["ext_val_hash"] or set(sp["ext_val"]) & set(sp["ext_test"]):
        raise SystemExit("ext_split.json 손상 또는 val/test 겹침")
    allowed = set(sp["ext_val"])
    ext_ids = [i for i in m.eval_ids("test") if m.by_id[i]["source_index"] in allowed]
    assert len(ext_ids) == len(allowed)
    assert all(m.by_id[i]["source_index"] not in set(sp["ext_test"]) for i in ext_ids)   # ext_test 사진은 쓰지 않는다
    ev = EvalImages(m, ext_ids)
    store = ImageStore(m, a.pool_root)
    arr, _ = build_cache(store, ev.ids, a.cache_root, m.meta["image_shape"])
    ev.attach(arr)
    if not a.refs_only and not a.logits_root:
        raise SystemExit("--logits-root가 필요합니다 (기준 사진만 만들려면 --refs-only)")
    os.makedirs(a.out, exist_ok=True)

    def save_thumb(i, path):
        img = np.asarray(arr[i])
        if img.shape[0] == 3 and img.shape[-1] != 3:
            img = img.transpose(1, 2, 0)
        Image.fromarray(img).resize((a.size, a.size), Image.LANCZOS).save(path, quality=85)

    if a.refs > 0:
        os.makedirs(os.path.join(a.out, "refs"), exist_ok=True)
        ref_rows = []
        for c, name in enumerate(CLASS_NAMES):
            for k, i in enumerate(select_refs(ev.labels, c, a.refs, np.random.default_rng([a.seed, 1000 + c])), 1):
                save_thumb(i, os.path.join(a.out, "refs", f"{name}_{k}.jpg"))
                ref_rows.append(dict(cls=name, k=k, source_index=m.by_id[ev.ids[i]]["source_index"]))
        with open(os.path.join(a.out, "refs.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["cls", "k", "source_index"])
            w.writeheader()
            w.writerows(ref_rows)
        print(f"기준 사진 {len(ref_rows)}장 저장", flush=True)
    rows = []
    for mp in ([] if a.refs_only else a.methods):
        method, protocol, *lab = mp.split(":")
        label = lab[0] if lab else "A"
        tag = f"{method}_{protocol}" + ("" if label == "A" else f"_{label}")   # 라벨이 다르면 출력 폴더도 따로
        for pair in a.pairs:
            t, p_ = pair.split(":")
            tc, pc = CLASS_NAMES.index(t), CLASS_NAMES.index(p_)
            preds, labels = load_logits(a.logits_root, method, protocol, f"{t.lower()}_0050", label)
            if len(preds) < 3:
                print(f"[skip] {method} {protocol} {label} {pair}: 시드 {sorted(preds)}만 있음", flush=True)
                continue
            if not np.array_equal(labels, ev.labels):
                raise SystemExit("logits의 라벨 순서가 manifest의 ext_val 순서와 다릅니다")
            rng = np.random.default_rng([a.seed, tc, pc])
            idx, n_cand, wrong = select_examples(labels, preds, tc, pc, a.n, rng)
            d = os.path.join(a.out, tag)
            os.makedirs(d, exist_ok=True)
            for k, (i, w) in enumerate(zip(idx, wrong), 1):
                save_thumb(i, os.path.join(d, f"{t}_as_{p_}_{k}.jpg"))
                rows.append(dict(method=method, protocol=protocol, label=label, true=t, pred=p_, k=k, source_index=m.by_id[ev.ids[i]]["source_index"],
                                 seeds_wrong=w, n_seeds=len(preds), n_candidates=n_cand))
            print(f"{method} {protocol} {label} {t}->{p_}: 후보 {n_cand}장 중 {len(idx)}장 저장", flush=True)
    if not a.refs_only:
        with open(os.path.join(a.out, "examples.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["method", "protocol", "label", "true", "pred", "k", "source_index", "seeds_wrong", "n_seeds", "n_candidates"])
            w.writeheader()
            w.writerows(rows)
    print(f"저장: {a.out} ({len(rows)}장)")


if __name__ == "__main__":
    main()
