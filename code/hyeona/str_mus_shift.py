"""색 단서 확인: 학습이 끝난 모델에 약한 색 변화(HED stain, σ를 조금씩 키움)를 입힌 ext_val을 다시 평가한다. 재학습 없음.

STR↔MUS 오류가 색 변화에 더 민감하게 늘어나면 "모델이 색에 기대고 있다"는 단서가 되고, 다른 클래스와 비슷하게만 변하면 약해진다.
모든 ext_val 사진에 같은 방식으로 색 변화를 입히고(시드 고정), STR·MUS의 recall과 서로로 틀리는 비율을 σ마다 센다.
나머지 7개 클래스의 평균 recall은 비교용(대조군)이다. ext_test는 읽지 않는다. GPU 노드의 job 안에서만 실행한다.

출력(--out 폴더, 작은 JSON): shift_<run_id>.json (run마다), shift_summary.json (방법·희소 클래스·σ별 시드 평균). 사용 예는 str_mus_shift.sbatch.
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(REPO, "code"))

import numpy as np  # noqa: E402

NAMES = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]
STR, MUS = NAMES.index("STR"), NAMES.index("MUS")
PROTOCOL_FILES = {"P2": "configs/protocol_p2.json", "P2-cos": "configs/protocol_p2_cos.json",
                  "P2-cos-sj-light": "configs/protocol_p2_cos_sj_light.json",
                  "P2-cos-sj-strong": "configs/protocol_p2_cos_sj_strong.json",
                  "P2-sj-strong": "configs/protocol_p2_sj_strong.json"}


def shift_stats(logits, labels):
    """로짓과 정답에서 STR·MUS 중심의 숫자를 뽑는다 (모두 0~1)."""
    z, y = np.asarray(logits), np.asarray(labels)
    p = z.argmax(1)
    recall = [float((p[y == c] == c).mean()) for c in range(len(NAMES))]
    s, m = y == STR, y == MUS
    others = [c for c in range(len(NAMES)) if c not in (STR, MUS)]
    return dict(str_recall=recall[STR], mus_recall=recall[MUS],
                str_to_mus=float((p[s] == MUS).mean()), mus_to_str=float((p[m] == STR).mean()),
                other_recall=float(np.mean([recall[c] for c in others])), per_class_recall=recall)


def summarize(rows):
    """run별 결과 목록 → (방법, 희소 클래스, σ)별 시드 평균. 오류 증가는 σ=0 대비 %p로도 적는다."""
    g = defaultdict(list)
    for r in rows:
        for sg, st in r["by_sigma"].items():
            g[(r["method"], r["protocol"], r["rare_class"], float(sg))].append(st)
    out = []
    for (method, protocol, rare, sg), v in sorted(g.items()):
        e = dict(method=method, protocol=protocol, rare_class=rare, sigma=sg, n_runs=len(v))
        for k in ("str_recall", "mus_recall", "str_to_mus", "mus_to_str", "other_recall"):
            e[k] = round(float(np.mean([x[k] for x in v])), 4)
        out.append(e)
    base = {(e["method"], e["protocol"], e["rare_class"]): e for e in out if e["sigma"] == 0.0}
    for e in out:
        b = base.get((e["method"], e["protocol"], e["rare_class"]))
        if b:
            for k in ("str_recall", "mus_recall", "str_to_mus", "mus_to_str", "other_recall"):
                e["d_" + k] = round(e[k] - b[k], 4)
    return out


def get_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="*", required=True, help="run.json glob")
    p.add_argument("--manifests", default=os.path.join(REPO, "data_manifests", "pm224_v2_p11"))
    p.add_argument("--split", default=os.path.join(REPO, "code", "bomin", "ext_val", "ext_split.json"))
    p.add_argument("--pool-root", required=True)
    p.add_argument("--cache-root", required=True)
    p.add_argument("--artifacts-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--sigmas", type=float, nargs="+", default=[0.05, 0.10, 0.20], help="HED 배율 범위 (0은 항상 포함)")
    p.add_argument("--shift-seeds", type=int, nargs="+", default=[20261116, 20261117], help="색 변화 고정 시드 (모든 run에 같은 변화)")
    return p.parse_args()


def main():
    a = get_args()
    import torch
    from v2.augment import sample_stain
    from v2.config import load_protocol
    from v2.data import EvalImages, ImageStore, build_cache
    from v2.ids import CLASS_NAMES, rare_class, read_json, sha256_file, sha256_json
    from v2.manifests import V2Manifests
    from v2.model import build_model
    from v2.train import predict, to_input

    assert list(CLASS_NAMES) == NAMES
    m = V2Manifests(a.manifests)
    sp = read_json(a.split)
    if sp["data_version"] != m.data_version or sp["test_eval_hash"] != m.eval_hash("test"):
        raise SystemExit("ext_split.json이 지금 manifest와 다릅니다")
    if sha256_json(sp["ext_val"]) != sp["ext_val_hash"] or set(sp["ext_val"]) & set(sp["ext_test"]):
        raise SystemExit("ext_split.json 손상 또는 val/test 겹침")
    allowed = set(sp["ext_val"])
    ext_ids = [i for i in m.eval_ids("test") if m.by_id[i]["source_index"] in allowed]  # ext_test는 읽지 않는다
    assert len(ext_ids) == len(allowed)
    ev = EvalImages(m, ext_ids)
    arr, _ = build_cache(ImageStore(m, a.pool_root), ev.ids, a.cache_root, m.meta["image_shape"])
    ev.attach(arr)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(a.out, exist_ok=True)
    n = len(ev.ids)
    shifts = {(sg, sd): sample_stain(np.random.default_rng(sd), n, sg, 0.0, 1.0) for sg in a.sigmas for sd in a.shift_seeds}

    @torch.no_grad()
    def predict_shifted(model, params, mean, std, amp, bs):
        on, al, be = params
        model.eval()
        out, i = [], 0
        for xb in ev.batches(bs):
            j = i + len(xb)
            x = to_input(xb, mean, std, device, (on[i:j], al[i:j], be[i:j]))
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
                out.append(model.effective_logits(model.head(model.features(x))).double().cpu())
            i = j
        assert i == n
        return torch.cat(out).numpy()

    rows = []
    for path in sorted({p for g in a.runs for p in glob.glob(g)}):
        rec = read_json(path)
        if rec.get("schema") != 2 or rec.get("status") not in ("trained", "evaluated"):
            print(f"[skip] {path}: status {rec.get('status')}", flush=True)
            continue
        d = rec["data"]
        if (m.data_version, m.pool_hash, m.val_roles_hash) != (d["data_version"], d["pool_manifest_hash"], d["val_roles_hash"]):
            raise SystemExit(f"{path}: manifest가 학습 때와 다름")
        pid = rec["protocol"]["protocol_id"]
        protocol, phash = load_protocol(os.path.join(REPO, PROTOCOL_FILES[pid]))
        if phash != rec["protocol"]["protocol_hash"]:
            raise SystemExit(f"{path}: protocol 파일이 학습 때와 다름")
        ck_path = os.path.join(a.artifacts_root, rec["run_id"], "last.pt")
        if sha256_file(ck_path) != rec["artifacts"]["private"]["last.pt"]:
            raise SystemExit(f"{ck_path}: 해시가 run.json과 다름")
        model, _ = build_model(dict(protocol, model=dict(protocol["model"], pretrained=None)), rec["seed"])
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        if ck["run_uid"] != rec["run_uid"]:
            raise SystemExit(f"{ck_path}: 다른 run의 체크포인트")
        model.load_state_dict(ck["model"])
        model.to(device)
        amp = device.type == "cuda" and protocol["amp"]["cuda"] == "fp16_gradscaler"
        mean = torch.tensor(protocol["input"]["mean"], device=device).view(1, 3, 1, 1)
        std = torch.tensor(protocol["input"]["std"], device=device).view(1, 3, 1, 1)
        bs = int(protocol["eval_batch_size"])
        by = {"0.0": shift_stats(predict(model, ev, mean, std, device, amp, bs), ev.labels)}
        for sg in a.sigmas:
            sts = [shift_stats(predict_shifted(model, shifts[(sg, sd)], mean, std, amp, bs), ev.labels) for sd in a.shift_seeds]
            by[str(float(sg))] = {k: (float(np.mean([s[k] for s in sts])) if k != "per_class_recall"
                                      else [float(v) for v in np.mean([s[k] for s in sts], axis=0)]) for k in sts[0]}
        row = dict(run_id=rec["run_id"], method=rec["method"], protocol=pid, seed=rec["seed"], cond=rec["cond"],
                   rare_class=CLASS_NAMES[rare_class(rec["cond"])], split="ext_val", shift_seeds=a.shift_seeds, by_sigma=by)
        rows.append(row)
        with open(os.path.join(a.out, f"shift_{rec['run_id']}.json"), "w", encoding="utf-8") as f:
            json.dump(row, f)
        print(f"[ok] {rec['run_id']}: STR recall " + " ".join(f"σ{k}={v['str_recall']:.3f}" for k, v in by.items()), flush=True)
    summ = summarize(rows)
    with open(os.path.join(a.out, "shift_summary.json"), "w", encoding="utf-8") as f:
        json.dump(dict(split="ext_val", sigmas=[0.0] + list(a.sigmas), rows=summ), f, ensure_ascii=False, indent=1)
    print("\n방법 · 희소 · σ | STR recall | MUS recall | STR→MUS | MUS→STR | 나머지 7개 recall (시드 평균, σ=0 대비 변화)")
    for e in summ:
        print(f"{e['method']}:{e['protocol']} {e['rare_class']} σ={e['sigma']:.2f} n={e['n_runs']} | "
              f"{e['str_recall']:.3f} ({e.get('d_str_recall', 0):+.3f}) | {e['mus_recall']:.3f} ({e.get('d_mus_recall', 0):+.3f}) | "
              f"{e['str_to_mus']:.3f} ({e.get('d_str_to_mus', 0):+.3f}) | {e['mus_to_str']:.3f} ({e.get('d_mus_to_str', 0):+.3f}) | "
              f"{e['other_recall']:.3f} ({e.get('d_other_recall', 0):+.3f})")


if __name__ == "__main__":
    main()
