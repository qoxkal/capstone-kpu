"""학습이 끝난 v2 run의 마지막 체크포인트(last.pt, 4,200회)를 세 검증 데이터에서 다시 잰다. 재학습 없음.

  - val_select    : 공식 val(train과 같은 출처) 중 체크포인트 선택용 6,000장 (원래 val)
  - val_select_cs : 같은 6,000장에 HED 색 변화를 고정 시드로 한 번 입힌 것 (색 변화 val, 기본 sigma 0.20, bias 0)
  - ext_val       : 공식 test(출처가 다름)의 절반 3,587장 (make_split.py의 ext_split.json, 추가 val)
ext_test(나머지 절반)는 읽지 않는다. 이미지 캐시도 ext_val 번호만으로 만든다.
결과는 run.json을 고치지 않고 --out 폴더에 run별 JSON, per_run.csv, logits/<run_id>.npz(앙상블용)로만 쓴다 (서버 /data/$USER/... 에 둘 것).
GPU 노드의 job 안에서만 실행한다 (master 노드 금지). 사용 예는 extval.sbatch.
"""
import argparse
import csv
import glob
import json
import os
import statistics
import sys
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "code"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from v2.augment import sample_stain  # noqa: E402
from v2.config import load_protocol  # noqa: E402
from v2.data import EvalImages, ImageStore, build_cache  # noqa: E402
from v2.ids import read_json, sha256_file, sha256_json  # noqa: E402
from v2.manifests import V2Manifests  # noqa: E402
from v2.ids import CLASS_NAMES, TUM, rare_class  # noqa: E402
from v2.metrics import compute_metrics  # noqa: E402
from v2.model import build_model  # noqa: E402
from v2.train import predict, to_input  # noqa: E402

sys.path.insert(0, HERE)
from gray import GrayView  # noqa: E402

PROTOCOL_FILES = {"P2": "configs/protocol_p2.json", "P2-cos": "configs/protocol_p2_cos.json",
                  "P2-cos-sj-light": "configs/protocol_p2_cos_sj_light.json",
                  "P2-cos-sj-strong": "configs/protocol_p2_cos_sj_strong.json",
                  "P2-sj-strong": "configs/protocol_p2_sj_strong.json"}
KEYS = ["tum_f1", "tum_recall", "tum_precision", "non_tum_macro_f1", "non_tum_recall", "macro_f1", "balanced_acc", "acc",
        "rare_recall", "rare_f1", "rare_precision", "non_rare_macro_f1", "non_rare_recall"]


def get_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", required=True, help="run.json glob (예: 'results/bomin/*/*_r101_*/run.json')")
    p.add_argument("--manifests", default=os.path.join(REPO, "data_manifests", "pm224_v2_p11"))
    p.add_argument("--split", default=os.path.join(HERE, "ext_split.json"))
    p.add_argument("--pool-root", required=True)
    p.add_argument("--cache-root", required=True)
    p.add_argument("--artifacts-root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--cs-sigma", type=float, default=0.20, help="색 변화 val의 HED 배율 범위 (Tellez HED-strong 범위)")
    p.add_argument("--cs-bias", type=float, default=0.0)
    p.add_argument("--cs-seed", type=int, default=20261106, help="색 변화 val 고정 시드 (모든 run에 같은 변화)")
    p.add_argument("--gray", action="store_true",
                   help="ext_val을 흑백으로 바꾼 ext_val_gray도 잰다 (색 단서 확인용, 학습·선택에는 쓰지 않음)")
    return p.parse_args()


def non_tum_recall(met):
    """TUM을 뺀 8개 클래스 recall의 평균 (다른 클래스가 흔들리는지 보는 용도)."""
    return float(np.mean([r for c, r in enumerate(met["per_class_recall"]) if c != TUM]))


def rare_metrics(met, rc):
    """조건의 희소 클래스(rc) 기준 지표. TUM 조건이면 tum_* / non_tum_* 와 같은 값이다 (희소 클래스 돌리기 비교용)."""
    others = [c for c in range(len(met["per_class_recall"])) if c != rc]
    return dict(rare_recall=float(met["per_class_recall"][rc]), rare_f1=float(met["per_class_f1"][rc]),
                rare_precision=float(met["per_class_precision"][rc]),
                non_rare_macro_f1=float(np.mean([met["per_class_f1"][c] for c in others])),
                non_rare_recall=float(np.mean([met["per_class_recall"][c] for c in others])))


@torch.no_grad()
def predict_shifted(model, ev, params, mean, std, device, amp, bs):
    """predict와 같되 배치마다 고정된 stain 파라미터(이미지 순서대로)를 입힌다."""
    on, al, be = params
    model.eval()
    out, i = [], 0
    for xb in ev.batches(bs):
        j = i + len(xb)
        x = to_input(xb, mean, std, device, (on[i:j], al[i:j], be[i:j]))
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
            out.append(model.effective_logits(model.head(model.features(x))).double().cpu())
        i = j
    assert i == len(on)
    return torch.cat(out).numpy()


def main():
    a = get_args()
    paths = sorted({p for g in a.runs for p in glob.glob(g)})
    m = V2Manifests(a.manifests)
    sp = read_json(a.split)
    if sp["data_version"] != m.data_version or sp["test_eval_hash"] != m.eval_hash("test"):
        raise SystemExit("ext_split.json이 지금 manifest와 다릅니다")
    if sha256_json(sp["ext_val"]) != sp["ext_val_hash"] or set(sp["ext_val"]) & set(sp["ext_test"]):
        raise SystemExit("ext_split.json 손상 또는 val/test 겹침")
    allowed = set(sp["ext_val"])
    ext_ids = [i for i in m.eval_ids("test") if m.by_id[i]["source_index"] in allowed]
    assert len(ext_ids) == len(allowed)
    sets = {"val_select": EvalImages(m, m.eval_ids("val", "val_select")), "ext_val": EvalImages(m, ext_ids)}
    store = ImageStore(m, a.pool_root)
    shape = m.meta["image_shape"]
    for ev in sets.values():
        arr, _ = build_cache(store, ev.ids, a.cache_root, shape)
        ev.attach(arr)
    cs_params = sample_stain(np.random.default_rng(a.cs_seed), len(sets["val_select"].ids), a.cs_sigma, a.cs_bias, 1.0)
    cs_info = dict(sigma=a.cs_sigma, bias=a.cs_bias, seed=a.cs_seed, p=1.0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for path in paths:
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
        rc = rare_class(rec["cond"])
        out = dict(run_id=rec["run_id"], method=rec["method"], protocol_id=pid, treatment=rec["treatment"]["label"],
                   seed=rec["seed"],
                   cond=rec["cond"], rare_class=CLASS_NAMES[rc],
                   checkpoint="last", checkpoint_update=ck.get("update"), ext_val_hash=sp["ext_val_hash"],
                   color_shift_val=cs_info)
        evals = [("val_select", sets["val_select"], None), ("val_select_cs", sets["val_select"], cs_params),
                 ("ext_val", sets["ext_val"], None)]
        if a.gray:
            evals.append(("ext_val_gray", GrayView(sets["ext_val"]), None))
        zs = {}
        for name, ev, shift in evals:
            bs = int(protocol["eval_batch_size"])
            z = (predict(model, ev, mean, std, device, amp, bs) if shift is None
                 else predict_shifted(model, ev, shift, mean, std, device, amp, bs))
            met = compute_metrics(z, ev.labels, sample_ids=ev.ids)
            zs[name], zs[name + "__labels"] = z.astype(np.float32), np.asarray(ev.labels, dtype=np.int16)
            met = dict(met, non_tum_recall=non_tum_recall(met), **rare_metrics(met, rc))
            out[name] = {k: float(met[k]) for k in KEYS}
            rows.append(dict(run_id=rec["run_id"], method=rec["method"], protocol=pid, seed=rec["seed"], cond=rec["cond"],
                             rare_class=CLASS_NAMES[rc], split=name, **out[name]))
        with open(os.path.join(a.out, rec["run_id"] + ".json"), "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)
        # 앙상블용 유효 logit (서버 --out 폴더에만 둠. *.npz는 저장소에 올리지 않는다)
        os.makedirs(os.path.join(a.out, "logits"), exist_ok=True)
        np.savez_compressed(os.path.join(a.out, "logits", rec["run_id"] + ".npz"), **zs)
        print(f"[ok] {rec['run_id']}: TUM F1 val_select {out['val_select']['tum_f1']:.4f} | "
              f"val_select_cs {out['val_select_cs']['tum_f1']:.4f} | ext_val {out['ext_val']['tum_f1']:.4f}", flush=True)
    with open(os.path.join(a.out, "per_run.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["run_id", "method", "protocol", "seed", "cond", "rare_class", "split"] + KEYS)
        w.writeheader()
        w.writerows(rows)
    g = defaultdict(list)
    for r in rows:
        g[(r["method"], r["protocol"], r["split"], r["cond"])].append(r)
    print("\n=== 요약 (last@4200, 시드 평균 ± 표준편차, %) ===")
    print("method   protocol          split          cond       n  TUM F1       TUM recall   TUM prec.    macroF1      "
          "non-TUM macroF1  희소 recall  희소 외 F1")
    for k in sorted(g):
        v = g[k]

        def ms(key):
            x = [r[key] * 100 for r in v]
            return f"{statistics.mean(x):6.2f}±{(statistics.stdev(x) if len(x) > 1 else 0):4.2f}"
        print(f"{k[0]:<8} {k[1]:<17} {k[2]:<14} {k[3]:<10} {len(v):2d}  {ms('tum_f1')}  {ms('tum_recall')}  {ms('tum_precision')}  "
              f"{ms('macro_f1')}  {ms('non_tum_macro_f1')}  {ms('rare_recall')}  {ms('non_rare_macro_f1')}")


if __name__ == "__main__":
    main()
