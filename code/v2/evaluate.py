"""고정된 선택 잠금(selection lock)을 확인한 뒤 지정한 checkpoint로 test를 평가하고 assessment를 추가한다.

    python code/v2/evaluate.py --run results/<owner>/<method>/<run_id>/run.json --checkpoint last --postprocess raw \
        --protocol configs/protocol_p2.json --manifests data_manifests/pm224_v2_p11 \
        --pool-root ... --cache-root ... --artifacts-root ... \
        --lock results/analysis/selection_lock_k_star.json --comparisons configs/comparisons_v2.json

- postprocess raw: 보정 없음 / la: val_cal에서 tau를 고른 logit adjustment (A에만) / ts: val_cal에서 T를 고른 temperature scaling
- 보정은 val_cal만 읽어 맞추고 test에는 고정값을 적용한다. test 라벨은 지표 계산에만 쓴다.
- 이 프로젝트는 test를 이미 여러 번 봤다. 이 게이트는 앞으로의 선택을 막는 장치이며 과거 관찰을 없애지 않는다.
"""
import argparse
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_CODE = os.path.dirname(_HERE)
if sys.path and os.path.abspath(sys.path[0]) == _HERE:
    sys.path[0] = _CODE
elif _CODE not in sys.path:
    sys.path.insert(0, _CODE)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from v2.calibrate import apply_fit, fit_logit_adjustment, fit_temperature  # noqa: E402
from v2.config import load_protocol  # noqa: E402
from v2.data import EvalImages, ImageStore, build_cache  # noqa: E402
from v2.ids import read_json, sha256_file  # noqa: E402
from v2.manifests import V2Manifests  # noqa: E402
from v2.metrics import compute_metrics  # noqa: E402
from v2.model import build_model  # noqa: E402
from v2.results import add_assessment, now, write_viz  # noqa: E402
from v2.train import predict  # noqa: E402


def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--checkpoint", required=True, choices=["best", "last"])
    p.add_argument("--postprocess", default="raw", choices=["raw", "la", "ts"])
    p.add_argument("--protocol", required=True)
    p.add_argument("--manifests", required=True)
    p.add_argument("--pool-root", required=True)
    p.add_argument("--cache-root", required=True)
    p.add_argument("--artifacts-root", required=True)
    p.add_argument("--lock", required=True, help="tools/select_v2.py가 만든 selection_lock.json")
    p.add_argument("--comparisons", required=True)
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--save-features", action="store_true", help="test 특징(512)을 비공개 npz에 함께 저장")
    return p.parse_args(argv)


def check_lock(lock, rec, registry):
    """확정 비교에 쓰는 프로토콜(P2)이면 그 프로토콜 해시가 잠금에 포함돼야 한다.
    확정 가족 밖 프로토콜(P2-cos 등)은 잠금 존재만 확인하고 assessment에 범위를 기록한다."""
    if lock.get("record_kind") != "selection_lock" or lock.get("status") != "locked":
        raise SystemExit("lock file is not a locked selection (status must be 'locked')")
    if rec["data"]["data_version"] != lock.get("data_version"):
        raise SystemExit("lock is for a different data_version")
    confirmatory = {c["protocol_id"] for c in registry["comparisons"]}
    if rec["protocol"]["protocol_id"] in confirmatory:
        if rec["protocol"]["protocol_hash"] not in lock.get("protocol_hashes", []):
            raise SystemExit("run protocol is not covered by this lock")
        return "confirmatory_protocol"
    return "outside_confirmatory_family"


def main(argv=None):
    a = get_args(argv)
    rec = read_json(a.run)
    if rec.get("schema") != 2 or rec["status"] not in ("trained", "evaluated"):
        raise SystemExit("evaluate needs a schema 2 run with status trained/evaluated")
    protocol, phash = load_protocol(a.protocol)
    if phash != rec["protocol"]["protocol_hash"]:
        raise SystemExit("protocol file differs from the one used for training")
    lock = read_json(a.lock)
    lock_scope = check_lock(lock, rec, read_json(a.comparisons))
    m = V2Manifests(a.manifests)
    d = rec["data"]
    if (m.data_version, m.pool_hash, m.val_roles_hash) != (d["data_version"], d["pool_manifest_hash"], d["val_roles_hash"]):
        raise SystemExit("manifests differ from those used for training")
    if m.eval_hash("test") != d["eval_manifest_hashes"]["test"] or m.eval_hash("val", "val_cal") != d["eval_manifest_hashes"]["val_cal"]:
        raise SystemExit("evaluation manifests changed since training")
    if a.postprocess == "la" and rec["treatment"]["label"] != "A":
        raise SystemExit("logit adjustment is defined for A (raw CE, k=1) only in v2")

    art = os.path.join(a.artifacts_root, rec["run_id"])
    ck_path = os.path.join(art, f"{a.checkpoint}.pt")
    if sha256_file(ck_path) != rec["artifacts"]["private"][f"{a.checkpoint}.pt"]:
        raise SystemExit(f"{ck_path} hash differs from run.json")
    device = torch.device("cuda" if (a.device == "auto" and torch.cuda.is_available()) or a.device == "cuda" else "cpu")
    amp = device.type == "cuda" and protocol["amp"]["cuda"] == "fp16_gradscaler"
    eval_protocol = dict(protocol, model=dict(protocol["model"], pretrained=None))  # 구조만 만들고 checkpoint를 덮어씀
    model, _ = build_model(eval_protocol, rec["seed"])
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    if ck["run_uid"] != rec["run_uid"]:
        raise SystemExit("checkpoint belongs to a different run")
    model.load_state_dict(ck["model"])
    model.to(device)
    shape = m.meta["image_shape"]
    store = ImageStore(m, a.pool_root)
    mean = torch.tensor(protocol["input"]["mean"], device=device).view(1, 3, 1, 1)
    std = torch.tensor(protocol["input"]["std"], device=device).view(1, 3, 1, 1)
    ebs = int(protocol["eval_batch_size"])

    fit = None
    if a.postprocess != "raw":
        cal = EvalImages(m, m.eval_ids("val", "val_cal"))
        arr, _ = build_cache(store, cal.ids, a.cache_root, shape)
        cal.attach(arr)
        zc = predict(model, cal, mean, std, device, amp, ebs)
        if a.postprocess == "la":
            sub = rec["data"]["subset_id"]
            sub = sorted(m.tum_orders)[0] if sub == "pool1000" else sub  # pool1000은 subset과 무관하게 같은 9,000장
            counts = m.class_counts_unique(m.train_ids(sub, rec["cond"]))
            fit = fit_logit_adjustment(zc, cal.labels, counts)
        else:
            fit = fit_temperature(zc, cal.labels)
        fit["val_cal_hash"] = rec["data"]["eval_manifest_hashes"]["val_cal"]
    test = EvalImages(m, m.eval_ids("test"))
    arr_t, _ = build_cache(store, test.ids, a.cache_root, shape)
    test.attach(arr_t)
    z, feat = predict(model, test, mean, std, device, amp, ebs, with_features=True)
    zp = apply_fit(z, fit)
    if a.postprocess == "ts" and not np.array_equal(zp.argmax(1), z.argmax(1)):
        raise SystemExit("temperature scaling changed an argmax (should be impossible for T>0)")
    metrics = compute_metrics(zp, test.labels, sample_ids=test.ids)
    name = f"eval_{a.checkpoint}_{a.postprocess}.npz"
    arrays = dict(effective_logits=z.astype(np.float32), postprocessed_logits=zp.astype(np.float32),
                  labels=test.labels.astype(np.int16), sample_ids=np.asarray(test.ids))
    if a.save_features:
        arrays["features"] = feat.astype(np.float16)
    np.savez_compressed(os.path.join(art, name), **arrays)
    assessment = dict(checkpoint=a.checkpoint, postprocess=a.postprocess, split="test",
                      checkpoint_update=ck.get("update"),
                      eval_manifest_hash=rec["data"]["eval_manifest_hashes"]["test"],
                      sample_order_hash=metrics["sample_order_hash"], metrics=metrics, calibration=fit,
                      lock=dict(selection_lock_sha256=sha256_file(a.lock), selection_id=lock.get("selection_id"),
                                comparisons_sha256=sha256_file(a.comparisons), scope=lock_scope),
                      private_artifact=dict(name=name, sha256=sha256_file(os.path.join(art, name))),
                      created=now())
    rec = add_assessment(a.run, assessment)
    write_viz(a.run, rec, rec["assessments"][-1])
    print(f"[v2] evaluated {rec['run_id']} {a.checkpoint}/{a.postprocess}: macroF1={metrics['macro_f1']:.4f} "
          f"TUM F1={metrics['tum_f1']:.4f} TUM recall={metrics['tum_recall']:.4f}", flush=True)
    return rec


if __name__ == "__main__":
    main()
