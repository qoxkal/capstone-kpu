"""P2/P2-cos 공통 학습기 (train + val만). test 이미지·라벨은 열지 않는다.

    python code/v2/train.py --protocol configs/protocol_p2.json --manifests data_manifests/pm224_v2_p11 \
        --pool-root /local_datasets/$USER/pathmnist224_TUM_seed11 --cache-root /local_datasets/$USER/pm224_v2_p11/cache \
        --artifacts-root /data/$USER/pm224_v2_artifacts --weights /data/$USER/torch_home/resnet18-f37072fd.pth \
        --owner hyeona --method ce --cond tum_0050 --subset r101 --exposure 4 --sample-source orig --seed 11

GPU 계산 노드의 job 안에서만 실행한다 (Seraph master 노드 금지). 출력:
- results/<owner>/<method>/<run_id>/run.json (schema 2, status=trained) : 작은 공개 레코드
- <artifacts-root>/<run_id>/{best.pt,last.pt,state.pt,exposure_trace.json,train_log.jsonl} : 비공개
"""
import argparse
import copy
import json
import os
import platform
import subprocess
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
_CODE = os.path.dirname(_HERE)
_REPO = os.path.dirname(_CODE)
if sys.path and os.path.abspath(sys.path[0]) == _HERE:
    sys.path[0] = _CODE
elif _CODE not in sys.path:
    sys.path.insert(0, _CODE)

import numpy as np  # noqa: E402
import torch  # noqa: E402

from v2.augment import (apply_cutmix, apply_fliprot, apply_mixup, apply_stain, cmo_effective_counts,  # noqa: E402
                        expected_cutmix_paste, paste_box, sample_cutmix, sample_cutmix_rare, sample_cutmix_same, sample_fliprot,
                        sample_mixup, sample_stain)
from v2.config import (AMP_SKIP_POLICY, amp_skip_allowed, amp_skip_cap, check_amp_skip_cap,  # noqa: E402
                       derive_seed, is_fixture, load_protocol, lr_factor, stain_config, validation_points,
                       verified_weight_sha256)
from v2.data import EvalImages, ImageStore, PlanImages, build_cache  # noqa: E402
from v2.ids import (ALL_CONDITIONS, CLASS_NAMES, METHODS, NUM_CLASSES, TUM, check_subset_id, rare_class,  # noqa: E402
                    scientific_condition,
                    sha256_bytes, sha256_file, treatment_label, write_json)
from v2.losses import WEIGHTED, LossAdapter  # noqa: E402
from v2.manifests import (V2Manifests, generated_manifest_hash, load_binding, read_generated,  # noqa: E402
                          validate_generated)
from v2.metrics import compute_metrics  # noqa: E402
from v2.model import build_model  # noqa: E402
from v2.plans import build_plan, class_counts  # noqa: E402
from v2.results import finalize_identity, now, write_run  # noqa: E402
from v2.rng import generator_state, numpy_stream, set_generator_state, state_hash, stream_seeds  # noqa: E402
from v2.sampling import ExposureTrace, PlanSampler  # noqa: E402

VAL_KEYS = ("acc", "macro_f1", "non_tum_macro_f1", "balanced_acc", "tum_recall", "tum_precision", "tum_f1",
            "tum_ap", "nll", "brier", "ece15", "per_class_f1", "errors", "n", "sample_order_hash", "undefined")


def get_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--protocol", required=True)
    p.add_argument("--manifests", required=True, help="data_manifests/<data_version>")
    p.add_argument("--pool-root", required=True, help="전달본을 푼 pathmnist224_TUM_seed11 폴더 (pool/ 포함)")
    p.add_argument("--cache-root", required=True)
    p.add_argument("--artifacts-root", required=True, help="비공개 산출물(checkpoint 등) 위치. GitHub에 올리지 않음")
    p.add_argument("--results-root", default=os.path.join(_REPO, "results"))
    p.add_argument("--owner", required=True)
    p.add_argument("--method", required=True, choices=METHODS)
    p.add_argument("--cond", required=True, choices=ALL_CONDITIONS,
                   help="tum_0010..tum_0500, balanced_1000, 희소 클래스 돌리기 adi_0050..str_0050 (exposure 1, orig만)")
    p.add_argument("--subset", required=True, help="r011, r101..r105 (balanced_1000은 pool1000으로 기록)")
    p.add_argument("--exposure", type=int, default=1)
    p.add_argument("--sample-source", choices=["orig", "gen"], default="orig")
    p.add_argument("--mixup", action="store_true", help="D: B와 같은 plan + 배치 scalar-lambda Mixup (ce만)")
    p.add_argument("--cutmix", action="store_true", help="CM: exposure 1 원본 plan + 배치 CutMix (ce, balanced_softmax). --mixup과 같이 쓰지 않는다")
    p.add_argument("--cutmix-alpha", type=float, default=1.0, help="CutMix lambda~Beta(alpha, alpha). 기록에 남는다 (기본 1.0, 원 논문 값)")
    p.add_argument("--cutmix-source", choices=["batch", "rare", "same"], default="batch",
                   help="batch: 같은 배치의 다른 사진에서 조각(CM) / rare: 그 run의 희소 클래스 원본에서 조각(CMO, 희소 클래스 붙이기)"
                        " / same: 사진마다 같은 클래스의 다른 학습 사진에서 조각, 정답은 그대로(CMS)")
    p.add_argument("--cutmix-prob", type=float, default=1.0,
                   help="배치마다 CutMix를 적용할 확률 (기본 1.0 = 매 배치). 1 미만이면 적용 여부를 같은 스트림에서 뽑는다")
    p.add_argument("--cutmix-bs-counts", choices=["unique", "effective"], default="unique",
                   help="CMO + balanced_softmax의 보정 장수. unique: 원래 장수(CMO_x1) / effective: 붙인 정답 양을 반영한 기댓값(CMOadj_x1)")
    p.add_argument("--weight-basis", choices=["unique", "items"], default=None,
                   help="가중 손실을 exposure>1과 함께 쓸 때 필수")
    p.add_argument("--gen-root", default=None)
    p.add_argument("--gen-manifest", default=None, help="generated_manifests/<gen_version>/<subset>/generated.csv")
    p.add_argument("--gen-binding", default=None, help="같은 폴더의 binding_<cond>.json")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--weights", default=None, help="ImageNet resnet18 state_dict 파일 (P2 필수)")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--fixture-mode", action="store_true", help="테스트 전용: 원본 복사 생성본 허용 (FIXTURE 프로토콜만)")
    p.add_argument("--smoke-updates", type=int, default=0,
                   help=">0이면 이 수만큼만 돌리고 결과 레코드를 쓰지 않는다 (GPU smoke 확인용)")
    p.add_argument("--no-git", action="store_true", help="git 정보를 읽지 않음 (테스트용)")
    p.add_argument("--max-amp-skips", type=int, default=None,
                   help="허용할 AMP skip 횟수 상한. 없으면 configs/amp_skip_policy.json 값. 0이면 첫 skip에서 invalid_amp_skip")
    return p.parse_args(argv)


def git_info(no_git=False):
    if no_git:
        return dict(code_revision=None, code_dirty=None, dirty_diff_hash=None)
    try:
        rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=_REPO, capture_output=True, text=True, timeout=10).stdout.strip() or None
        st = subprocess.run(["git", "status", "--porcelain", "--", "code", "configs", "tools"], cwd=_REPO,
                            capture_output=True, text=True, timeout=10).stdout
        diff = subprocess.run(["git", "diff", "HEAD", "--", "code", "configs", "tools"], cwd=_REPO,
                              capture_output=True, timeout=30).stdout
        dirty = bool(st.strip())
        return dict(code_revision=rev, code_dirty=dirty, dirty_diff_hash=sha256_bytes(diff + st.encode()) if dirty else None)
    except Exception:
        return dict(code_revision=None, code_dirty=None, dirty_diff_hash=None)


def to_input(x_u8, mean, std, device, stain_params=None):
    x = torch.from_numpy(np.ascontiguousarray(x_u8)).to(device).permute(0, 3, 1, 2).float().div_(255.0)
    if stain_params is not None:  # P2-sj / P2-cos-sj 학습에서만. 평가(predict)는 항상 None
        x = apply_stain(x, stain_params)
    return (x - mean) / std


@torch.no_grad()
def predict(model, images, mean, std, device, amp, bs, with_features=False):
    model.eval()
    logits, feats = [], []
    for xb in images.batches(bs):
        x = to_input(xb, mean, std, device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
            f = model.features(x)
            raw = model.head(f)
        logits.append(model.effective_logits(raw).double().cpu())
        if with_features:
            feats.append(f.float().cpu())
    model.train()
    z = torch.cat(logits).numpy()
    return (z, torch.cat(feats).numpy()) if with_features else z


def val_summary(m):
    return {k: m[k] for k in VAL_KEYS if k in m}


def main(argv=None):
    a = get_args(argv)
    protocol, phash = load_protocol(a.protocol)
    fixture = is_fixture(protocol)
    if a.fixture_mode and not fixture:
        raise SystemExit("--fixture-mode is for FIXTURE protocols only")
    if fixture and os.path.realpath(a.results_root) == os.path.realpath(os.path.join(_REPO, "results")):
        raise SystemExit("FIXTURE runs must not write into the repository results/ folder")
    k = int(a.exposure)
    if a.cutmix and (a.mixup or k != 1 or a.sample_source != "orig" or a.method not in ("ce", "balanced_softmax")
                     or a.cond == "balanced_1000" or a.weight_basis is not None):
        raise SystemExit("cutmix: ce or balanced_softmax only, exposure 1, orig, no mixup, not balanced_1000, no weight-basis")
    if not a.cutmix_alpha > 0:
        raise SystemExit("--cutmix-alpha must be positive")
    if not 0 < a.cutmix_prob <= 1:
        raise SystemExit("--cutmix-prob must be in (0, 1]")
    if not a.cutmix and (a.cutmix_source != "batch" or a.cutmix_prob != 1.0 or a.cutmix_bs_counts != "unique"):
        raise SystemExit("--cutmix-source/--cutmix-prob/--cutmix-bs-counts need --cutmix")
    if a.cutmix_bs_counts == "effective" and (a.cutmix_source != "rare" or a.method != "balanced_softmax"):
        raise SystemExit("--cutmix-bs-counts effective is for --cutmix-source rare with balanced_softmax")
    if a.method == "balanced_softmax" and (k != 1 or a.sample_source != "orig" or a.mixup
                                           or a.weight_basis is not None):
        raise SystemExit("balanced_softmax uses unique counts: exposure 1, orig, no mixup or weight-basis override")
    check_subset_id(a.subset)
    if a.cond == "balanced_1000" and (k != 1 or a.sample_source != "orig" or a.mixup):
        raise SystemExit("balanced_1000 is the common reference: exposure 1, orig, no mixup")
    if rare_class(a.cond) != TUM and (k != 1 or a.sample_source != "orig" or a.mixup):
        raise SystemExit(f"{a.cond}: rare-class rotation conditions use exposure 1, orig, no mixup")
    if a.sample_source == "gen" and k < 2:
        raise SystemExit("sample_source=gen needs exposure >= 2 (slot 0 is the original)")
    if a.method in WEIGHTED and k > 1 and a.weight_basis is None:
        raise SystemExit(f"{a.method} with exposure x{k} needs --weight-basis unique|items (not combined by default)")
    if not fixture and protocol["model"].get("pretrained"):  # 팀이 확인한 가중치인지 학습 전에 대조 (프로토콜 해시와 별개)
        expected = verified_weight_sha256(protocol["model"])
        if not a.weights or not os.path.isfile(a.weights):
            raise SystemExit(f"--weights file not found: {a.weights!r}")
        if sha256_file(a.weights) != expected:
            raise SystemExit(f"{a.weights} SHA256 differs from configs/verified_weights.json ({expected[:12]}...)")

    m = V2Manifests(a.manifests)
    shape = m.meta["image_shape"]
    if int(protocol["input"]["size"]) != int(shape[0]):
        raise SystemExit(f"protocol input size {protocol['input']['size']} != manifest image shape {shape}")
    meta, rows = build_plan(m, a.subset, a.cond, k)
    basis = (a.weight_basis or "unique") if a.method in WEIGHTED else None
    counts = class_counts(rows, basis or "unique")
    loss_counts, loss_basis, loss_extra = counts, "unique", None
    if a.cutmix_bs_counts == "effective":  # BS 보정 장수 = 붙인 정답 양을 반영한 기댓값 (학습 내내 고정)
        paste = expected_cutmix_paste(float(a.cutmix_alpha), int(protocol["input"]["size"]))
        loss_counts = cmo_effective_counts(counts, rare_class(a.cond), float(a.cutmix_prob), paste).tolist()
        loss_basis = "cmo_effective"
        loss_extra = dict(unique_counts=[float(c) for c in counts], cmo_prob=float(a.cutmix_prob),
                          cmo_expected_paste=round(paste, 6), cmo_paste_estimate="mc_200000_seed0")

    gen_rows, gen_map, gen_info = None, None, dict(gen_version=None, gen_manifest_hash=None, gen_binding_hash=None)
    if a.sample_source == "gen":
        if not (a.gen_manifest and a.gen_binding and a.gen_root):
            raise SystemExit("gen needs --gen-root, --gen-manifest and --gen-binding")
        gen_rows = read_generated(a.gen_manifest)
        binding = load_binding(a.gen_binding)
        if binding["subset_id"] != a.subset or binding["cond"] != a.cond:
            raise SystemExit("generation binding is for a different subset/condition")
        gen_map = validate_generated(gen_rows, binding, m.tum_parents(a.subset, a.cond), m.by_id, k, a.fixture_mode)
        gen_info = dict(gen_version=binding["gen_version"], gen_manifest_hash=generated_manifest_hash(gen_rows),
                        gen_binding_hash=sha256_file(a.gen_binding))

    if a.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(a.device)
    amp = device.type == "cuda" and protocol["amp"]["cuda"] == "fp16_gradscaler"
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    subset_rec = "pool1000" if a.cond == "balanced_1000" else a.subset
    mixing = bool(a.mixup or a.cutmix)  # 소프트 정답을 쓰는 섞기(Mixup 또는 CutMix)
    mix_cfg = dict(enabled=mixing)
    if a.mixup:
        mix_cfg.update(alpha=float(protocol["mixup"]["alpha"]), lam="batch_scalar_beta", pairing="full_permutation")
    if a.cutmix:
        mix_cfg.update(kind="cutmix", alpha=float(a.cutmix_alpha), lam="batch_scalar_beta_area_corrected",
                       **({} if a.cutmix_source == "batch" else dict(
                           source="rare_class_originals" if a.cutmix_source == "rare" else "same_class_plan_items",
                           source_aug="fliprot+stain_own_draws")),
                       **({} if a.cutmix_prob == 1.0 else dict(prob=float(a.cutmix_prob))),
                       **({} if a.cutmix_bs_counts == "unique" else dict(bs_counts=a.cutmix_bs_counts)),
                       pairing="full_permutation", box="one_per_batch_uniform_center")
    gi = git_info(a.no_git)
    if a.max_amp_skips is None:
        skip_cap, skip_src = amp_skip_cap(), os.path.relpath(AMP_SKIP_POLICY, _REPO).replace(os.sep, "/")
    else:
        skip_cap, skip_src = check_amp_skip_cap(a.max_amp_skips), "cli"
    loss_preview = LossAdapter(a.method, protocol, loss_counts, protocol["model"]["head"], mixing, "cpu",
                               loss_basis, loss_extra)
    rec = dict(
        schema=2, record_kind="run", status="trained", run_uid=None, run_id=None, experiment_key=None,
        owner=a.owner, method=a.method, cond=a.cond, scientific_condition=scientific_condition(a.cond), seed=int(a.seed),
        data=dict(data_version=m.data_version, pool_manifest_hash=m.pool_hash, subset_id=subset_rec,
                  condition_manifest_hash=meta["condition_manifest_hash"], val_roles_hash=m.val_roles_hash,
                  eval_manifest_hashes={r: m.eval_hash("val", r) for r in ("val_select", "val_cal", "val_feedback")}
                  | {"test": m.eval_hash("test")}),
        treatment=dict(label=treatment_label(a.sample_source, k, a.mixup, a.cutmix, a.cutmix_source,
                                                       a.cutmix_bs_counts), sample_source=a.sample_source, exposure=k,
                       plan_hash=meta["plan_hash"], mixup=mix_cfg, loss_params=loss_preview.params,
                       weight_basis=basis, **gen_info),
        protocol=dict(protocol_id=protocol["protocol_id"], protocol_hash=phash, budget_type="updates",
                      total_updates=int(protocol["budget"]["total_updates"]), successful_updates=0, attempted_steps=0,
                      skipped_steps=0, checkpoints={},
                      seed_policy=dict(seed=int(a.seed), derivation=protocol["seed_policy"]["derivation"],
                                       streams=dict(stream_seeds(a.seed),
                                                    **({"stain": derive_seed(a.seed, "stain")}
                                                       if stain_config(protocol) is not None else {})))),
        provenance=dict(gi, python=platform.python_version(), torch=torch.__version__,
                        numpy=np.__version__, cuda=torch.version.cuda,
                        cudnn=torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None,
                        device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                        amp="fp16_gradscaler" if amp else "off",
                        amp_skips=dict(max_skips=skip_cap, source=skip_src, updates=[]),
                        deterministic=dict(cudnn_deterministic=True, cudnn_benchmark=False),
                        bitwise_reproducibility="not guaranteed across GPUs/library versions"),
        validation={}, exposure={}, artifacts={}, assessments=[],
        config=dict(opt="adamw", lr=protocol["optimizer"]["lr"], wd=protocol["optimizer"]["weight_decay"],
                    sched="cosine_warmup", aug="flip_rot", batch_size=protocol["batch_size"],
                    total_updates=int(protocol["budget"]["total_updates"]), ckpt_rule="best_val_select_macro_f1",
                    protocol_id=protocol["protocol_id"], head=protocol["model"]["head"],
                    pretrained=bool(protocol["model"].get("pretrained"))))
    finalize_identity(rec)
    print(f"[v2] run_id={rec['run_id']} label={rec['treatment']['label']} items={len(rows)} device={device} amp={amp}", flush=True)

    art = os.path.join(a.artifacts_root, rec["run_id"] if not a.smoke_updates else "smoke__" + rec["run_id"])
    state_path = os.path.join(art, "state.pt")
    if os.path.exists(state_path) and not a.resume:
        raise SystemExit(f"{state_path} exists: use --resume to continue this run, or remove it deliberately")
    os.makedirs(art, exist_ok=True)

    # ---------------- data
    store = ImageStore(m, a.pool_root, a.gen_root, gen_rows)
    plan_imgs = PlanImages(rows, a.sample_source, gen_map)
    arr, train_fp = build_cache(store, plan_imgs.unique_keys, a.cache_root, shape)
    plan_imgs.attach(arr)
    val_sel = EvalImages(m, m.eval_ids("val", "val_select"))
    arr_v, _ = build_cache(store, val_sel.ids, a.cache_root, shape)
    val_sel.attach(arr_v)
    feedback = None
    loss = LossAdapter(a.method, protocol, loss_counts, protocol["model"]["head"], mixing, device, loss_basis, loss_extra)
    if loss.needs_feedback():
        feedback = EvalImages(m, m.eval_ids("val", "val_feedback"))
        arr_f, _ = build_cache(store, feedback.ids, a.cache_root, shape)
        feedback.attach(arr_f)

    # ---------------- model / optimizer
    model, minfo = build_model(protocol, a.seed, a.weights)
    model.to(device)
    rec["provenance"].update(weights_sha256=minfo["weights_sha256"], initial_state_hash=minfo["initial_state_hash"],
                             train_cache_fingerprint=train_fp)
    oc = protocol["optimizer"]
    opt = torch.optim.AdamW(model.parameters(), lr=oc["lr"], betas=tuple(oc["betas"]), weight_decay=oc["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", init_scale=float(protocol["amp"]["init_scale"]), enabled=amp)
    mean = torch.tensor(protocol["input"]["mean"], device=device).view(1, 3, 1, 1)
    std = torch.tensor(protocol["input"]["std"], device=device).view(1, 3, 1, 1)
    T = int(protocol["budget"]["total_updates"])
    W = int(protocol["schedule"]["warmup_updates"])
    every = int(protocol["validation"]["every_updates"])
    vpoints = set(validation_points(T, every))
    bs, ebs = int(protocol["batch_size"]), int(protocol["eval_batch_size"])
    sampler = PlanSampler(len(rows), bs, derive_seed(a.seed, "shuffle"))
    aug_gen, mix_gen = numpy_stream(a.seed, "augment"), numpy_stream(a.seed, "mixup")
    stain = stain_config(protocol)
    stain_gen = numpy_stream(a.seed, "stain") if stain is not None else None
    rare_items, class_items = None, None
    if a.cutmix and a.cutmix_source == "rare":  # 조각 원본 = 이 run의 희소 클래스 원본 (예: str_0050이면 STR 50장)
        rare_items = np.flatnonzero(plan_imgs.labels == rare_class(a.cond)).astype(np.int64)
    if a.cutmix and a.cutmix_source == "same":  # 조각 원본 = 각 사진과 같은 클래스의 학습 사진 (희소 클래스는 50장 안에서)
        class_items = [np.flatnonzero(plan_imgs.labels == c).astype(np.int64) for c in range(NUM_CLASSES)]
    cm_applied = 0
    trace = ExposureTrace()
    st = dict(u=0, attempted=0, skipped=0, skip_updates=[], best_update=None, best_f1=-1.0, history=[],
              feedback_log=[], lrs=[])
    best_state = None

    if a.resume and os.path.exists(state_path):
        ck = torch.load(state_path, map_location="cpu", weights_only=False)
        if ck["run_uid"] != rec["run_uid"]:
            raise SystemExit("state.pt belongs to a different run_uid")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        scaler.load_state_dict(ck["scaler"])
        sampler.load_state_dict(ck["sampler"])
        set_generator_state(aug_gen, ck["aug_gen"])
        set_generator_state(mix_gen, ck["mix_gen"])
        if stain_gen is not None:
            set_generator_state(stain_gen, ck["stain_gen"])
        cm_applied = int(ck.get("cm_applied", 0))
        trace.load_state_dict(ck["trace"])
        loss.load_state_dict(ck["loss"])
        st = ck["st"]
        st.setdefault("skip_updates", [])  # 이 필드가 생기기 전에 만든 state.pt도 이어 학습할 수 있게
        best_state = ck["best_state"]
        print(f"[v2] resumed at update {st['u']}", flush=True)

    limit = min(T, a.smoke_updates) if a.smoke_updates else T
    log = open(os.path.join(art, "train_log.jsonl"), "a", encoding="utf-8")
    model.train()
    failure = None
    while st["u"] < limit:
        u = st["u"]
        lr = oc["lr"] * lr_factor(u, T, W)
        for g in opt.param_groups:
            g["lr"] = lr
        items = sampler.next_batch()
        x_u8, y = plan_imgs.batch(items)
        params = sample_fliprot(aug_gen, len(items), protocol["augment"]["hflip"], protocol["augment"]["vflip"])
        sp = (sample_stain(stain_gen, len(items), float(stain["sigma"]), float(stain["bias"]), float(stain["p"]))
              if stain is not None else None)
        x = apply_fliprot(to_input(x_u8, mean, std, device, sp), params)
        yt = torch.from_numpy(y).to(device)
        soft, lam, perm = None, None, None
        if a.mixup:
            lam, perm = sample_mixup(mix_gen, len(items), float(protocol["mixup"]["alpha"]))
            onehot = torch.nn.functional.one_hot(yt, NUM_CLASSES).float()
            x, soft = apply_mixup(x, onehot, lam, perm)
        elif a.cutmix:
            lam, perm, box = sample_cutmix(mix_gen, len(items), float(a.cutmix_alpha), int(protocol["input"]["size"]))
            onehot = torch.nn.functional.one_hot(yt, NUM_CLASSES).float()
            paste_draw = None  # (조각 원본 plan 번호, 뒤집기·회전, 색 증강). 적용 여부와 상관없이 같은 개수를 뽑는다
            if a.cutmix_source == "rare":
                src, src_fr, src_st = sample_cutmix_rare(mix_gen, len(items), len(rare_items), stain)
                paste_draw = (rare_items[src], src_fr, src_st)
            elif a.cutmix_source == "same":
                pos, src_fr, src_st = sample_cutmix_same(mix_gen, y, [len(c) for c in class_items], stain)
                paste_draw = (np.array([class_items[c][q] for c, q in zip(y, pos)], dtype=np.int64), src_fr, src_st)
            # 1.0이면 추가 추출 없이 매 배치 적용 (CM 기본 동작과 같은 난수 순서)
            cm_on = True if a.cutmix_prob >= 1.0 else bool(mix_gen.random() < a.cutmix_prob)
            if not cm_on:
                soft = onehot  # 적용 안 한 배치: 정답 하나짜리 소프트 정답 = 원래 손실과 같은 값
            elif paste_draw is None:
                x, soft = apply_cutmix(x, onehot, lam, perm, box)
            else:
                src_items, src_fr, src_st = paste_draw
                sx_u8, sy = plan_imgs.batch(src_items)
                src_x = apply_fliprot(to_input(sx_u8, mean, std, device, src_st), src_fr)
                src_oh = torch.nn.functional.one_hot(torch.from_numpy(sy).to(device), NUM_CLASSES).float()
                x, soft = paste_box(x, onehot, lam, box, src_x, src_oh)
            cm_applied += int(cm_on)
            if paste_draw is not None or not cm_on:  # batch 짝 기여량은 적용된 CM 배치에서만 perm으로 센다
                lam_t, perm_t = None, None
            else:
                lam_t, perm_t = lam, perm
        if a.cutmix:
            trace.add(items, [plan_imgs.original[i] for i in items], params, lam_t, perm_t)
            if paste_draw is not None:
                trace.add_paste([plan_imgs.original[i] for i in items], lam, box,
                                [plan_imgs.original[i] for i in paste_draw[0]], on=cm_on)
        else:
            trace.add(items, [plan_imgs.original[i] for i in items], params, lam, perm)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=amp):
            raw = model(x)
        lval = loss(raw.float(), yt, u, soft)
        if not torch.isfinite(lval):
            failure = dict(reason="non_finite_loss", update=u)
            break
        opt.zero_grad(set_to_none=True)
        st["attempted"] += 1
        if amp:
            scale_before = scaler.get_scale()
            scaler.scale(lval).backward()
            scaler.step(opt)
            scaler.update()
            # GradScaler는 inf/NaN gradient가 있어 step을 건너뛸 때만 scale을 줄인다 (그 외에는 유지 또는 증가).
            if scaler.get_scale() < scale_before:
                st["skipped"] += 1
                st["skip_updates"].append(u)
                if not amp_skip_allowed(st["skipped"], skip_cap):
                    failure = dict(reason="amp_overflow_skip", update=u, scale_before=scale_before,
                                   skipped=st["skipped"], max_skips=skip_cap)
                    break
                # 허용 범위 안의 skip: 가중치는 바뀌지 않았고 u도 늘리지 않는다. 학습률은 u로 정하므로 일정이 밀리지 않고,
                # 성공한 update가 total_updates가 될 때까지 계속한다. 이 배치의 노출은 trace에 이미 들어 있다.
                print(f"[v2] amp skip {st['skipped']}/{skip_cap} at update {u} (scale {scale_before} -> {scaler.get_scale()})",
                      flush=True)
                continue
        else:
            lval.backward()
            opt.step()
        st["u"] = u + 1
        if u in (0, W - 1, W, T - 1) or (u + 1) % every == 0:
            st["lrs"].append([u, lr])
        if st["u"] in vpoints:
            z = predict(model, val_sel, mean, std, device, amp, ebs)
            vm = compute_metrics(z, val_sel.labels, sample_ids=val_sel.ids)
            entry = dict(update=st["u"], val_select=val_summary(vm), lr=lr, train_loss=float(lval.item()))
            if feedback is not None:
                zf = predict(model, feedback, mean, std, device, amp, ebs)
                fm = compute_metrics(zf, feedback.labels, sample_ids=feedback.ids)
                entry["arce"] = loss.on_validation(fm["per_class_f1"])
                entry["val_feedback_macro_f1"] = fm["macro_f1"]
            st["history"].append(entry)
            if vm["macro_f1"] > st["best_f1"]:  # strict: 동점이면 먼저 나온 시점 유지
                st["best_f1"], st["best_update"] = vm["macro_f1"], st["u"]
                best_state = copy.deepcopy({k_: v.detach().cpu() for k_, v in model.state_dict().items()})
            log.write(json.dumps(dict(update=st["u"], val_macro_f1=vm["macro_f1"], val_tum_f1=vm["tum_f1"])) + "\n")
            log.flush()
            print(f"[v2] update {st['u']}/{T} lr={lr:.2e} train_loss={float(lval.item()):.4f} val_select macroF1={vm['macro_f1']:.4f} TUM F1={vm['tum_f1']:.4f}", flush=True)
            torch.save(dict(run_uid=rec["run_uid"], model=model.state_dict(), optimizer=opt.state_dict(),
                            scaler=scaler.state_dict(), sampler=sampler.state_dict(),
                            aug_gen=generator_state(aug_gen), mix_gen=generator_state(mix_gen),
                            stain_gen=generator_state(stain_gen) if stain_gen is not None else None,
                            trace=trace.state_dict(), loss=loss.state_dict(), st=st, best_state=best_state,
                            cm_applied=cm_applied),
                       state_path + ".tmp")
            os.replace(state_path + ".tmp", state_path)
    log.close()

    if a.smoke_updates:
        print(f"[v2] smoke finished: {st['u']} updates, attempted={st['attempted']} skipped={st['skipped']} "
              f"items_digest={trace.items[:16]} (no result record written)", flush=True)
        return dict(st=st, trace=trace.state_dict(), sampler=sampler.state_dict(), model_hash=state_hash(model))

    tum_ids = sorted({r["original_id"] for r in rows if r["class_id"] == TUM})
    rec["protocol"].update(successful_updates=st["u"], attempted_steps=st["attempted"], skipped_steps=st["skipped"])
    rec["provenance"]["amp_skips"]["updates"] = list(st["skip_updates"])
    rec["exposure"] = dict(trace.summary(tum_ids), discarded=dict(per_pass=sampler.discarded,
                                                                   total=int(sum(sampler.discarded)),
                                                                   digest=sampler.discarded_digest))
    rc = rare_class(a.cond)
    if rc != TUM:  # 희소 클래스 돌리기: 희소 클래스 원본의 노출도 함께 남긴다 (tum_exposure는 TUM 1,000장)
        rare_ids = sorted({r["original_id"] for r in rows if r["class_id"] == rc})
        rec["exposure"]["rare_class"] = CLASS_NAMES[rc]
        rec["exposure"]["rare_exposure"] = trace.summary(rare_ids)["tum_exposure"]
    if a.cutmix:  # CutMix를 실제로 적용한 배치 수 (해시 밖 기록)
        rec["exposure"]["cutmix"] = dict(source=a.cutmix_source, prob=float(a.cutmix_prob),
                                         applied_batches=cm_applied, attempted_batches=st["attempted"])
        if a.cutmix_bs_counts != "unique":  # 기존 CM/CMO 기록 모양은 그대로 둔다
            rec["exposure"]["cutmix"]["bs_counts"] = a.cutmix_bs_counts
    rec["validation"] = dict(role="val_select", metric="macro_f1", every_updates=every, history=st["history"],
                             best_update=st["best_update"], lr_checks=st["lrs"])
    if failure:
        rec["status"] = "invalid_amp_skip" if failure["reason"] == "amp_overflow_skip" else "failed"
        rec["failure"] = failure
        write_json(os.path.join(art, "exposure_trace.json"), trace.state_dict())
        path = write_run(a.results_root, rec, resume=a.resume)
        print(f"[v2] run ended with status {rec['status']}: {failure} -> {path}", flush=True)
        return rec
    torch.save(dict(run_uid=rec["run_uid"], checkpoint="last", update=st["u"], model=model.state_dict()),
               os.path.join(art, "last.pt"))
    torch.save(dict(run_uid=rec["run_uid"], checkpoint="best", update=st["best_update"], model=best_state),
               os.path.join(art, "best.pt"))
    write_json(os.path.join(art, "exposure_trace.json"), trace.state_dict())
    rec["protocol"]["checkpoints"] = dict(best=dict(update=st["best_update"], val_select_macro_f1=st["best_f1"]),
                                          last=dict(update=st["u"]))
    rec["artifacts"] = dict(private={n: sha256_file(os.path.join(art, n)) for n in
                                     ("best.pt", "last.pt", "exposure_trace.json")})
    rec["provenance"]["created"] = now()
    path = write_run(a.results_root, rec, resume=a.resume)
    print(f"[v2] trained -> {path}", flush=True)
    return rec


if __name__ == "__main__":
    main()
