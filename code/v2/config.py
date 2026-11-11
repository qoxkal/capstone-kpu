"""설정 파일 검증, 의미 해시, 학습 일정 함수. (표준 라이브러리만 사용)

protocol/data/experiment/comparison 설정의 필드 이름과 고정값은 이 파일이 유일한 기준이다.
"""
import hashlib
import math
import os

from v2.ids import read_json, sha256_json

DOC_KEYS = ("description", "notes", "_comment")
VERIFIED_WEIGHTS = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                                "configs", "verified_weights.json")


AMP_SKIP_POLICY = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),
                               "configs", "amp_skip_policy.json")


def amp_skip_cap(path=AMP_SKIP_POLICY):
    """허용하는 AMP skip 상한 (configs/amp_skip_policy.json). 프로토콜 해시에는 들어가지 않는다.
    파일이 없으면 0(첫 skip에서 invalid_amp_skip, 기존 strict 동작)."""
    if not os.path.exists(path):
        return 0
    return check_amp_skip_cap(read_json(path)["max_skips"])


def amp_skip_policy_caps(path=AMP_SKIP_POLICY):
    """본 결과로 인정하는 상한 값들: 정책 파일의 현재 값과 history에 기록된 값. 파일이 없으면 {0}.
    --max-amp-skips로 실측한 다른 값(예: 50)의 run은 여기에 없어서 validate에서 걸린다."""
    if not os.path.exists(path):
        return {0}
    pol = read_json(path)
    caps = {check_amp_skip_cap(pol["max_skips"])}
    caps.update(check_amp_skip_cap(h["max_skips"]) for h in pol.get("history", []))
    return caps


def check_amp_skip_cap(value):
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"max_skips must be an integer >= 0, got {value!r}")
    return value


def amp_skip_allowed(skipped, cap):
    """skipped번째 skip까지 학습을 이어도 되는가. cap=0이면 첫 skip부터 허용하지 않는다."""
    return int(skipped) <= check_amp_skip_cap(cap)


def verified_weight_sha256(model_cfg, path=VERIFIED_WEIGHTS):
    """팀이 확인한 사전학습 가중치 SHA256 (configs/verified_weights.json). 프로토콜 해시에는 들어가지 않는다.
    pretrained가 없으면 None. 목록에 없는 가중치면 KeyError."""
    if not model_cfg.get("pretrained"):
        return None
    key = f"{model_cfg['arch']}:{model_cfg['pretrained']}"
    entry = read_json(path)["weights"].get(key)
    if entry is None:
        raise KeyError(f"{key} is not in {os.path.basename(path)}; verify the file hash and add it by PR")
    return entry["sha256"]

# 제안서·요청서의 P2 고정값. protocol_id가 P2/P2-cos이면 이 값과 하나라도 다르면 거부한다.
P2_FIXED = {
    "model.arch": "resnet18",
    "model.pretrained": "IMAGENET1K_V1",
    "input.size": 224,
    "input.mean": [0.485, 0.456, 0.406],
    "input.std": [0.229, 0.224, 0.225],
    "augment.hflip": 0.5,
    "augment.vflip": 0.5,
    "augment.rot90": [0, 1, 2, 3],
    "optimizer.name": "adamw",
    "optimizer.lr": 0.0003,
    "optimizer.weight_decay": 0.0001,
    "optimizer.betas": [0.9, 0.999],
    "batch_size": 64,
    "drop_last": True,
    "budget.type": "updates",
    "budget.total_updates": 4200,
    "schedule.name": "linear_warmup_cosine",
    "schedule.warmup_updates": 200,
    "amp.cuda": "fp16_gradscaler",
    "amp.on_skip": "invalid_amp_skip",
    "validation.every_updates": 140,
    "validation.role": "val_select",
    "validation.metric": "macro_f1",
    "checkpoint.rule": "best_strict_first",
    "drw.start_update": 3360,
    "drw.beta": 0.999,
    "losses.cb.beta": 0.999,
    "losses.wce.p": 1.0,
    "losses.ldam.max_m": 0.5,
    "losses.ldam.s": 30.0,
    "losses.arce.E": 30,
    "losses.arce.f1_floor": 0.01,
    "losses.arce.mode": "full",
    "mixup.alpha": 0.2,
}
P2_HEADS = {"P2": ("linear", None), "P2-cos": ("cosine", 30.0)}
# stain jitter 프로토콜: P2/P2-cos 고정값은 그대로 지키고 augment.stain만 더한다 (configs/protocol_p2*_sj_*.json).
# light = sigma 0.05, strong = sigma 0.10 (bias 0, p 1). 값을 바꾸면 새 id를 만든다.
SJ_HEADS = {"P2-cos-sj-light": ("cosine", 30.0), "P2-cos-sj-strong": ("cosine", 30.0),
            "P2-sj-strong": ("linear", None)}  # 선형 분류층(ARCE 등) + strong
STAIN_METHODS = ("hed",)
REQUIRED_PROTOCOL = ["protocol_id", "model", "input", "augment", "optimizer", "batch_size", "drop_last",
                     "budget", "schedule", "amp", "validation", "checkpoint", "drw", "losses", "mixup",
                     "seed_policy", "eval_batch_size"]
SEED_STREAMS = ("init", "shuffle", "augment", "mixup")
SJ_SEED_STREAMS = SEED_STREAMS + ("stain",)


def stain_config(p):
    """augment.stain이 있으면 그 dict, 없으면 None. 값 검사는 validate_protocol에서 한다."""
    return p.get("augment", {}).get("stain")


def _check_stain(st):
    if not isinstance(st, dict) or st.get("method") not in STAIN_METHODS:
        raise ValueError(f"augment.stain.method must be one of {STAIN_METHODS}")
    for k in ("sigma", "bias", "p"):
        v = st.get(k)
        if v is None:
            raise ValueError(f"augment.stain.{k} is null: 논문 확인 후 값을 정해 채운다 (추측해서 넣지 않음)")
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"augment.stain.{k} must be a number")
    if not 0 < st["sigma"] < 1:
        raise ValueError("augment.stain.sigma must be in (0, 1)")
    if not 0 <= st["bias"] < 1:
        raise ValueError("augment.stain.bias must be in [0, 1)")
    if not 0 < st["p"] <= 1:
        raise ValueError("augment.stain.p must be in (0, 1]")


def get_path(d, dotted):
    cur = d
    for k in dotted.split("."):
        if not isinstance(cur, dict) or k not in cur:
            raise KeyError(dotted)
        cur = cur[k]
    return cur


def strip_doc(obj):
    if isinstance(obj, dict):
        return {k: strip_doc(v) for k, v in obj.items() if k not in DOC_KEYS}
    if isinstance(obj, list):
        return [strip_doc(v) for v in obj]
    return obj


def semantic_hash(cfg):
    """설명용 키(description/notes)를 뺀 정규 JSON의 SHA256."""
    return sha256_json(strip_doc(cfg))


def _same(a, b):
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool):
        return math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-12)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    return a == b


def validate_protocol(p):
    miss = [k for k in REQUIRED_PROTOCOL if k not in p]
    if miss:
        raise ValueError(f"protocol missing keys: {miss}")
    pid = p["protocol_id"]
    T = int(p["budget"]["total_updates"])
    W = int(p["schedule"]["warmup_updates"])
    every = int(p["validation"]["every_updates"])
    if p["budget"]["type"] != "updates" or T <= 0:
        raise ValueError("budget must be a positive number of optimizer updates")
    if not 0 < W < T - 1:
        raise ValueError("warmup must be inside the budget")
    if T % every:
        raise ValueError("total_updates must be a multiple of validation.every_updates")
    if not 0 < int(p["drw"]["start_update"]) < T:
        raise ValueError("drw.start_update must be inside the budget")
    if p["model"]["head"] not in ("linear", "cosine"):
        raise ValueError("model.head must be linear or cosine")
    if p["model"]["head"] == "cosine" and not p["model"].get("logit_scale"):
        raise ValueError("cosine head needs model.logit_scale")
    if p["model"]["head"] == "linear" and p["model"].get("logit_scale") is not None:
        raise ValueError("linear head must have logit_scale null")
    heads = dict(P2_HEADS, **SJ_HEADS)
    if pid in heads:
        bad = []
        for k, v in P2_FIXED.items():
            try:
                if not _same(get_path(p, k), v):
                    bad.append(k)
            except KeyError:
                bad.append(k)
        head, s = heads[pid]
        if p["model"]["head"] != head or (s is not None and not _same(p["model"]["logit_scale"], s)):
            bad.append("model.head/logit_scale")
        if bad:
            raise ValueError(f"{pid} must keep the frozen values; differs at {bad}")
    elif not str(pid).startswith("FIXTURE"):
        raise ValueError(f"protocol_id must be P2, P2-cos, {', '.join(SJ_HEADS)} or start with FIXTURE (tests only)")
    st = stain_config(p)
    if pid in P2_HEADS and st is not None:
        raise ValueError(f"{pid} has no stain jitter; use one of {list(SJ_HEADS)}")
    if pid in SJ_HEADS and st is None:
        raise ValueError(f"{pid} needs augment.stain")
    if st is not None:
        _check_stain(st)
    streams = SJ_SEED_STREAMS if st is not None else SEED_STREAMS
    if set(p["seed_policy"].get("streams", [])) != set(streams):
        raise ValueError(f"seed_policy.streams must be {streams}")
    return p


def load_protocol(path):
    p = validate_protocol(read_json(path))
    return p, semantic_hash(p)


def is_fixture(p):
    return str(p["protocol_id"]).startswith("FIXTURE")


def lr_factor(u, total, warmup):
    """0부터 세는 update 번호 u의 lr 배율. u<W: (u+1)/W, 이후 p=(u-W)/(T-W-1), 0.5(1+cos(pi p))."""
    if not 0 <= u < total:
        raise ValueError("update index out of range")
    if u < warmup:
        return (u + 1) / warmup
    p = (u - warmup) / (total - warmup - 1)
    return 0.5 * (1.0 + math.cos(math.pi * p))


def drw_active(u, start_update):
    """0부터 세는 update u에서 DRW 가중치를 쓰는가 (u >= start, P2: 3360..4199)."""
    return u >= start_update


def validation_points(total, every):
    """검증을 하는 성공 update 수 (1부터 셈): every, 2*every, ..., total."""
    return list(range(every, total + 1, every))


def derive_seed(seed, stream):
    """학습 시드에서 스트림별 시드를 만든다. Python hash()는 실행마다 달라서 쓰지 않는다."""
    if stream not in SJ_SEED_STREAMS and not stream.startswith("aux:"):
        raise ValueError(f"unknown seed stream {stream!r}")
    h = hashlib.sha256(f"pathmnist-v2:{int(seed)}:{stream}".encode()).digest()
    return int.from_bytes(h[:8], "big") & ((1 << 63) - 1)


def load_json_config(path, required):
    cfg = read_json(path)
    miss = [k for k in required if k not in cfg]
    if miss:
        raise ValueError(f"{path}: missing keys {miss}")
    return cfg, semantic_hash(cfg)
