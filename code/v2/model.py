"""P2 / P2-cos 모델. backbone(ResNet-18) + head(Linear 또는 NormedLinear).

- 모델 forward는 head의 '원시 출력'을 돌려준다. Linear면 그대로 logit, cosine이면 cos 값([-1,1]).
- effective_logits(raw) = raw * s (cosine) 또는 raw (linear). 평가·저장은 항상 이 값으로 통일하고
  LDAM margin은 학습 손실 안에서만 적용한다 (v2/losses.py).
- ImageNet 가중치는 로컬 파일(--weights)에서 읽고 SHA256을 기록한다. 암묵적 다운로드는 하지 않는다.
- arch=tiny_cnn은 CPU 테스트 전용(FIXTURE 프로토콜에서만 허용).
"""
import importlib.util
import os

import torch
import torch.nn as nn

from v2.ids import NUM_CLASSES, sha256_file
from v2.rng import init_context, state_hash

_HERE = os.path.dirname(os.path.abspath(__file__))
_CODE = os.path.dirname(_HERE)


def _load_by_path(name, rel):
    """팀원 모듈을 경로로 명시해 불러온다 ('from model import ...' 같은 이름 충돌을 피함)."""
    spec = importlib.util.spec_from_file_location(name, os.path.join(_CODE, rel))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def normed_linear_cls():
    # 출처: code/bomin/pathmnist/common/model.py NormedLinear (raw cosine, float32 정규화, s는 밖에서 곱함)
    return _load_by_path("bomin_common_model", os.path.join("bomin", "pathmnist", "common", "model.py")).NormedLinear


class TinyCNN(nn.Module):
    """테스트용 작은 backbone (특징 16차원)."""

    def __init__(self, width=16):
        super().__init__()
        self.body = nn.Sequential(nn.Conv2d(3, width, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.out_dim = width

    def forward(self, x):
        return self.body(x)


class V2Model(nn.Module):
    def __init__(self, backbone, feat_dim, head, logit_scale):
        super().__init__()
        self.backbone = backbone
        self.feat_dim = feat_dim
        self.head = nn.Linear(feat_dim, NUM_CLASSES, bias=True) if head == "linear" else normed_linear_cls()(feat_dim, NUM_CLASSES)
        self.head_kind = head
        self.logit_scale = float(logit_scale) if head == "cosine" else None

    def features(self, x):
        return self.backbone(x)

    def forward(self, x):
        return self.head(self.features(x))

    def effective_logits(self, raw):
        return raw.float() * self.logit_scale if self.logit_scale is not None else raw.float()


def _resnet18_backbone(weights_path):
    import torchvision
    m = torchvision.models.resnet18(weights=None)
    info = dict(weights_sha256=None, weights_source=None)
    if weights_path:
        sd = torch.load(weights_path, map_location="cpu", weights_only=True)
        m.load_state_dict(sd, strict=True)
        info = dict(weights_sha256=sha256_file(weights_path), weights_source=os.path.basename(weights_path))
    feat = m.fc.in_features
    m.fc = nn.Identity()
    return m, feat, info


def build_model(protocol, seed, weights_path=None):
    """초기화는 init 스트림 문맥 안에서만 한다. 반환: (model, provenance dict)."""
    mcfg = protocol["model"]
    arch = mcfg["arch"]
    with init_context(seed):
        if arch == "resnet18":
            if mcfg.get("pretrained") and not weights_path:
                raise FileNotFoundError("P2 needs --weights pointing to the ImageNet resnet18 state_dict file "
                                        "(no implicit download; see docs/RUNBOOK_V2.md)")
            backbone, feat, info = _resnet18_backbone(weights_path if mcfg.get("pretrained") else None)
            expected = mcfg.get("weights_sha256")
            if expected and info["weights_sha256"] != expected:
                raise ValueError(f"weights sha256 {info['weights_sha256']} != protocol {expected}")
        elif arch == "tiny_cnn":
            if not str(protocol["protocol_id"]).startswith("FIXTURE"):
                raise ValueError("tiny_cnn is allowed only in FIXTURE protocols")
            backbone = TinyCNN(mcfg.get("width", 16))
            feat, info = backbone.out_dim, dict(weights_sha256=None, weights_source=None)
        else:
            raise ValueError(f"unknown arch {arch}")
        model = V2Model(backbone, feat, mcfg["head"], mcfg.get("logit_scale"))
    info["initial_state_hash"] = state_hash(model)
    return model, info
