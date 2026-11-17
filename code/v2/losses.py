"""v2 손실 adapter: ce, wce, cb, ce_drw, ldam_drw, arce, balanced_softmax.

입력은 모델의 '원시 출력'이다. Linear head면 logit, cosine head면 cos 값.
- CE/WCE/CB/CE+DRW/ARCE: s*raw(cosine) 또는 raw(linear)에 손실을 적용한다.
- LDAM-DRW: cosine head 전용. 원시 cos에 margin을 뺀 뒤 내부에서 s를 곱한다 (s를 두 번 곱하지 않음).
- Balanced Softmax: CE(s*raw + log(n), y), tau=1 고정. 평가 점수는 s*raw 그대로.
가중치가 있는 손실은 배치 손실 = sum(w_y * CE) / sum(w_y) 로 정규화한다.

출처:
- CB 가중치 식: code/hyeona/losses.py get_cb_weights (Cui et al. 2019). 같은 식을 여기 옮겨 적고 테스트로 대조한다.
- LDAM, ARCE: code/bomin/pathmnist/losses/{ldam.py, arce.py}를 파일 경로로 불러 그대로 쓴다.
  ARCE는 팀 적용판(implementation_origin=team_adaptation)이며 식 14 분모의 원문 대조가 끝나지 않았다.
"""
import importlib.util
import os

import numpy as np
import torch
import torch.nn.functional as F

from v2.ids import METHODS, NUM_CLASSES

_CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTED = ("wce", "cb", "ce_drw", "ldam_drw", "arce")


def _bomin(name):
    path = os.path.join(_CODE, "bomin", "pathmnist", "losses", f"{name}.py")
    spec = importlib.util.spec_from_file_location(f"bomin_losses_{name}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def wce_weights(counts, p=1.0):
    """w_c = N / (C * n_c)  (p=1). 상수 배율은 배치 정규화에서 상쇄된다."""
    n = np.asarray(counts, dtype=np.float64)
    if np.any(n <= 0):
        raise ValueError("every class needs at least one training sample for WCE")
    w = (n.sum() / (len(n) * n)) ** p if p != 1.0 else n.sum() / (len(n) * n)
    return w


def cb_weights(counts, beta):
    """raw = (1-beta)/(1-beta^n), w = C * raw / sum(raw)."""
    n = np.asarray(counts, dtype=np.float64)
    raw = (1.0 - beta) / (1.0 - np.power(beta, n))
    return raw * len(n) / raw.sum()


def weighted_ce(logits, target, w):
    ce = F.cross_entropy(logits.float(), target, reduction="none")
    wy = w[target]
    return (wy * ce).sum() / wy.sum()


class LossAdapter:
    def __init__(self, method, protocol, counts, head, mixup=False, device="cpu", count_basis="unique", extra_params=None):
        if method not in METHODS:
            raise ValueError(f"unsupported method {method}")
        if mixup and method not in ("ce", "balanced_softmax"):
            raise ValueError(f"Mixup/CutMix with {method} is unsupported in v2 (soft-target weighting is undefined)")
        if method == "ldam_drw" and head != "cosine":
            raise ValueError("ldam_drw requires the P2-cos (cosine head) protocol")
        self.method, self.mixup, self.head = method, mixup, head
        self.counts = list(counts)
        L = protocol["losses"]
        self.s = float(protocol["model"]["logit_scale"]) if head == "cosine" else 1.0
        self.drw_start = int(protocol["drw"]["start_update"])
        self.drw_beta = float(protocol["drw"]["beta"])
        self.params = {}
        self.w = None
        if method == "balanced_softmax":
            n = np.asarray(counts, dtype=np.float64)
            if n.shape != (NUM_CLASSES,) or not np.all(np.isfinite(n)) or np.any(n <= 0):
                raise ValueError("balanced_softmax needs positive finite counts for every class")
            self.log_counts = torch.tensor(n, dtype=torch.float32, device=device).log()
            self.params = dict(tau=1.0, count_basis=count_basis, class_counts=n.tolist(),
                               adjustment="log_counts_train_only", **(extra_params or {}))
        elif method == "wce":
            self.params = dict(p=float(L["wce"]["p"]))
            self.w = torch.tensor(wce_weights(counts, self.params["p"]), dtype=torch.float32, device=device)
        elif method == "cb":
            self.params = dict(beta=float(L["cb"]["beta"]))
            self.w = torch.tensor(cb_weights(counts, self.params["beta"]), dtype=torch.float32, device=device)
        elif method == "ce_drw":
            self.params = dict(drw_start_update=self.drw_start, beta=self.drw_beta)
            self.w = torch.tensor(cb_weights(counts, self.drw_beta), dtype=torch.float32, device=device)
        elif method == "ldam_drw":
            self.params = dict(max_m=float(L["ldam"]["max_m"]), s=float(L["ldam"]["s"]),
                               drw_start_update=self.drw_start, beta=self.drw_beta)
            if abs(self.params["s"] - self.s) > 1e-12:
                raise ValueError("ldam.s must equal model.logit_scale")
            self.impl = _bomin("ldam").LDAMLoss(counts, max_m=self.params["max_m"], s=self.params["s"],
                                               beta=self.drw_beta, use_drw=True).to(device)
        elif method == "arce":
            a = L["arce"]
            # formula_verified: 보민이 원문 식 13·14와 정정문을 직접 대조했다(10/29). 원문과 다른 점은 F1 하한 0.01뿐이다.
            self.params = dict(E=int(a["E"]), f1_floor=float(a["f1_floor"]), mode=a["mode"],
                               implementation_origin="team_adaptation", formula_verified=True)
            self.impl = _bomin("arce").ARCELoss(counts, total_evals=self.params["E"], mode=a["mode"],
                                               f1_floor=self.params["f1_floor"]).to(device)
        if self.mixup:
            self.params["mixup_soft_ce"] = True

    def drw_on(self, u):
        return u >= self.drw_start

    def __call__(self, raw, target, u, soft_target=None):
        """u: 0부터 세는 update 번호."""
        if soft_target is not None and not self.mixup:
            raise ValueError("soft targets given but Mixup is off")
        if self.mixup:
            z = raw.float() * self.s
            if self.method == "balanced_softmax":
                z = z + self.log_counts  # 학습 때만 log(n) 보정, 소프트 정답이면 각 정답 비율만큼 가중
            return -(soft_target * F.log_softmax(z, dim=1)).sum(dim=1).mean()
        if self.method == "ldam_drw":
            if self.drw_on(u) and not self.impl.drw_on:
                self.impl.enable_drw()
            return self.impl(raw.float(), target)
        z = raw.float() * self.s
        if self.method == "balanced_softmax":
            # Scale cosine once, then add log(n). Evaluation keeps unadjusted z.
            return F.cross_entropy(z + self.log_counts, target)
        if self.method == "ce" or (self.method == "ce_drw" and not self.drw_on(u)):
            return F.cross_entropy(z, target)
        if self.method in ("wce", "cb", "ce_drw"):
            return weighted_ce(z, target, self.w)
        return self.impl(z, target)  # arce

    def on_validation(self, feedback_f1_per_class):
        """ARCE만: val_feedback 클래스별 F1로 다음 구간 gamma를 계산한다."""
        if self.method == "arce":
            self.impl.update({"f1_per_class": list(feedback_f1_per_class)})
            return self.impl.summary()
        return None

    def needs_feedback(self):
        return self.method == "arce"

    def state_dict(self):
        if self.method == "arce":
            return dict(gamma=[float(v) for v in self.impl.gamma], e=self.impl.e, beta=self.impl.beta)
        if self.method == "ldam_drw":
            return dict(drw_on=bool(self.impl.drw_on))
        return {}

    def load_state_dict(self, s):
        if self.method == "arce":
            self.impl.gamma.copy_(torch.tensor(s["gamma"], dtype=torch.float32))
            self.impl.e, self.impl.beta = int(s["e"]), int(s["beta"])
        elif self.method == "ldam_drw" and s.get("drw_on"):
            self.impl.enable_drw()
