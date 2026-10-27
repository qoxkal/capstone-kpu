"""ARCE (CACL 논문, Deng et al., Neurocomputing 2026) — 스터디 PPT 8번 슬라이드 식 13, 14를 그대로 구현.

L_ARCE = -(1/B) * sum_i gamma_i * log softmax_{y_i}(logits_i)
gamma_c = (1 - beta) * 1 + beta * [ (1 / (n_c * f_c)) / sum_c(1 / n_c) ] ^ (e / E)
beta    = floor( (e / E)^0.8 + (1/|C|) * sum_c f_c )      -> 0 또는 1 (모든 샘플에 같은 값)

  n_c : 클래스 c의 train 샘플 수 (희소 처리된 train 기준)
  f_c : 클래스 c의 validation F1 (가장 최근 평가값)
  e/E : 진행 비율

[우리 실험에 맞춘 해석 — README에도 적음]
  * 이 실험은 epoch이 아니라 update 수(3000)로 학습하고 validation을 100 update마다 한다.
    그래서 "에폭" = "validation 한 번" 으로 본다: e = 지금까지 한 validation 횟수, E = 3000/100 = 30.
    validation이 끝날 때마다 그 F1로 다음 100 update의 gamma를 계산해 적용한다.
  * 처음에는 f_c = 0 -> beta = 0 -> CE와 같다.
  * F1이 0인 클래스는 1/(n*f)가 무한대가 되므로 gamma 계산에서만 하한 0.01을 쓴다.
    beta 계산의 평균 F1은 원래 값(하한 적용 전)을 쓴다.
  * floor 결과가 2가 되는 경우(e=E이고 평균 F1=1)는 1로 자른다 (식의 의도: 0 또는 1).
  * 식 14 분모 sum_c(1/n_c)는 논문 원문과 대조가 필요하다. 그래서 gamma 최소/최대/평균을 매번 기록한다.

분석용 모드 (--arce_mode, 기본 full):
  only_n    : f_c = 1로 두고 샘플 수만 반영
  only_f1   : n_c = 1로 두고 F1만 반영 (분모 = 클래스 수)
  no_beta   : beta 전환 없이 처음부터 beta = 1
  fixed_exp : 지수 e/E를 1로 고정
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

ARCE_MODES = ["full", "only_n", "only_f1", "no_beta", "fixed_exp"]


class ARCELoss(nn.Module):
    needs_norm_head = False

    def __init__(self, cls_num_list, total_evals, mode="full", f1_floor=0.01):
        super().__init__()
        assert mode in ARCE_MODES
        self.register_buffer("n", torch.tensor(cls_num_list, dtype=torch.float32).clamp(min=1.0))
        self.register_buffer("gamma", torch.ones(len(cls_num_list)))
        self.E = max(1, int(total_evals))
        self.e = 0
        self.mode = mode
        self.f1_floor = f1_floor
        self.beta = 0

    @torch.no_grad()
    def update(self, val_metrics):
        """validation이 끝날 때마다 호출: 클래스별 F1로 다음 구간의 gamma를 계산."""
        f_raw = torch.tensor(val_metrics["f1_per_class"], dtype=torch.float32, device=self.n.device)
        self.e += 1
        ratio = min(self.e / self.E, 1.0)

        if self.mode == "no_beta":
            beta = 1
        else:
            beta = int(math.floor(ratio ** 0.8 + f_raw.mean().item()))
            beta = min(max(beta, 0), 1)

        n = torch.ones_like(self.n) if self.mode == "only_f1" else self.n
        f = torch.ones_like(f_raw) if self.mode == "only_n" else f_raw.clamp(min=self.f1_floor)
        core = (1.0 / (n * f)) / (1.0 / n).sum()
        expo = 1.0 if self.mode == "fixed_exp" else ratio
        self.gamma.copy_((1 - beta) * 1.0 + beta * core ** expo)
        self.beta = beta

    def forward(self, logits, target):
        ce = F.cross_entropy(logits.float(), target, reduction="none")
        return (self.gamma[target] * ce).mean()   # -(1/B) * sum gamma_i * log p

    def summary(self):
        g = self.gamma
        return {"e": self.e, "E": self.E, "beta": self.beta,
                "gamma_min": float(g.min()), "gamma_max": float(g.max()), "gamma_mean": float(g.mean()),
                "gamma": [float(v) for v in g]}
