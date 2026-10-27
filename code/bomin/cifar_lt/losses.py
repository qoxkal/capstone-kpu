import math
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

def focal_loss(input_values, gamma):
    """Computes the focal loss"""
    p = torch.exp(-input_values)
    loss = (1 - p) ** gamma * input_values
    return loss.mean()

class FocalLoss(nn.Module):
    def __init__(self, weight=None, gamma=0.):
        super(FocalLoss, self).__init__()
        assert gamma >= 0
        self.gamma = gamma
        self.weight = weight

    def forward(self, input, target):
        return focal_loss(F.cross_entropy(input, target, reduction='none', weight=self.weight), self.gamma)

class LDAMLoss(nn.Module):
    # [수정] 최신 PyTorch 호환: uint8 마스크 -> bool, torch.cuda.FloatTensor -> .float()/.to(device)
    #        계산식은 공식 코드와 동일 (check_loss.py로 원본과 값 비교)

    def __init__(self, cls_num_list, max_m=0.5, weight=None, s=30):
        super(LDAMLoss, self).__init__()
        m_list = 1.0 / np.sqrt(np.sqrt(cls_num_list))
        m_list = m_list * (max_m / np.max(m_list))
        self.m_list = torch.tensor(m_list, dtype=torch.float32)
        assert s > 0
        self.s = s
        self.weight = weight

    def forward(self, x, target):
        index = torch.zeros_like(x, dtype=torch.bool)
        index.scatter_(1, target.data.view(-1, 1), True)

        index_float = index.float()
        m_list = self.m_list.to(x.device)
        batch_m = torch.matmul(m_list[None, :], index_float.transpose(0,1))
        batch_m = batch_m.view((-1, 1))
        x_m = x - batch_m

        output = torch.where(index, x_m, x)
        return F.cross_entropy(self.s*output, target, weight=self.weight)


# ---------------------------------------------------------------- [추가] 한계 검증용
class ARCELoss(nn.Module):
    """ARCE (Deng et al., Neurocomputing 679, 2026, 식 13·14).
    gamma_c = (1-beta) + beta * [ (1/(n_c f_c)) / sum(1/n) ]^(e/E),  beta = floor((e/E)^0.8 + mean f)
    f_c = 직전 epoch 끝의 validation 클래스별 F1, e = 지금까지 끝난 epoch 수, E = 전체 epoch.
    원문에 없는 처리: F1 하한 f1_floor(0으로 나누기 방지), beta는 1로 자름.
    mode: full | only_n (f=1로 두어 F1 피드백을 끔)
    """

    def __init__(self, cls_num_list, total_epochs, mode='full', f1_floor=0.01):
        super(ARCELoss, self).__init__()
        self.n = torch.tensor(cls_num_list, dtype=torch.float32).clamp(min=1.0)
        self.gamma = torch.ones(len(cls_num_list))
        self.E = max(1, int(total_epochs))
        self.e = 0
        self.mode = mode
        self.f1_floor = f1_floor
        self.beta = 0

    @torch.no_grad()
    def update(self, per_class_f1):
        self.e += 1
        self.recompute(per_class_f1)

    @torch.no_grad()
    def recompute(self, per_class_f1, beta_f1=None):
        """[개입 실험] e를 늘리지 않고 주어진 F1로 gamma/beta만 다시 계산 (update와 같은 식).
        beta_f1을 주면 beta는 그 F1(실제 값)으로, gamma 안의 f만 per_class_f1로 계산한다."""
        f_raw = torch.tensor(per_class_f1, dtype=torch.float32)
        f_beta = f_raw if beta_f1 is None else torch.tensor(beta_f1, dtype=torch.float32)
        ratio = min(self.e / self.E, 1.0)
        beta = int(math.floor(ratio ** 0.8 + f_beta.mean().item()))
        beta = min(max(beta, 0), 1)
        f = torch.ones_like(f_raw) if self.mode == 'only_n' else f_raw.clamp(min=self.f1_floor)
        core = (1.0 / (self.n * f)) / (1.0 / self.n).sum()
        self.gamma = (1 - beta) * 1.0 + beta * core ** ratio
        self.beta = beta

    def forward(self, x, target):
        ce = F.cross_entropy(x, target, reduction='none')
        return (self.gamma.to(x.device)[target] * ce).mean()


class CDBLoss(nn.Module):
    """Class-wise Difficulty-Balanced CE (Sinha et al., ACCV 2020): w_c = (1 - A_c)^tau, A_c = val 클래스별 정확도.
    평균 1로 정규화, 하한 min_w (A_c=1이면 가중치 0 방지) — 캡스톤 코드와 같은 선택."""

    def __init__(self, num_classes, tau=1.0, min_w=0.05):
        super(CDBLoss, self).__init__()
        self.tau, self.min_w = tau, min_w
        self.weight = torch.ones(num_classes)

    @torch.no_grad()
    def update(self, per_class_acc):
        a = torch.tensor(per_class_acc, dtype=torch.float32)
        w = torch.clamp(1.0 - a, min=0.0) ** self.tau
        w = torch.clamp(w, min=self.min_w)
        self.weight = w / w.mean()

    def forward(self, x, target):
        return F.cross_entropy(x, target, weight=self.weight.to(x.device))
