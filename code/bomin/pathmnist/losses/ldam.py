import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class LDAMLoss(nn.Module):
    """Label-Distribution-Aware Margin loss (Cao et al., NeurIPS 2019).

    margin  m_j = C / n_j^(1/4)  (max_m으로 최대값을 맞춤)
    logit   z_y <- z_y - m_y  (정답 클래스에만 margin), 그 뒤 s배 해서 CE.
    입력 logits는 cosine 분류기(NormedLinear) 출력이어야 한다 (논문 설정).
    DRW: enable_drw()를 호출하면 그 시점부터 effective-number 가중치(beta)를 CE에 적용.
    """

    needs_norm_head = True

    def __init__(self, cls_num_list, max_m=0.5, s=30.0, beta=0.9999, use_drw=False):
        super().__init__()
        n = np.asarray(cls_num_list, dtype=np.float64)
        n = np.maximum(n, 1.0)
        m = 1.0 / np.sqrt(np.sqrt(n))
        m = m * (max_m / m.max())
        self.register_buffer("m_list", torch.tensor(m, dtype=torch.float32))
        self.s = s
        self.beta = beta
        self.use_drw = use_drw
        self.n = n
        self.register_buffer("weight", torch.ones(len(n)))  # DRW 전에는 균일
        self.drw_on = False

    def enable_drw(self):
        if not self.use_drw:
            return
        eff = 1.0 - np.power(self.beta, self.n)
        w = (1.0 - self.beta) / eff
        w = w / w.sum() * len(self.n)  # 합이 C가 되도록 정규화 (공식 구현과 동일)
        self.weight.copy_(torch.tensor(w, dtype=torch.float32))
        self.drw_on = True

    def forward(self, logits, target):
        logits = logits.float()
        onehot = F.one_hot(target, logits.shape[1]).bool()
        batch_m = self.m_list[target].unsqueeze(1)
        out = torch.where(onehot, logits - batch_m, logits)
        return F.cross_entropy(self.s * out, target, weight=self.weight)
