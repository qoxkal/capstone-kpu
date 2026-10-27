import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

def get_cb_weights(class_counts, beta=0.99):
    """Class-Balanced weight: effective number of samples 기반 (Cui et al., CVPR 2019)"""
    effective_num = 1.0 - np.power(beta, class_counts)
    weights = (1.0 - beta) / effective_num
    weights = weights / np.sum(weights) * len(class_counts)  # normalize
    return torch.tensor(weights, dtype=torch.float32)

class FocalLoss(nn.Module):
    def __init__(self, gamma=2.0, weight=None):
        super().__init__()
        self.gamma = gamma
        self.weight = weight  # None이면 그냥 Focal, 있으면 CB+Focal

    def forward(self, logits, targets):
        log_probs = F.log_softmax(logits, dim=1)
        probs = torch.exp(log_probs)
        targets_onehot = F.one_hot(targets, num_classes=logits.size(1)).float()

        pt = (probs * targets_onehot).sum(dim=1)          # 정답 클래스의 확률
        log_pt = (log_probs * targets_onehot).sum(dim=1)

        focal_term = (1 - pt).clamp(min=1e-6) ** self.gamma
        loss = -focal_term * log_pt

        if self.weight is not None:
            w = self.weight.to(logits.device)[targets]
            loss = loss * w

        return loss.mean()

def get_loss_fn(name, class_counts=None, device='cuda', beta=0.9999, gamma=2.0):
    """name: 'ce', 'cb', 'focal', 'cbfocal'"""
    if name == 'ce':
        return nn.CrossEntropyLoss()

    elif name == 'cb':
        weights = get_cb_weights(class_counts, beta=beta).to(device)
        return nn.CrossEntropyLoss(weight=weights)

    elif name == 'focal':
        return FocalLoss(gamma=gamma, weight=None)

    elif name == 'cbfocal':
        weights = get_cb_weights(class_counts, beta=beta)
        return FocalLoss(gamma=gamma, weight=weights)

    else:
        raise ValueError(f"Unknown loss: {name}")
