"""학습 증강: 좌우·상하 반전(각 0.5), rot90 k~{0,1,2,3}, 그리고 Mixup(D).

파라미터는 NumPy 스트림에서 배치마다 같은 순서로 뽑는다 (hflip B개 -> vflip B개 -> rot B개).
이미지 내용과 무관하므로 같은 학습 시드의 A/B/C/D는 같은 update에서 같은 파라미터를 쓴다.
적용 순서는 code/hyeona/train_path_v6.py의 augment_flip_rot과 같다 (hflip -> vflip -> rot90).
"""
import numpy as np


def sample_fliprot(gen, batch, hflip_p=0.5, vflip_p=0.5):
    h = gen.random(batch) < hflip_p
    v = gen.random(batch) < vflip_p
    r = gen.integers(0, 4, size=batch)
    return h.astype(np.int64), v.astype(np.int64), r.astype(np.int64)


def apply_fliprot(x, params):
    """x: torch (B,3,H,W), H==W."""
    import torch
    h, v, r = (torch.as_tensor(p, device=x.device) for p in params)
    x = torch.where(h.bool().view(-1, 1, 1, 1), x.flip(3), x)
    x = torch.where(v.bool().view(-1, 1, 1, 1), x.flip(2), x)
    out = x.clone()
    for k in (1, 2, 3):
        m = r == k
        if m.any():
            out[m] = torch.rot90(x[m], k, dims=(2, 3))
    return out


def sample_mixup(gen, batch, alpha):
    """배치당 scalar lambda ~ Beta(alpha, alpha), 배치 내 완전 순열. self pair·같은 클래스 쌍도 나올 수 있다."""
    lam = float(gen.beta(alpha, alpha))
    perm = gen.permutation(batch)
    return lam, perm


def apply_mixup(x, onehot, lam, perm):
    import torch
    p = torch.as_tensor(perm, device=x.device, dtype=torch.long)
    return lam * x + (1.0 - lam) * x[p], lam * onehot + (1.0 - lam) * onehot[p]
