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


# ---------------------------------------------------------------- HED stain jitter (Tellez et al. 2019)
# P2-sj / P2-cos-sj 전용. RGB를 H(헤마톡실린)·E(에오신)·D 염색 성분으로 나눠 성분마다 h' = alpha*h + beta로 바꾼 뒤 RGB로 되돌린다.
# 변환 행렬과 OD 정규화는 skimage.color.rgb2hed / hed2rgb와 같다 (tests/test_stain_v2.py에서 대조).
# 단 skimage는 염색 성분을 0 이상으로 자르는데, 여기서는 자르지 않는다: alpha=1, beta=0이면 입력이 그대로 나와야
# 기준 조건과의 차이가 jitter 하나뿐이 된다 (자르면 jitter 0에서도 일부 픽셀 색이 바뀜).
# 파라미터는 별도 NumPy 스트림 "stain"에서 뽑아, 같은 시드의 기준(P2/P2-cos)과 뒤집기·회전·배치 순서가 같게 유지된다.
RGB_FROM_HED = np.array([[0.65, 0.70, 0.29],
                         [0.07, 0.99, 0.11],
                         [0.27, 0.57, 0.78]])
HED_FROM_RGB = np.linalg.inv(RGB_FROM_HED)
_EPS = 1e-6
_LOG_ADJUST = np.log(_EPS)  # skimage와 같은 정규화 (음수)


def sample_stain(gen, batch, sigma, bias, p):
    """이미지마다 (적용 여부, alpha(3), beta(3)). 적용 안 하는 이미지는 alpha=1, beta=0.
    적용 여부와 무관하게 같은 개수를 뽑아 스트림 위치가 p에 따라 달라지지 않게 한다."""
    on = gen.random(batch) < p
    alpha = gen.uniform(1.0 - sigma, 1.0 + sigma, size=(batch, 3))
    beta = gen.uniform(-bias, bias, size=(batch, 3))
    alpha[~on] = 1.0
    beta[~on] = 0.0
    return on.astype(np.int64), alpha, beta


def stain_jitter_np(rgb01, alpha, beta):
    """참조 구현 (NumPy). rgb01: (H,W,3) float [0,1], alpha·beta: (3,). 반환 (H,W,3) [0,1]."""
    rgb = np.maximum(rgb01, _EPS)
    hed = (np.log(rgb) / _LOG_ADJUST) @ HED_FROM_RGB
    hed = hed * alpha + beta
    out = np.exp((hed * _LOG_ADJUST) @ RGB_FROM_HED)
    return np.clip(out, 0.0, 1.0)


def apply_stain(x01, params):
    """x01: torch (B,3,H,W) float [0,1] (정규화 전). 적용하지 않는 이미지는 입력을 그대로 돌려준다."""
    import torch
    on, alpha, beta = params
    dev = x01.device
    on = torch.as_tensor(on, device=dev).bool()
    if not on.any():
        return x01
    a = torch.as_tensor(alpha, device=dev, dtype=torch.float32).view(-1, 3, 1, 1)
    b = torch.as_tensor(beta, device=dev, dtype=torch.float32).view(-1, 3, 1, 1)
    h2r = torch.as_tensor(RGB_FROM_HED, device=dev, dtype=torch.float32)
    r2h = torch.as_tensor(HED_FROM_RGB, device=dev, dtype=torch.float32)
    rgb = x01.float().clamp_min(_EPS)
    od = torch.log(rgb) / float(_LOG_ADJUST)                        # (B,3,H,W), 채널 = R,G,B
    hed = torch.einsum("bchw,cd->bdhw", od, r2h)                   # 채널 = H,E,D
    hed = hed * a + b
    out = torch.exp(torch.einsum("bdhw,dc->bchw", hed * float(_LOG_ADJUST), h2r)).clamp(0.0, 1.0)
    return torch.where(on.view(-1, 1, 1, 1), out.to(x01.dtype), x01)


def sample_mixup(gen, batch, alpha):
    """배치당 scalar lambda ~ Beta(alpha, alpha), 배치 내 완전 순열. self pair·같은 클래스 쌍도 나올 수 있다."""
    lam = float(gen.beta(alpha, alpha))
    perm = gen.permutation(batch)
    return lam, perm


def apply_mixup(x, onehot, lam, perm):
    import torch
    p = torch.as_tensor(perm, device=x.device, dtype=torch.long)
    return lam * x + (1.0 - lam) * x[p], lam * onehot + (1.0 - lam) * onehot[p]


def sample_cutmix(gen, batch, alpha, size=224):
    """CutMix (Yun et al. 2019). 배치당 lambda~Beta(alpha, alpha)와 사각형 하나, 배치 내 완전 순열(Mixup과 같은 방식).
    사각형 한 변은 size*sqrt(1-lambda), 중심은 균등 추출 뒤 경계로 자른다. 반환 lam은 잘린 뒤 실제 남은 면적 비율이다.
    중심 좌표는 항상 뽑아 스트림 위치가 lambda에 따라 달라지지 않게 한다. Mixup 난수 스트림("mixup")을 같이 쓴다."""
    lam0 = float(gen.beta(alpha, alpha))
    perm = gen.permutation(batch)
    cy, cx = int(gen.integers(0, size)), int(gen.integers(0, size))
    cut = int(size * np.sqrt(1.0 - lam0))
    y1, y2 = max(cy - cut // 2, 0), min(cy + cut // 2 + cut % 2, size)
    x1, x2 = max(cx - cut // 2, 0), min(cx + cut // 2 + cut % 2, size)
    lam = 1.0 - (y2 - y1) * (x2 - x1) / float(size * size)
    return lam, perm, (y1, y2, x1, x2)


def sample_cutmix_rare(gen, batch, n_rare, stain=None):
    """희소 클래스 붙이기(CMO 방식, Park et al. 2022)용 추가 추출: 조각 원본 번호(희소 클래스 원본 n_rare장 중)와
    그 조각 원본에 줄 뒤집기·회전, 색 증강 파라미터. sample_cutmix 다음에 같은 스트림에서 항상 같은 개수를 뽑는다."""
    if n_rare < 1:
        raise ValueError("rare-class paste needs at least one rare-class image")
    src = gen.integers(0, n_rare, size=batch).astype(np.int64)
    fr = sample_fliprot(gen, batch)
    st = sample_stain(gen, batch, float(stain["sigma"]), float(stain["bias"]), float(stain["p"])) if stain else None
    return src, fr, st


def sample_cutmix_same(gen, labels, class_sizes, stain=None):
    """같은 클래스 붙이기(CMS)용 추가 추출: 사진마다 같은 클래스 학습 사진 중 하나(클래스 안 순번)와 그 조각 원본의
    뒤집기·회전, 색 증강 파라미터. 값과 상관없이 배치 크기만큼 같은 개수를 뽑아 스트림 위치가 흔들리지 않는다."""
    labels = np.asarray(labels, dtype=np.int64)
    sizes = np.asarray(class_sizes, dtype=np.int64)[labels]
    if np.any(sizes < 1):
        raise ValueError("same-class paste needs at least one image of each class in the batch")
    pos = np.minimum((gen.random(len(labels)) * sizes).astype(np.int64), sizes - 1)
    fr = sample_fliprot(gen, len(labels))
    st = sample_stain(gen, len(labels), float(stain["sigma"]), float(stain["bias"]), float(stain["p"])) if stain else None
    return pos, fr, st


def expected_cutmix_paste(alpha, size=224, draws=200000, seed=0):
    """sample_cutmix 한 번에 붙는 면적 비율(1-lam)의 기댓값. 학습 난수와 따로, 고정 시드로 뽑아 run마다 같은 값이 나온다.
    (alpha=1, size=224이면 약 0.319: 경계에서 잘리는 만큼 0.5보다 작다)"""
    g = np.random.default_rng(seed)
    return float(np.mean([1.0 - sample_cutmix(g, 1, alpha, size)[0] for _ in range(int(draws))]))


def cmo_effective_counts(counts, rare, prob, paste):
    """희소 클래스 붙이기(CMO)에서 학습 정답에 실제로 들어가는 클래스별 양(기댓값).
    붙인 배치는 모든 사진의 정답이 paste만큼 희소 클래스로 넘어가므로
    n_eff[c] = n[c] * (1 - prob*paste),  n_eff[rare] += N * prob * paste  (N = 전체 장수, 합은 N 그대로).
    Balanced Softmax가 원래 장수(희소 50장)로 보정하면 희소 클래스를 이중으로 밀어 준다 → 이 값으로 보정한다."""
    n = np.asarray(counts, dtype=np.float64)
    if not (0 < prob <= 1 and 0 <= paste < 1):
        raise ValueError("prob must be in (0, 1] and paste in [0, 1)")
    moved = prob * paste
    out = n * (1.0 - moved)
    out[int(rare)] += n.sum() * moved
    return out


def paste_box(x, onehot, lam, box, src_x, src_onehot):
    """x의 사각형 안을 src_x의 같은 자리로 바꾸고 정답을 lam : 1-lam 으로 섞는다 (src_x는 x와 같은 정규화·증강을 거친 것)."""
    y1, y2, x1, x2 = box
    out = x.clone()
    out[:, :, y1:y2, x1:x2] = src_x[:, :, y1:y2, x1:x2]
    return out, lam * onehot + (1.0 - lam) * src_onehot


def apply_cutmix(x, onehot, lam, perm, box):
    """x: (B,3,H,W). 사각형 안을 순열로 짝지은 사진의 같은 자리로 바꾸고, 정답은 lam : 1-lam 으로 섞는다."""
    import torch
    p = torch.as_tensor(perm, device=x.device, dtype=torch.long)
    y1, y2, x1, x2 = box
    out = x.clone()
    out[:, :, y1:y2, x1:x2] = x[p][:, :, y1:y2, x1:x2]
    return out, lam * onehot + (1.0 - lam) * onehot[p]

