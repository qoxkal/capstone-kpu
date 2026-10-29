"""난수 스트림: init / shuffle / augment / mixup 을 학습 시드에서 따로 파생한다.

- init: torch 전역 RNG를 fork한 문맥 안에서만 모델을 만든다 (다른 스트림에 영향 없음).
- shuffle: v2.sampling.PlanSampler가 순회 번호로 순열을 만든다 (상태 저장 불필요).
- augment, mixup: NumPy Generator. 상태(dict)를 체크포인트에 저장·복원한다.
"""
import contextlib
import hashlib

import numpy as np

from v2.config import derive_seed


def numpy_stream(seed, stream):
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence(derive_seed(seed, stream))))


def stream_seeds(seed):
    return {s: derive_seed(seed, s) for s in ("init", "shuffle", "augment", "mixup")}


@contextlib.contextmanager
def init_context(seed):
    """모델 생성용. 문맥을 벗어나면 torch 전역 RNG는 원래 상태로 돌아간다."""
    import torch
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(derive_seed(seed, "init"))
        yield


def state_hash(model):
    """모델 state_dict(정렬된 키, 텐서 바이트)의 SHA256. 초기 상태·체크포인트 비교용."""
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(str(tuple(v.shape)).encode())
        h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def generator_state(g):
    return g.bit_generator.state


def set_generator_state(g, s):
    g.bit_generator.state = s
