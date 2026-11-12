"""평가 이미지를 흑백으로 바꿔 보는 보기(view). 학습에는 쓰지 않는다 (색 단서 확인용 평가 전용).

ITU-R BT.601 밝기 Y = 0.299 R + 0.587 G + 0.114 B 를 반올림해 3채널에 똑같이 넣는다.
모델 입력 정규화(mean/std)는 원래대로 to_input에서 한다.
"""
import numpy as np

LUMA = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def to_gray_u8(x_u8):
    """(N,H,W,3) uint8 -> (N,H,W,3) uint8 흑백."""
    x = np.asarray(x_u8)
    if x.dtype != np.uint8 or x.ndim != 4 or x.shape[-1] != 3:
        raise ValueError(f"(N,H,W,3) uint8 이 필요합니다: {x.dtype} {x.shape}")
    y = np.rint(x.astype(np.float32) @ LUMA).clip(0, 255).astype(np.uint8)
    return np.repeat(y[..., None], 3, axis=-1)


class GrayView:
    """EvalImages처럼 batches(bs)를 주되 흑백으로 바꿔 준다. ids·labels는 원본과 같다."""

    def __init__(self, ev):
        self.ev = ev
        self.ids = ev.ids
        self.labels = ev.labels

    def batches(self, bs):
        for xb in self.ev.batches(bs):
            yield to_gray_u8(xb)
