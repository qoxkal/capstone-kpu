"""PathMNIST-224 (TUM 희소 실험본) 로딩 + GPU 위 전처리.

폴더 구조 (ImageFolder 방식, 클래스 폴더 이름의 숫자 접두사 = 공식 클래스 ID):
  <root>/conditions/<cond>/{train,val,test}/<00_ADI ... 08_TUM>/*.png
이미지를 한 번에 디코딩해 uint8 텐서로 GPU에 올려 두고 배치를 인덱싱한다
(학습 루프에서는 디스크/NAS 접근이 없다).
"""
import os

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

CLASS_NAMES = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]
NUM_CLASSES = 9
TUM = 8  # 희소 처리된 보호 클래스


class PNGFolder(Dataset):
    def __init__(self, root):
        self.items = []
        for cname in sorted(os.listdir(root)):
            cdir = os.path.join(root, cname)
            if not os.path.isdir(cdir):
                continue
            cid = int(cname.split("_")[0])
            for fn in sorted(os.listdir(cdir)):
                if fn.lower().endswith(".png"):
                    self.items.append((os.path.join(cdir, fn), cid))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, y = self.items[i]
        img = np.array(Image.open(p).convert("RGB"), dtype=np.uint8)
        return torch.from_numpy(img), y


def load_split(root, device, workers=8):
    """폴더 하나 -> (uint8 (N,H,W,3) GPU 텐서, int64 라벨 텐서)."""
    ds = PNGFolder(root)
    dl = DataLoader(ds, batch_size=256, shuffle=False, num_workers=workers)
    xs, ys = [], []
    for x, y in dl:
        xs.append(x.to(device))
        ys.append(y)
    X = torch.cat(xs)
    Y = torch.cat(ys).to(device)
    return X, Y


def load_condition(data_root, cond, device, workers=8):
    base = os.path.join(data_root, "conditions", cond)
    out = {}
    for split in ("train", "val", "test"):
        out[split] = load_split(os.path.join(base, split), device, workers)
    return out


def fake_condition(device, size=28, seed=0):
    """서버에서 코드 점검용 (진짜 데이터 없이). 9클래스, TUM만 적게."""
    rng = np.random.RandomState(seed)
    out = {}
    for split, per in (("train", 40), ("val", 20), ("test", 20)):
        y = np.repeat(np.arange(NUM_CLASSES), per)
        if split == "train":
            y = y[~((y == TUM) & (np.arange(len(y)) % 40 >= 5))]  # TUM 5장만
        x = rng.randint(0, 256, size=(len(y), size, size, 3), dtype=np.uint8)
        out[split] = (torch.from_numpy(x).to(device), torch.from_numpy(y.astype(np.int64)).to(device))
    return out


def class_counts(y, num_classes=NUM_CLASSES):
    return np.bincount(y.cpu().numpy(), minlength=num_classes).tolist()


def prepare_batch(xb_uint8, img_size, device, augment=False, rot90=False):
    """uint8 (B,H,W,3) -> 정규화된 float (B,3,img_size,img_size). 검증/테스트는 augment=False."""
    x = xb_uint8.permute(0, 3, 1, 2).float().div_(255.0)
    if x.shape[-1] != img_size:
        x = F.interpolate(x, size=(img_size, img_size), mode="bilinear", align_corners=False)
    if augment:  # 기본 증강: 수평/수직 반전 각각 p=0.5
        b = x.shape[0]
        m = torch.rand(b, device=device) < 0.5
        x = torch.where(m[:, None, None, None], x.flip(3), x)
        m = torch.rand(b, device=device) < 0.5
        x = torch.where(m[:, None, None, None], x.flip(2), x)
        if rot90:  # 0/90/180/270도 중 무작위 하나 (정사각형 이미지)
            k = torch.randint(0, 4, (b,), device=device)
            out = x.clone()
            for r in (1, 2, 3):
                sel = k == r
                if sel.any():
                    out[sel] = torch.rot90(x[sel], r, dims=(2, 3))
            x = out
    mean = torch.tensor(MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=device).view(1, 3, 1, 1)
    return (x - mean) / std
