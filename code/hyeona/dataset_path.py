import os
import numpy as np
from PIL import Image

# PathMNIST-224 (TUM 희소 실험용). 경로는 환경변수 PATHMNIST_ROOT, PATHMNIST_CACHE 로 지정
ROOT = os.environ.get("PATHMNIST_ROOT", "<PathMNIST-224 TUM seed11 폴더>")  # 실제 경로는 환경변수로 지정 (서버 경로는 저장소에 넣지 않음)
CACHE = os.environ.get("PATHMNIST_CACHE", "<npy 캐시 폴더>")
NUM_CLASSES = 9
TUM = 8  # 08_TUM

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

def _list_images(folder):
    """ImageFolder와 같은 규칙: 클래스 폴더 이름 순서 = 라벨 0~8"""
    classes = sorted(d for d in os.listdir(folder) if os.path.isdir(os.path.join(folder, d)))
    assert len(classes) == NUM_CLASSES and classes[TUM] == "08_TUM", classes
    paths, labels = [], []
    for ci, c in enumerate(classes):
        cdir = os.path.join(folder, c)
        for fn in sorted(os.listdir(cdir)):
            if fn.lower().endswith(".png"):
                paths.append(os.path.join(cdir, fn))
                labels.append(ci)
    return paths, np.array(labels, dtype=np.int64)

def load_split(cond, split):
    """PNG를 한 번만 읽어서 uint8 배열로 저장해 두고, 다음부터는 그 파일을 읽음.
    반환: x (N,224,224,3) uint8, y (N,) int64"""
    os.makedirs(CACHE, exist_ok=True)
    fx = f"{CACHE}/{cond}_{split}_x.npy"
    fy = f"{CACHE}/{cond}_{split}_y.npy"
    if os.path.isfile(fx) and os.path.isfile(fy):
        return np.load(fx), np.load(fy)
    paths, labels = _list_images(f"{ROOT}/conditions/{cond}/{split}")
    x = np.empty((len(paths), 224, 224, 3), dtype=np.uint8)
    for i, p in enumerate(paths):
        with Image.open(p) as im:
            x[i] = np.asarray(im.convert("RGB"))
    np.save(fy, labels)
    np.save(fx, x)
    return x, labels

def get_class_counts(y):
    return np.bincount(y, minlength=NUM_CLASSES)
