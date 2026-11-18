"""상수, 정규 JSON 직렬화, 해시, 식별자 규칙. (표준 라이브러리만 사용)

모든 v2 모듈은 클래스 순서·해시·ID를 이 파일에서만 가져온다. 다른 곳에서 다시 계산하지 않는다.
"""
import hashlib
import json
import math
import os
import re
import tempfile

CLASS_NAMES = ("ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM")
CLASS_FOLDERS = tuple(f"{i:02d}_{n}" for i, n in enumerate(CLASS_NAMES))
NUM_CLASSES = 9
TUM = 8
NORM = 6
NON_TUM = tuple(range(8))
SPLITS = ("train", "val", "test")
TUM_BUDGETS = (10, 50, 100, 200, 500)
CONDITIONS = ("tum_0010", "tum_0050", "tum_0100", "tum_0200", "tum_0500", "balanced_1000")
# 희소 클래스 돌리기 (11/10 교수님 제안): TUM 대신 다른 클래스 하나를 50장으로 줄인 조건. TUM은 기존 tum_0050을 쓴다.
# 기존 TUM 조건 목록(CONDITIONS)과 그 데이터 도구·링크 폴더는 그대로 두고, 학습·결과 검사만 ALL_CONDITIONS를 받는다.
RARE_BUDGET = 50
RARE_CONDITIONS = tuple(f"{n.lower()}_{RARE_BUDGET:04d}" for n in CLASS_NAMES[:TUM])
ALL_CONDITIONS = CONDITIONS + RARE_CONDITIONS
EXPOSURES = (1, 2, 4, 10, 20)
VAL_ROLES = ("val_select", "val_cal", "val_feedback")
METHODS = ("ce", "wce", "cb", "ce_drw", "ldam_drw", "arce", "balanced_softmax")
SAMPLE_SOURCES = ("orig", "gen")
SUBSET_RE = re.compile(r"^r\d{3}$")


def canonical_json(obj):
    """정렬된 키, 공백 없는 UTF-8 JSON. NaN/Infinity는 거부한다."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def sha256_bytes(b):
    return hashlib.sha256(b).hexdigest()


def sha256_json(obj):
    return sha256_bytes(canonical_json(obj).encode("utf-8"))


def sha256_file(path, chunk=8 * 1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def original_id(data_version, split, source_index):
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}: {split!r}")
    if int(source_index) < 0:
        raise ValueError("source_index must be >= 0")
    return f"{data_version}:{split}:{int(source_index)}"


def parse_original_id(oid):
    parts = oid.split(":")
    if len(parts) != 3 or parts[1] not in SPLITS or not parts[2].isdigit():
        raise ValueError(f"not an original_id: {oid!r}")
    return parts[0], parts[1], int(parts[2])


def cond_n(cond):
    """조건 이름 -> 희소 클래스 장수 (tum_0050 -> 50, str_0050 -> 50). balanced_1000 -> 1000."""
    if cond == "balanced_1000":
        return 1000
    m = re.fullmatch(r"[a-z]+_(\d{4})", cond or "")
    if not m or cond not in ALL_CONDITIONS:
        raise ValueError(f"unknown condition: {cond!r} (allowed {ALL_CONDITIONS})")
    return int(m.group(1))


def rare_class(cond):
    """조건의 희소 클래스 번호. tum_* -> TUM(8), str_0050 -> STR(7). balanced_1000은 희소 클래스가 없어 TUM으로 본다
    (모든 클래스 1,000장이라 어느 클래스로 봐도 학습 목록이 같다)."""
    cond_n(cond)
    if cond == "balanced_1000" or cond.startswith("tum_"):
        return TUM
    return CLASS_NAMES.index(cond.split("_")[0].upper())


def scientific_condition(cond):
    """balanced_1000은 subset과 무관한 공통 참조선이므로 과학적 조건 ID를 pool1000으로 정규화한다."""
    return "pool1000" if cond == "balanced_1000" else cond


def exposure_label(k):
    if int(k) not in EXPOSURES:
        raise ValueError(f"exposure k must be one of {EXPOSURES}: {k!r}")
    return f"x{int(k):02d}"


def check_subset_id(s):
    if not SUBSET_RE.match(s or ""):
        raise ValueError(f"subset_id must look like r011/r101: {s!r}")
    return s


def treatment_label(sample_source, k, mixup, cutmix=False, cutmix_source="batch", bs_counts="unique"):
    """A/B/C/D(+CM) 표시 이름. method(loss)를 덮어쓰지 않는다. CM은 CutMix(원본, exposure 1).
    CMO는 조각을 그 run의 희소 클래스 원본에서 가져오는 CutMix(희소 클래스 붙이기, CMO 방식).
    CMOadj는 CMO + Balanced Softmax 보정 장수를 실제 정답 양(cmo_effective_counts)으로 바꾼 것.
    CMS는 같은 클래스의 다른 학습 사진에서 조각을 가져오는 CutMix(정답은 섞이지 않음)."""
    if cutmix:
        if cutmix_source == "same":
            return f"CMS_x{int(k)}"
        if cutmix_source == "rare":
            return f"CMO{'adj' if bs_counts == 'effective' else ''}_x{int(k)}"
        return f"CM_x{int(k)}"
    if sample_source == "gen":
        return f"C_x{int(k)}" + ("+mixup" if mixup else "")
    if mixup:
        return f"D_x{int(k)}"
    return "A" if int(k) == 1 else f"B_x{int(k)}"


def check_finite_tree(obj, path="$"):
    """JSON으로 내보낼 값에 NaN/Infinity가 없는지 검사한다."""
    if isinstance(obj, float) and not math.isfinite(obj):
        raise ValueError(f"non-finite number at {path}")
    if isinstance(obj, dict):
        for k, v in obj.items():
            check_finite_tree(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            check_finite_tree(v, f"{path}[{i}]")
    return obj


def atomic_write_text(path, text):
    """같은 디렉터리의 임시 파일에 쓴 뒤 os.replace. 중간에 실패해도 기존 파일은 그대로다."""
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp-", dir=d)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def write_json(path, obj, indent=1):
    check_finite_tree(obj)
    atomic_write_text(path, json.dumps(obj, ensure_ascii=False, indent=indent, allow_nan=False, sort_keys=False) + "\n")


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
