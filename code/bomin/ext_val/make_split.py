"""공식 test(CRC-VAL-HE-7K, 7,180장)를 클래스별로 반씩 나눠 ext_val / ext_test 목록을 만든다.

왜: 공식 val은 train과 같은 출처라 CE부터 TUM F1이 95% 수준으로 높게 나온다(천장 효과).
    출처가 다른 데이터에서 방법 차이를 보려면 그 일부를 검증 용도로 써야 하고, 나머지는 끝까지 열지 않는 test로 남긴다.
규칙: 클래스별 source_index 오름차순 -> numpy PCG64(SeedSequence([SEED, class_id])) 순열 -> 앞 floor(N/2)장 = ext_val, 나머지 = ext_test.
      (val_roles.json과 같은 방식). 결과 파일은 이미지 번호 목록뿐이라 공개해도 된다.
사용 (어디서든, 데이터 이미지 불필요): python code/bomin/ext_val/make_split.py
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(REPO, "code"))

from v2.ids import NUM_CLASSES, sha256_json  # noqa: E402
from v2.manifests import V2Manifests  # noqa: E402

SEED = 20261102
OUT = os.path.join(HERE, "ext_split.json")


def main():
    m = V2Manifests(os.path.join(REPO, "data_manifests", "pm224_v2_p11"))
    rows = m.legacy["rows"]["test"]
    ext_val, ext_test, counts = [], [], []
    for c in range(NUM_CLASSES):
        idx = sorted(r["source_index"] for r in rows if r["class_id"] == c)
        perm = np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED, c]))).permutation(len(idx))
        k = len(idx) // 2
        ext_val += [idx[i] for i in perm[:k]]
        ext_test += [idx[i] for i in perm[k:]]
        counts.append([k, len(idx) - k])
    ext_val, ext_test = sorted(ext_val), sorted(ext_test)
    assert not set(ext_val) & set(ext_test) and len(ext_val) + len(ext_test) == len(rows)
    out = dict(record_kind="ext_split", data_version=m.data_version, source_split="test",
               test_eval_hash=m.eval_hash("test"), seed=SEED,
               rule="per class: sorted source_index, PCG64(SeedSequence([seed, class_id])) permutation, first floor(N/2) -> ext_val",
               class_counts_val_test=counts, ext_val=ext_val, ext_test=ext_test)
    out["ext_val_hash"] = sha256_json(ext_val)
    out["ext_test_hash"] = sha256_json(ext_test)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(f"ext_val {len(ext_val)} / ext_test {len(ext_test)} -> {OUT}")
    print("class counts (val, test):", counts)


if __name__ == "__main__":
    main()
