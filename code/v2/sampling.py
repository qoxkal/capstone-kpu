"""plan 순회: 매 순회(pass)마다 섞고, 배치 크기로 자르고, 남는 항목은 버린다(drop_last).

순회 p의 순열은 PCG64(SeedSequence([shuffle_seed, p]))로만 정해진다. 캐시·I/O·정렬이 난수를 소비하지 않으며,
cursor(pass, batch)만 저장하면 resume이 정확히 이어진다. digest는 '이전 digest + 새 바이트'의 SHA256 사슬이라
문자열 하나로 저장·복원된다.
"""
import hashlib

import numpy as np

EMPTY = hashlib.sha256(b"").hexdigest()


def chain(prev_hex, data):
    return hashlib.sha256(bytes.fromhex(prev_hex) + data).hexdigest()


class PlanSampler:
    def __init__(self, n_items, batch_size, shuffle_seed):
        if n_items < batch_size:
            raise ValueError("plan shorter than one batch")
        self.n, self.bs, self.seed = int(n_items), int(batch_size), int(shuffle_seed)
        self.per_pass = self.n // self.bs
        self.pass_idx, self.batch_idx = 0, 0
        self._perm = None
        self.discarded = []              # 순회마다 버린 item 수
        self.discarded_digest = EMPTY    # 버린 item id 사슬 digest

    def _perm_for(self, p):
        return np.random.Generator(np.random.PCG64(np.random.SeedSequence([self.seed, p]))).permutation(self.n)

    def next_batch(self):
        if self._perm is None:
            self._perm = self._perm_for(self.pass_idx)
        lo = self.batch_idx * self.bs
        batch = self._perm[lo:lo + self.bs]
        self.batch_idx += 1
        if self.batch_idx == self.per_pass:
            tail = self._perm[self.per_pass * self.bs:]
            self.discarded.append(int(len(tail)))
            self.discarded_digest = chain(self.discarded_digest, np.asarray(tail, dtype=np.int64).tobytes())
            self.pass_idx += 1
            self.batch_idx = 0
            self._perm = None
        return batch

    def state_dict(self):
        return dict(pass_idx=self.pass_idx, batch_idx=self.batch_idx, discarded=list(self.discarded),
                    discarded_digest=self.discarded_digest, n=self.n, bs=self.bs, seed=self.seed)

    def load_state_dict(self, s):
        if (s["n"], s["bs"], s["seed"]) != (self.n, self.bs, self.seed):
            raise ValueError("sampler state belongs to a different plan/batch/seed")
        self.pass_idx, self.batch_idx = int(s["pass_idx"]), int(s["batch_idx"])
        self.discarded = list(s["discarded"])
        self.discarded_digest = s["discarded_digest"]
        self._perm = None


class ExposureTrace:
    """update마다 사용한 item·증강 파라미터·Mixup을 digest 사슬로 누적하고 원본별 노출과 label 기여량을 센다."""

    def __init__(self):
        self.items = EMPTY
        self.aug = EMPTY
        self.mix = EMPTY
        self.count = {}
        self.contrib = {}

    def add(self, item_ids, original_ids, aug_params, lam=None, perm=None):
        self.items = chain(self.items, np.asarray(item_ids, dtype=np.int64).tobytes())
        self.aug = chain(self.aug, b"".join(np.asarray(a, dtype=np.int64).tobytes() for a in aug_params))
        for oid in original_ids:
            self.count[oid] = self.count.get(oid, 0) + 1
        if lam is None:
            for oid in original_ids:
                self.contrib[oid] = self.contrib.get(oid, 0.0) + 1.0
            return
        self.mix = chain(self.mix, np.asarray([lam], dtype=np.float64).tobytes() + np.asarray(perm, dtype=np.int64).tobytes())
        for i, oid in enumerate(original_ids):
            self.contrib[oid] = self.contrib.get(oid, 0.0) + lam
            other = original_ids[int(perm[i])]
            self.contrib[other] = self.contrib.get(other, 0.0) + (1.0 - lam)

    def add_paste(self, original_ids, lam, box, src_original_ids, on=True):
        """희소 클래스 붙이기 배치: add(lam 없이)로 센 뒤 호출한다. 붙인 면적만큼 기여량을 조각 원본으로 옮기고
        (적용 여부·사각형·lam·조각 원본)을 mix digest 사슬에 더한다."""
        head = np.asarray([int(on), *box], dtype=np.int64).tobytes() + np.asarray([lam], dtype=np.float64).tobytes()
        self.mix = chain(self.mix, head + "|".join(src_original_ids).encode())
        if not on:
            return
        for oid in original_ids:
            self.contrib[oid] = self.contrib.get(oid, 0.0) - (1.0 - lam)
        for oid in src_original_ids:
            self.contrib[oid] = self.contrib.get(oid, 0.0) + (1.0 - lam)

    def state_dict(self):
        return dict(items=self.items, aug=self.aug, mix=self.mix, count=dict(self.count), contrib=dict(self.contrib))

    def load_state_dict(self, s):
        self.items, self.aug, self.mix = s["items"], s["aug"], s["mix"]
        self.count, self.contrib = dict(s["count"]), dict(s["contrib"])

    def summary(self, tum_ids):
        tc = [self.count.get(o, 0) for o in tum_ids]
        return dict(item_trace_digest=self.items, augment_trace_digest=self.aug, mixup_trace_digest=self.mix,
                    tum_exposure=dict(n=len(tum_ids), total=int(sum(tc)), min=int(min(tc)) if tc else 0,
                                      max=int(max(tc)) if tc else 0),
                    total_exposure=int(sum(self.count.values())))
