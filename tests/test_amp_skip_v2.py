"""AMP skip 정책: 상한 설정(프로토콜 해시 밖), 허용 경계, skip이 있는 run 레코드의 검사. (torch 없이 돈다)

train.py의 skip 분기는 CUDA fp16에서만 실행되므로 CPU 테스트로는 닿지 않는다.
판단 로직(amp_skip_allowed)과 레코드 검사(validate_run)를 여기서 확인하고, 분기 자체는 GPU smoke로 확인한다.
"""
import copy
import json
import os
import unittest

import v2_fixtures as F
import v2_records as R

from v2.config import AMP_SKIP_POLICY, amp_skip_allowed, amp_skip_cap, amp_skip_policy_caps, check_amp_skip_cap, load_protocol
from v2.results import validate_run


class Cap(unittest.TestCase):
    def test_policy_file_shape(self):
        with open(AMP_SKIP_POLICY, encoding="utf-8") as f:
            pol = json.load(f)
        self.assertEqual(amp_skip_cap(), check_amp_skip_cap(pol["max_skips"]))
        self.assertIn(pol["status"], ("proposed", "agreed"))
        self.assertTrue(pol["history"])
        self.assertEqual(pol["history"][-1]["max_skips"], pol["max_skips"])  # 값을 바꾸면 이력도 남긴다

    def test_missing_file_is_strict(self):
        self.assertEqual(amp_skip_cap(os.path.join(F.ROOT, "configs", "does_not_exist.json")), 0)

    def test_boundaries(self):
        self.assertFalse(amp_skip_allowed(1, 0))   # 상한 0 = 기존 strict: 첫 skip에서 invalid
        self.assertTrue(amp_skip_allowed(1, 1))
        self.assertFalse(amp_skip_allowed(2, 1))
        self.assertTrue(amp_skip_allowed(10, 10))
        self.assertFalse(amp_skip_allowed(11, 10))

    def test_bad_caps_rejected(self):
        for bad in (-1, True, "10", 1.5, None):
            with self.assertRaises(ValueError):
                check_amp_skip_cap(bad)
            with self.assertRaises(ValueError):
                amp_skip_allowed(1, bad)

    def test_cap_is_outside_protocol_hash(self):
        """상한은 프로토콜 파일에 없어야 한다 (있으면 해시가 바뀌어 기존 run과 짝 비교가 안 된다)."""
        for name in ("protocol_p2.json", "protocol_p2_cos.json"):
            with open(os.path.join(F.ROOT, "configs", name), encoding="utf-8") as f:
                self.assertNotIn("max_skips", f.read())
        _, h = load_protocol(os.path.join(F.ROOT, "configs", "protocol_p2.json"))
        self.assertEqual(h, "eda76245beca8818dbb7c34e29451292ae7b822d0222cc17cf60838994e57f09")


class RecordCheck(unittest.TestCase):
    def skipped_record(self, n=2, max_skips=10, updates=None):
        rec = R.base_record()
        rec["protocol"].update(successful_updates=4200, skipped_steps=n, attempted_steps=4200 + n)
        rec["provenance"]["amp_skips"] = dict(max_skips=max_skips, source="cli",
                                              updates=list(range(n)) if updates is None else updates)
        return rec

    def test_skip_free_record_unchanged(self):
        self.assertEqual(validate_run(R.base_record()), [])

    def test_allowed_skips_pass(self):
        self.assertEqual(validate_run(self.skipped_record(2)), [])
        self.assertEqual(validate_run(self.skipped_record(10, max_skips=10)), [])

    def test_skips_without_record_fail(self):
        rec = self.skipped_record(2)
        del rec["provenance"]["amp_skips"]
        self.assertTrue(any("amp_skips" in e for e in validate_run(rec)))

    def test_update_list_must_match_count(self):
        self.assertTrue(any("amp_skips" in e for e in validate_run(self.skipped_record(2, updates=[5]))))

    def test_over_cap_fails(self):
        self.assertTrue(any("max_skips" in e for e in validate_run(self.skipped_record(3, max_skips=2))))

    def test_measurement_cap_rejected(self):
        """상한 50으로 실측한 run은 (skip이 0번이어도) 본 결과로 통과하지 못한다."""
        self.assertNotIn(50, amp_skip_policy_caps())
        for n in (0, 3):
            rec = self.skipped_record(n, max_skips=50)
            self.assertTrue(any("max_skips" in e and "policy" in e for e in validate_run(rec)))

    def test_policy_values_accepted(self):
        for cap in amp_skip_policy_caps():
            self.assertEqual(validate_run(self.skipped_record(0, max_skips=cap)), [])

    def test_attempted_must_add_up(self):
        rec = self.skipped_record(2)
        rec["protocol"]["attempted_steps"] = 4200
        self.assertTrue(any("attempted_steps" in e for e in validate_run(rec)))

    def test_invalid_amp_skip_record_not_affected(self):
        """첫 skip에서 끝난 기존 invalid run (successful < total, skipped 1)은 이 검사를 받지 않는다."""
        rec = copy.deepcopy(R.base_record())
        rec["status"] = "invalid_amp_skip"
        rec["protocol"].update(successful_updates=9, attempted_steps=10, skipped_steps=1)
        rec["failure"] = dict(reason="amp_overflow_skip", update=9, scale_before=65536.0)
        self.assertFalse(any("amp_skips" in e or "attempted_steps" in e for e in validate_run(rec)))


if __name__ == "__main__":
    unittest.main()
