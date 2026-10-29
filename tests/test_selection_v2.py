"""선택 잠금: test 지표를 읽지 않음, 동점 규칙, 불완전 후보 제외, guard, 유효 후보 없음, 잠금 불변."""
import copy
import json
import os
import shutil
import tempfile
import unittest

import v2_fixtures as F
import v2_records as R

from v2.selection import select, validation_view

REG = json.load(open(os.path.join(F.ROOT, "configs", "comparisons_v2.json"), encoding="utf-8"))
SEL = REG["selections"]["k_star"]
SEEDS = REG["seeds"]["selection"]
select_tool = F.load_tool("select_v2")


def views(spec):
    """spec: {k: (tum_f1, non_tum)}  + A control."""
    out = [validation_view(R.base_record(seed=s, val_tum_f1=0.6, val_non=0.95)) for s in SEEDS]
    for k, (f1, non) in spec.items():
        out += [validation_view(R.base_record(seed=s, source="gen", k=k, val_tum_f1=f1, val_non=non)) for s in SEEDS]
    return out


class Selection(unittest.TestCase):
    def test_picks_best_and_ties_to_small_k(self):
        r = select(views({2: (0.7, 0.95), 4: (0.8, 0.95), 10: (0.8, 0.95), 20: (0.75, 0.95)}), SEL, SEEDS)
        self.assertEqual(r["selected"]["exposure"], 4)

    def test_guard_excludes(self):
        r = select(views({2: (0.7, 0.95), 4: (0.9, 0.93), 10: (0.6, 0.95), 20: (0.6, 0.95)}), SEL, SEEDS)
        self.assertEqual(r["selected"]["exposure"], 2)
        c4 = next(c for c in r["candidates"] if c["exposure"] == 4)
        self.assertEqual(c4["reason"], "guard_violation")

    def test_incomplete_candidate_and_no_eligible(self):
        v = views({2: (0.7, 0.95), 4: (0.9, 0.95), 10: (0.6, 0.95), 20: (0.6, 0.95)})
        v = [x for x in v if not (x["exposure"] == 4 and x["seed"] == 55)]
        r = select(v, SEL, SEEDS)
        self.assertEqual(r["selected"]["exposure"], 2)
        r = select(views({2: (0.9, 0.5), 4: (0.9, 0.5), 10: (0.9, 0.5), 20: (0.9, 0.5)}), SEL, SEEDS)
        self.assertIsNone(r["selected"])

    def test_test_metrics_are_never_read(self):
        rec = R.base_record(seed=11, source="gen", k=2)
        rec2 = copy.deepcopy(rec)
        rec2["assessments"] = [dict(metrics=dict(tum_f1=1.0, macro_f1=1.0))]
        self.assertEqual(validation_view(rec), validation_view(rec2))
        self.assertNotIn("assessments", validation_view(rec2))

    def test_lock_is_immutable(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        res = os.path.join(tmp, "results")
        for s in SEEDS:
            R.write_run(res, R.base_record(seed=s))
            for k, f1 in ((2, 0.7), (4, 0.8), (10, 0.6), (20, 0.6)):
                R.write_run(res, R.base_record(seed=s, source="gen", k=k, val_tum_f1=f1))
        comp = os.path.join(F.ROOT, "configs", "comparisons_v2.json")
        out = os.path.join(tmp, "lock.json")
        lock = select_tool.main(["--selection", "k_star", "--comparisons", comp, "--results", res, "--out", out])
        self.assertEqual(lock["selected"]["exposure"], 4)
        select_tool.main(["--selection", "k_star", "--comparisons", comp, "--results", res, "--out", out])  # 같으면 통과
        R.write_run(res, R.base_record(seed=11, source="gen", k=20, val_tum_f1=0.99, code="c9"))  # 입력이 바뀜
        with self.assertRaises(SystemExit):
            select_tool.main(["--selection", "k_star", "--comparisons", comp, "--results", res, "--out", out])


if __name__ == "__main__":
    unittest.main()
