"""노출 계획: 길이 8000+kn, x1=A, B/C 같은 plan·같은 slot 순서, drop_last 순회."""
import os
import shutil
import tempfile
import unittest

import numpy as np
import v2_fixtures as F

from v2.data import PlanImages
from v2.manifests import V2Manifests
from v2.plans import build_plan, class_counts, plan_csv_text, read_plan_csv
from v2.sampling import PlanSampler

plan_tool = F.load_tool("build_exposure_plan")


class ExposurePlan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp, cls.deliv, cls.man = F.fixture()
        cls.m = V2Manifests(cls.man)

    def test_lengths(self):
        for k in (1, 2, 4, 10, 20):
            for n, cond in ((10, "tum_0010"), (50, "tum_0050"), (500, "tum_0500")):
                meta, rows = build_plan(self.m, "r101", cond, k)
                self.assertEqual(len(rows), 8000 + k * n)
                tum_slots = {}
                for r in rows:
                    if r["class_id"] == 8:
                        tum_slots.setdefault(r["original_id"], []).append(r["slot_j"])
                    else:
                        self.assertEqual(r["slot_j"], 0)
                self.assertTrue(all(v == list(range(k)) for v in tum_slots.values()))
        with self.assertRaises(ValueError):
            build_plan(self.m, "r101", "balanced_1000", 2)
        with self.assertRaises(ValueError):
            build_plan(self.m, "r101", "tum_0050", 3)

    def test_x1_equals_A_plan_and_counts(self):
        meta, rows = build_plan(self.m, "r101", "tum_0050", 1)
        self.assertEqual([r["original_id"] for r in rows], self.m.train_ids("r101", "tum_0050"))
        _, rows4 = build_plan(self.m, "r101", "tum_0050", 4)
        self.assertEqual(class_counts(rows4, "unique")[8], 50)
        self.assertEqual(class_counts(rows4, "items")[8], 200)

    def test_B_and_C_share_plan_and_item_order(self):
        _, rows = build_plan(self.m, "r101", "tum_0050", 4)
        gen_map = {(r["original_id"], r["slot_j"]): dict(generated_id=f"g{r['item_id']}")
                   for r in rows if r["slot_j"] > 0}
        b = PlanImages(rows, "orig", None)
        c = PlanImages(rows, "gen", gen_map)
        self.assertEqual(b.original, c.original)
        self.assertTrue(np.array_equal(b.labels, c.labels))
        diff = [i for i in range(len(rows)) if b.item_keys[i] != c.item_keys[i]]
        self.assertTrue(all(rows[i]["slot_j"] > 0 for i in diff))
        self.assertEqual(len(diff), 150)

    def test_sampler_drop_last_and_resume(self):
        s1, s2 = PlanSampler(100, 16, 7), PlanSampler(100, 16, 7)
        a = [s1.next_batch().tolist() for _ in range(13)]  # 2순회 + 1배치 (6배치/순회, 4개 버림)
        self.assertEqual(s1.discarded, [4, 4])
        for _ in range(7):
            s2.next_batch()
        st = s2.state_dict()
        s3 = PlanSampler(100, 16, 7)
        s3.load_state_dict(st)
        rest = [s3.next_batch().tolist() for _ in range(6)]
        self.assertEqual(a[7:], rest)
        self.assertEqual(s3.discarded_digest, s1.discarded_digest)
        seen = set(sum(a[:6], []))
        self.assertEqual(len(seen), 96)  # 한 순회 안에서 중복 없음

    def test_plan_tool_and_hash(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        out = os.path.join(tmp, "r101_tum_0050_x04")
        plan_tool.main(["--manifests", self.man, "--subset", "r101", "--cond", "tum_0050", "--exposure", "4", "--out", out])
        import json
        meta = json.load(open(out + ".json"))
        rows = read_plan_csv(out + ".csv", meta)
        self.assertEqual(len(rows), 8200)
        with open(out + ".csv", "a") as f:
            f.write("8200,8,x,0\n")
        with self.assertRaises(ValueError):
            read_plan_csv(out + ".csv", meta)
        with self.assertRaises(SystemExit):
            plan_tool.main(["--manifests", self.man, "--subset", "r101", "--cond", "tum_0050", "--exposure", "4", "--out", out])
        self.assertTrue(plan_csv_text(rows).startswith("item_id,class_id,original_id,slot_j"))


if __name__ == "__main__":
    unittest.main()
