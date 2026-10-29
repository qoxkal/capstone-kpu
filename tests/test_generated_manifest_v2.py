"""생성본 manifest: 조건 밖 부모, slot 중복·누락, 버전 충돌, provenance, fixture 전용 복사, 시도 한도."""
import copy
import unittest

import v2_fixtures as F

from v2.manifests import V2Manifests, validate_generated


def rows_for(m, parents, k, **over):
    rows = []
    for n, p in enumerate(parents):
        r = m.by_id[p]
        for j in range(1, k):
            row = dict(generated_id=f"g_{n}_{j}", gen_version="dmix_v1", generation_config_hash="a" * 64,
                       parent_original_id=p, slot_j=str(j), attempt="1", gen_seed=str(j), model_name="m",
                       model_sha256="", prompt="", params_json="{}", parent_pixel_sha256=r["pixel_sha256"],
                       pixel_sha256=f"{(n * 100 + j):064x}", qc_auto="pass", qc_human_a="not_reviewed",
                       qc_human_b="accepted", qc_model_agree="", status="accepted", replaced_from="",
                       relative_path=f"x/{n}_{j}.png")
            row.update(over)
            rows.append(row)
    return rows


class GeneratedManifest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, _, man = F.fixture()
        cls.m = V2Manifests(man)
        cls.parents = cls.m.tum_parents("r101", "tum_0050")
        cls.binding = dict(gen_version="dmix_v1", generation_config_hash="a" * 64, subset_id="r101", cond="tum_0050",
                           max_attempts_per_parent_slot=3, max_slot=19,
                           provenance=dict(generator_finetune_original_ids=[], qc_selection_original_ids=[],
                                           pretrained_model_history="unknown"))

    def check(self, rows, binding=None, k=4, fixture_mode=False):
        return validate_generated(rows, binding or self.binding, self.parents, self.m.by_id, k, fixture_mode)

    def test_valid_manifest(self):
        got = self.check(rows_for(self.m, self.parents, 4))
        self.assertEqual(len(got), 50 * 3)

    def test_smaller_k_uses_leading_slots(self):
        got = self.check(rows_for(self.m, self.parents, 10), k=4)
        self.assertEqual(sorted({j for _, j in got}), [1, 2, 3])

    def test_parent_outside_condition(self):
        outsider = self.m.tum_orders["r101"][60]
        oid = f"{self.m.data_version}:train:{outsider}"
        rows = rows_for(self.m, self.parents + [oid], 4)
        with self.assertRaises(ValueError):
            self.check(rows)

    def test_missing_and_duplicate_slots(self):
        rows = rows_for(self.m, self.parents, 4)
        with self.assertRaises(ValueError):
            self.check(rows[:-1])
        dup = copy.deepcopy(rows[0])
        dup["generated_id"] = "other"
        with self.assertRaises(ValueError):
            self.check(rows + [dup])

    def test_gen_version_conflict_and_changed_content(self):
        rows = rows_for(self.m, self.parents, 4)
        rows[0]["gen_version"] = "dmix_v2"
        with self.assertRaises(ValueError):
            self.check(rows)
        rows = rows_for(self.m, self.parents, 4)
        changed = dict(rows[0], pixel_sha256="f" * 64)
        with self.assertRaises(ValueError):
            self.check(rows + [changed])

    def test_provenance_rules(self):
        val_id = self.m.eval_ids("val", "val_select")[0]
        b = copy.deepcopy(self.binding)
        b["provenance"]["qc_selection_original_ids"] = [val_id]
        with self.assertRaises(ValueError):
            self.check(rows_for(self.m, self.parents, 4), b)
        b = copy.deepcopy(self.binding)
        b["provenance"]["generator_finetune_original_ids"] = [f"{self.m.data_version}:train:{self.m.tum_orders['r101'][70]}"]
        with self.assertRaises(ValueError):
            self.check(rows_for(self.m, self.parents, 4), b)
        b = copy.deepcopy(self.binding)
        del b["provenance"]["pretrained_model_history"]
        with self.assertRaises(ValueError):
            self.check(rows_for(self.m, self.parents, 4), b)

    def test_pixel_copy_only_in_fixture_mode(self):
        rows = rows_for(self.m, self.parents, 4)
        for r in rows:
            r["pixel_sha256"] = r["parent_pixel_sha256"]
        with self.assertRaises(ValueError):
            self.check(rows)
        self.check(rows, fixture_mode=True)

    def test_attempt_limits_and_qc_fields(self):
        with self.assertRaises(ValueError):
            self.check(rows_for(self.m, self.parents, 4, attempt="4"))
        b = dict(self.binding, max_attempts_per_parent_slot=0)
        with self.assertRaises(ValueError):
            self.check(rows_for(self.m, self.parents, 4), b)
        with self.assertRaises(ValueError):
            self.check(rows_for(self.m, self.parents, 4, qc_human_a="ok"))
        with self.assertRaises(ValueError):
            self.check(rows_for(self.m, self.parents, 4, qc_auto="fail"))

    def test_binding_slot_capacity(self):
        with self.assertRaises(ValueError):
            self.check(rows_for(self.m, self.parents, 4), dict(self.binding, max_slot=2))


if __name__ == "__main__":
    unittest.main()
