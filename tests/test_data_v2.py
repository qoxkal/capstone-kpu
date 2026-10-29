"""데이터 v2: 전달본 import, 부분집합·포함 관계, 비TUM 고정, val 역할, 손상 입력 거부, 링크, 캐시."""
import csv
import json
import os
import shutil
import tempfile
import unittest

import v2_fixtures as F

from v2.ids import CONDITIONS, TUM
from v2.manifests import (MissingAssets, V2Manifests, check_val_roles, make_tum_order, read_legacy)

build_data = F.load_tool("build_data_v2")
check_data = F.load_tool("check_data_v2")


def symlinks_supported(tmp):
    try:
        os.symlink(tmp, os.path.join(tmp, "_probe"), target_is_directory=True)
        os.remove(os.path.join(tmp, "_probe"))
        return True
    except (OSError, NotImplementedError):
        return False


class DataV2(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp, cls.deliv, cls.man = F.fixture()
        cls.m = V2Manifests(cls.man)

    def test_r011_is_delivered_order(self):
        sel = json.load(open(os.path.join(self.deliv, "selection_indices.json")))
        self.assertEqual(self.m.tum_orders["r011"], sel["8"])

    def test_nesting_and_fixed_nontum_in_every_subset(self):
        base = None
        for s in self.m.tum_orders:
            prev = set()
            for cond, n in (("tum_0010", 10), ("tum_0050", 50), ("tum_0100", 100), ("tum_0200", 200),
                            ("tum_0500", 500), ("balanced_1000", 1000)):
                ids = self.m.train_ids(s, cond)
                tum = {i for i in ids if self.m.label(i) == TUM}
                non = [i for i in ids if self.m.label(i) != TUM]
                self.assertEqual(len(tum), n)
                self.assertTrue(prev <= tum, f"{s} {cond}")
                prev = tum
                base = base or non
                self.assertEqual(non, base, "non-TUM set and order must be identical everywhere")

    def test_new_subsets_are_permutations_and_differ(self):
        sel = {int(k): v for k, v in json.load(open(os.path.join(self.deliv, "selection_indices.json"))).items()}
        r101 = make_tum_order(sel, "r101")
        self.assertEqual(sorted(r101), sorted(sel[TUM]))
        self.assertNotEqual(r101, make_tum_order(sel, "r102"))
        self.assertEqual(r101, self.m.tum_orders["r101"])
        with self.assertRaises(ValueError):
            make_tum_order(sel, "r012")  # r0xx는 전달본 순서 전용

    def test_overlap_report_symmetric(self):
        rows = list(csv.DictReader(open(os.path.join(self.man, "overlap_report.csv"))))
        d = {(r["n"], r["subset_a"], r["subset_b"]): r["shared"] for r in rows}
        for (n, a, b), v in d.items():
            self.assertEqual(d[(n, b, a)], v)

    def test_val_roles_partition(self):
        val = [r["source_index"] for r in self.m.legacy["rows"]["val"]]
        check_val_roles(self.m.val_roles, val)
        for c in range(9):  # 역할마다 모든 클래스의 양성이 있다
            for role in self.m.val_roles:
                self.assertTrue(any(self.m.label(i) == c for i in self.m.eval_ids("val", role)))
        bad = dict(self.m.val_roles, val_cal=self.m.val_roles["val_cal"] + self.m.val_roles["val_select"][:1])
        with self.assertRaises(ValueError):
            check_val_roles(bad, val)

    def test_test_ids_fixed_and_patient_status(self):
        self.assertEqual(len(self.m.eval_ids("test")), 72)
        self.assertFalse(json.load(open(os.path.join(self.man, "val_roles.json")))["patient_independence_verified"])
        with self.assertRaises(ValueError):
            self.m.eval_ids("test", "val_select")

    def test_logic_check_passes(self):
        check_data.check_logic(self.m)

    def _corrupt(self, fn):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        d = os.path.join(tmp, "deliv")
        shutil.copytree(self.deliv, d, ignore=shutil.ignore_patterns("pool"))
        fn(d)
        return d

    def test_rejects_wrong_label_alias_and_duplicates(self):
        def wrong_name(d):
            p = os.path.join(d, "manifests", "val_pool.csv")
            t = open(p).read().replace("adipose", "fat", 1)
            open(p, "w").write(t)
        with self.assertRaises(ValueError):
            read_legacy(self._corrupt(wrong_name))

        def renamed_col(d):
            p = os.path.join(d, "manifests", "test_pool.csv")
            t = open(p).read().replace("source_index", "index", 1)
            open(p, "w").write(t)
        with self.assertRaises(ValueError):
            read_legacy(self._corrupt(renamed_col))

        def dup_row(d):
            p = os.path.join(d, "manifests", "test_pool.csv")
            lines = open(p).read().splitlines()
            open(p, "w").write("\n".join(lines + [lines[1]]) + "\n")
        with self.assertRaises(ValueError):
            read_legacy(self._corrupt(dup_row))

        def bad_selection(d):
            p = os.path.join(d, "selection_indices.json")
            s = json.load(open(p))
            s["8"][0], s["8"][1] = s["8"][1], s["8"][0]  # 순위가 manifest와 어긋남
            json.dump(s, open(p, "w"))
        with self.assertRaises(ValueError):
            read_legacy(self._corrupt(bad_selection))

    def test_missing_assets_is_blocked_not_faked(self):
        with self.assertRaises(MissingAssets):
            read_legacy(tempfile.mkdtemp())

    def test_stale_manifest_detected(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        man = os.path.join(tmp, "m")
        shutil.copytree(self.man, man)
        p = os.path.join(man, "subsets", "r101", "tum_order.json")
        rec = json.load(open(p))
        rec["tum_source_indices"][0], rec["tum_source_indices"][1] = rec["tum_source_indices"][1], rec["tum_source_indices"][0]
        json.dump(rec, open(p, "w"))
        with self.assertRaises(ValueError):
            V2Manifests(man)

    def test_build_refuses_overwrite_and_verifies(self):
        with self.assertRaises(SystemExit):
            build_data.main(["build", "--legacy-dir", self.deliv, "--out", self.man, "--image-size", "8"])
        build_data.main(["build", "--legacy-dir", self.deliv, "--out", self.man, "--image-size", "8", "--verify-existing"])

    def test_pixel_check_detects_corruption(self):
        check_data.check_files(self.m, self.deliv, pixels=True, sample=50)
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        pool = os.path.join(tmp, "deliv")
        shutil.copytree(self.deliv, pool)
        r = self.m.pool_rows[0]
        from PIL import Image
        Image.new("RGB", (F.SIZE, F.SIZE), (1, 2, 3)).save(os.path.join(pool, r["relative_path"]))
        with self.assertRaises(ValueError):
            check_data.check_files(self.m, pool, pixels=True, sample=0)

    def test_cache_fingerprint_and_stale_cache(self):
        import numpy as np
        from v2.data import ImageStore, build_cache
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        store = ImageStore(self.m, self.deliv)
        keys = self.m.eval_ids("test")
        arr, fp = build_cache(store, keys, tmp, [F.SIZE, F.SIZE, 3])
        arr2, fp2 = build_cache(store, keys, tmp, [F.SIZE, F.SIZE, 3])
        self.assertEqual(fp, fp2)
        self.assertTrue(np.array_equal(np.asarray(arr), np.asarray(arr2)))
        _, fp3 = build_cache(store, keys[:-1], tmp, [F.SIZE, F.SIZE, 3])
        self.assertNotEqual(fp, fp3)  # 다른 목록은 다른 캐시
        meta = os.path.join(tmp, fp + ".json")
        m = json.load(open(meta))
        m["complete"] = False
        json.dump(m, open(meta, "w"))
        with self.assertRaises(ValueError):
            build_cache(store, keys, tmp, [F.SIZE, F.SIZE, 3])

    def test_links_relocation_and_outside_rejected(self):
        tmp = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmp, True)
        if not symlinks_supported(tmp):
            self.skipTest("이 OS/권한에서는 symlink를 만들 수 없음 (Linux CI에서 실행)")
        work = os.path.join(tmp, "a")
        pool = os.path.join(work, "pathmnist224_TUM_seed11")
        shutil.copytree(self.deliv, pool)
        links = os.path.join(work, "links")
        build_data.main(["link", "--manifests", self.man, "--pool-root", pool, "--link-root", links])
        check_data.check_links(self.m, links, pool)
        moved = os.path.join(tmp, "b")
        shutil.move(work, moved)  # pool과 링크를 함께 옮겨도 상대 링크는 유효
        check_data.check_links(self.m, os.path.join(moved, "links"), os.path.join(moved, "pathmnist224_TUM_seed11"))
        outside = os.path.join(tmp, "elsewhere.png")
        open(outside, "w").close()
        victim = os.path.join(moved, "links", "subsets", "r101", "conditions", "tum_0050", "train", "08_TUM")
        first = sorted(os.listdir(victim))[0]
        os.remove(os.path.join(victim, first))
        os.symlink(outside, os.path.join(victim, first))
        with self.assertRaises(ValueError):
            check_data.check_links(self.m, os.path.join(moved, "links"), os.path.join(moved, "pathmnist224_TUM_seed11"))

    def test_all_conditions_supported(self):
        for cond in CONDITIONS:
            self.assertTrue(self.m.train_ids("r101", cond))


if __name__ == "__main__":
    unittest.main()
