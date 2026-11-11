"""희소 클래스 돌리기 (adi_0050..str_0050): 이름 규칙, 클래스별 순서 파일, 학습 목록, TUM 조건 불변, 학습기 연결."""
import json
import os
import shutil
import tempfile
import unittest

import v2_fixtures as F

from v2.ids import ALL_CONDITIONS, CLASS_NAMES, CONDITIONS, RARE_CONDITIONS, TUM, cond_n, rare_class
from v2.manifests import V2Manifests, make_rare_order, make_tum_order
from v2.plans import build_plan

try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False
needs_torch = unittest.skipUnless(HAVE_TORCH or os.environ.get("REQUIRE_TORCH") == "1", "torch not installed")

rare_tool = F.load_tool("build_rare_orders")


def with_rare_orders(subsets=("r101",)):
    """공용 fixture manifest를 복사하고 rare_orders/를 만든다 (공용 폴더는 건드리지 않음)."""
    tmp, deliv, man = F.fixture()
    out = tempfile.mkdtemp(dir=tmp)
    man2 = os.path.join(out, "pm224_v2_p11")
    shutil.copytree(man, man2)
    for s in subsets:
        rec = rare_tool.build(man2, s)
        os.makedirs(os.path.join(man2, "rare_orders"), exist_ok=True)
        F.jdump(rec, os.path.join(man2, "rare_orders", f"{s}.json"))
    return tmp, deliv, man2


class Names(unittest.TestCase):
    def test_condition_names(self):
        self.assertEqual(RARE_CONDITIONS, ("adi_0050", "back_0050", "deb_0050", "lym_0050", "muc_0050",
                                           "mus_0050", "norm_0050", "str_0050"))
        self.assertEqual(ALL_CONDITIONS[:len(CONDITIONS)], CONDITIONS)  # 기존 TUM 조건 목록은 그대로
        for c in RARE_CONDITIONS:
            self.assertEqual(cond_n(c), 50)
            self.assertEqual(CLASS_NAMES[rare_class(c)].lower(), c.split("_")[0])
        for c in CONDITIONS:
            self.assertEqual(rare_class(c), TUM)
        for bad in ("tum_0050x", "str_0010", "xyz_0050", "", None):
            with self.assertRaises(ValueError):
                cond_n(bad)


class Orders(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp, cls.deliv, cls.man = with_rare_orders()
        cls.m = V2Manifests(cls.man)
        cls.sel = {int(k): v for k, v in F.jload(os.path.join(cls.deliv, "selection_indices.json")).items()}

    def test_same_rule_as_tum(self):
        for s in ("r101", "r102"):
            self.assertEqual(make_rare_order(self.sel, s, TUM), make_tum_order(self.sel, s))
        with self.assertRaises(ValueError):
            make_rare_order(self.sel, "r011", 0)  # 전달본 순서는 TUM에만 있다

    def test_each_rare_condition(self):
        base_tum = None
        for cond in RARE_CONDITIONS:
            rc = rare_class(cond)
            ids = self.m.train_ids("r101", cond)
            counts = self.m.class_counts_unique(ids)
            self.assertEqual(counts, [50 if c == rc else 1000 for c in range(9)])
            rare = [i for i in ids if self.m.label(i) == rc]
            want = sorted(self.m.rare_parents("r101", cond))
            self.assertEqual(sorted(rare), want)
            tum = [i for i in ids if self.m.label(i) == TUM]
            base_tum = base_tum or tum
            self.assertEqual(tum, base_tum)  # 희소 클래스가 아니면 전달본 1,000장 그대로
            meta, rows = build_plan(self.m, "r101", cond, 1)
            self.assertEqual((meta["rare_class"], meta["n_rare_originals"], len(rows)), (CLASS_NAMES[rc], 50, 8050))
            with self.assertRaises(ValueError):
                build_plan(self.m, "r101", cond, 2)
            with self.assertRaises(ValueError):
                self.m.tum_parents("r101", cond)

    def test_tum_conditions_unchanged(self):
        plain = V2Manifests(F.fixture()[2])  # rare_orders 없는 manifest
        for cond in CONDITIONS:
            self.assertEqual(self.m.train_ids("r101", cond), plain.train_ids("r101", cond))
            a, _ = build_plan(self.m, "r101", cond, 1)
            b, _ = build_plan(plain, "r101", cond, 1)
            self.assertEqual(a, b)
            self.assertNotIn("rare_class", a)
        self.assertEqual(self.m.rare_parents("r101", "tum_0050"), plain.tum_parents("r101", "tum_0050"))

    def test_missing_or_edited_file(self):
        plain = V2Manifests(F.fixture()[2])
        with self.assertRaises(KeyError):
            plain.train_ids("r101", "str_0050")
        with self.assertRaises(KeyError):
            self.m.train_ids("r102", "str_0050")  # r102 순서 파일은 만들지 않았다
        path = os.path.join(self.man, "rare_orders", "r101.json")
        rec = F.jload(path)
        bad = dict(rec, orders=dict(rec["orders"], **{"7": list(reversed(rec["orders"]["7"]))}))
        tmp = tempfile.mkdtemp(dir=self.tmp)
        man3 = os.path.join(tmp, "m")
        shutil.copytree(self.man, man3)
        F.jdump(bad, os.path.join(man3, "rare_orders", "r101.json"))
        with self.assertRaises(ValueError):
            V2Manifests(man3)

    def test_tool_refuses_overwrite_and_verifies(self):
        import sys
        from unittest import mock
        argv = ["x", "--manifests", self.man, "--subsets", "r101"]
        with mock.patch.object(sys, "argv", argv), self.assertRaises(SystemExit):
            rare_tool.main()
        with mock.patch.object(sys, "argv", argv + ["--verify-existing"]):
            rare_tool.main()


class Repository(unittest.TestCase):
    def test_committed_r101_file(self):
        man = os.path.join(F.ROOT, "data_manifests", "pm224_v2_p11")
        m = V2Manifests(man)
        self.assertIn("r101", m.rare_orders)
        rec = rare_tool.build(man, "r101")  # 같은 규칙으로 다시 계산해도 같다 (TUM 순서 대조 포함)
        self.assertEqual(rec["orders_hash"], F.jload(os.path.join(man, "rare_orders", "r101.json"))["orders_hash"])


@needs_torch
class Training(unittest.TestCase):
    def test_balanced_softmax_rare_condition(self):
        from v2 import train
        from v2.results import validate_run
        tmp, deliv, man = with_rare_orders()
        res = tempfile.mkdtemp(dir=tmp)
        proto = F.fixture_protocol(tmp, head="cosine")
        rec = train.main(F.train_args(tmp, man, deliv, proto, res, owner="hyeona",
                                      method="balanced_softmax", cond="adi_0050", subset="r101", seed=11))
        self.assertEqual(validate_run(rec), [])
        self.assertEqual(rec["status"], "trained")
        self.assertEqual(rec["treatment"]["loss_params"]["class_counts"], [50] + [1000] * 8)
        self.assertEqual(rec["assessments"], [])  # 학습 중 test 평가 없음
        for extras in (dict(exposure=2), dict(mixup=True)):
            with self.assertRaises(SystemExit):
                train.main(F.train_args(tmp, man, deliv, proto, res, method="balanced_softmax",
                                        cond="tum_0050", subset="r101", seed=11, **extras))

    def test_train_rare_condition(self):
        from v2 import train
        from v2.results import validate_run
        tmp, deliv, man = with_rare_orders()
        res = tempfile.mkdtemp(dir=tmp)
        rec = train.main(F.train_args(tmp, man, deliv, F.fixture_protocol(tmp), res, owner="bomin",
                                      method="ce", cond="str_0050", subset="r101", seed=11))
        self.assertEqual(rec["status"], "trained")
        self.assertEqual(validate_run(rec), [])
        self.assertEqual(rec["cond"], "str_0050")
        self.assertEqual(rec["exposure"]["rare_class"], "STR")
        self.assertEqual(rec["exposure"]["rare_exposure"]["n"], 50)
        self.assertEqual(rec["exposure"]["tum_exposure"]["n"], 1000)
        with self.assertRaises(SystemExit):
            train.main(F.train_args(tmp, man, deliv, F.fixture_protocol(tmp), res, method="ce", cond="str_0050",
                                    subset="r101", seed=22, exposure=2))


if __name__ == "__main__":
    unittest.main()
