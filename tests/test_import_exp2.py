import json, os, sys, tempfile, unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import import_exp2  # noqa: E402
import collect  # noqa: E402


def _j(seed, arm, split):
    n = [[3, 1], [0, 4]]
    return dict(seed=seed, arm=arm, split=split, updates=4200, plan_hash="h",
                metrics=dict(n=8, n_tum=4, acc=0.9, macro_f1=0.8, tum_recall=0.75, tum_precision=1.0, tum_f1=0.85,
                             tum_ap=0.9, per_class_recall=[0.75, 1.0], confusion=n, nll=0.1, brier=0.1, ece15=0.0))


class ImportExp2(unittest.TestCase):
    def test_arm_names(self):
        self.assertEqual(import_exp2.parse_arm("A"), dict(variant="", cfg={}))
        self.assertEqual(import_exp2.parse_arm("B_x4"), dict(variant="repeat_m3", cfg=dict(repeat_tum=4)))
        self.assertEqual(import_exp2.parse_arm("C_m4_x4"), dict(variant="mixup_m4_x4", cfg=dict(mixup_m=4, mixup_x=4)))
        with self.assertRaises(ValueError):
            import_exp2.parse_arm("D_x2")

    def test_build_and_label(self):
        with tempfile.TemporaryDirectory() as d:
            for arm in ("A", "B_x4", "C_m4_x4"):
                p = os.path.join(d, "11", arm)
                os.makedirs(p)
                for split, name in (("test", "test.json"), ("val_select", "val_select.json")):
                    json.dump(_j(11, arm, split), open(os.path.join(p, name), "w"))
            runs = import_exp2.build(d, "cheolmin")
        self.assertEqual(len(runs), 3)
        labels = {r["run_id"]: collect.from_record(r, "x")["method"] for r in runs}
        self.assertEqual(labels["ce_tum_0050_s11_A"], "CE")
        self.assertEqual(labels["ce_tum_0050_s11_B_x4"], "CE + 반복 m=3")
        self.assertEqual(labels["ce_tum_0050_s11_C_m4_x4"], "CE + Mixup m=4, ×4")
        self.assertEqual(runs[0]["metrics"]["n_test"], 8)  # 지표는 다시 계산하지 않고 옮긴다


if __name__ == "__main__":
    unittest.main()
