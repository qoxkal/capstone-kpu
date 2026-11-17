import json, os, sys, tempfile, unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import import_exp3  # noqa: E402
import collect  # noqa: E402


def _j(seed, arm, split):
    return dict(seed=seed, arm=arm, split=split, updates=4200, plan_hash="h",
                metrics=dict(n=8, n_tum=4, acc=0.9, macro_f1=0.8, tum_recall=0.75, confusion=[[3, 1], [0, 4]]))


class ImportExp3(unittest.TestCase):
    def test_skip_ce_and_label(self):
        with tempfile.TemporaryDirectory() as d:
            for arm in ("CE", "hsv"):
                p = os.path.join(d, "11", arm)
                os.makedirs(p)
                for name, split in (("test.json", "test"), ("val.json", "val")):
                    json.dump(_j(11, arm, split), open(os.path.join(p, name), "w"))
            runs = import_exp3.build(d, "cheolmin")
        self.assertEqual([r["run_id"] for r in runs], ["ce_tum_0050_s11_hsv"])
        self.assertEqual(collect.from_record(runs[0], "x")["method"], "CE + 색 증강 hsv")


if __name__ == "__main__":
    unittest.main()
