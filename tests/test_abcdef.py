"""CPU smoke of the actual fork, restore, ARCE feedback, freeze and evaluation paths."""
import csv
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
try:
    import torch
except ModuleNotFoundError as exc:
    if exc.name != "torch":
        raise
    raise unittest.SkipTest("The ABCDEF CPU fixture requires PyTorch") from exc

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
sys.path.insert(0, str(ROOT / "code" / "cheolmin"))
from abcdef import report, run
from v2.config import load_protocol
from v2.ids import read_json, write_json


class Images:
    def __init__(self):
        self.labels = np.tile(np.arange(9, dtype=np.int64), 4)
        self.ids = list(map(str, range(len(self.labels))))
        self.x = np.random.default_rng(11).integers(256, size=(36, 8, 8, 3), dtype=np.uint8)

    def batch(self, indices):
        return self.x[indices], self.labels[indices]

    def batches(self, size):
        for start in range(0, len(self.labels), size):
            yield self.x[start:start + size]


class TestABCDEF(unittest.TestCase):
    def test_two_stages_and_frozen_backbones(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as tmp, patch.object(run, "FORK", 4), patch.object(run, "TOTAL", 8):
            worker = object.__new__(run.Run)
            worker.root = Path(tmp)
            worker.args = SimpleNamespace(seed=11, weights=None)
            worker.p = load_protocol(ROOT / "configs/protocol_p2.json")[0]
            worker.p.update(protocol_id="FIXTURE-abcdef", batch_size=9)
            worker.p["model"].update(arch="tiny_cnn", pretrained=None)
            worker.p["schedule"]["warmup_updates"] = 2
            worker.p["validation"]["every_updates"] = 2
            worker.device = torch.device("cpu")
            worker.mean, worker.std = torch.zeros(1, 3, 1, 1), torch.ones(1, 3, 1, 1)
            worker.counts = [1000] * 8 + [50]
            worker.n = torch.tensor(worker.counts, dtype=torch.float32)
            worker.plan = {"plan_hash": "fixture"}
            worker.signature = "fixture"
            images = Images()
            worker.rows = images.ids
            worker.train_images = lambda: images
            worker.eval_images = lambda split, role: images
            for arm in "ABCDEF":
                worker.train(arm)
            for arm in "CEF":
                fork = worker.load(worker.root / ("fork_" + run.PARENT[arm] + ".pt"), run.PARENT[arm], 4)
                final = worker.load(worker.root / arm / "final.pt", arm, 8)
                for key in fork["model"]:
                    torch.testing.assert_close(fork["model"][key], final["model"][key], atol=0, rtol=0)
                self.assertTrue(torch.any(final["margin"]["shift"] != 0))
            arce = worker.load(worker.root / "fork_arce.pt", "arce", 4)
            self.assertEqual(arce["loss"]["e"], 2)
            for arm in "ABCDEF":
                self.assertFalse((worker.root / arm / "test.json").exists())
                worker.test(arm)
                metrics = read_json(worker.root / arm / "test.json")["metrics"]
                self.assertEqual(metrics["n"], len(images.labels))
                self.assertEqual(metrics["tum_recall"], metrics["per_class_recall"][8])
                self.assertAlmostEqual(metrics["non_tum_macro_f1"], np.mean(metrics["per_class_f1"][:8]))
            # A second submission can reuse a completed pair and its saved fork.
            worker.train("B")
            worker.train("F")

            for seed in report.SEEDS:
                for arm in "ABCDEF":
                    record = read_json(worker.root / arm / "test.json")
                    record["seed"] = seed
                    write_json(worker.root / str(seed) / arm / "test.json", record)
            report.summarize(worker.root)
            for filename, count in (("test_summary.csv", 6), ("test_per_seed.csv", 30), ("test_classes.csv", 270)):
                with (worker.root / filename).open() as f:
                    rows = list(csv.DictReader(f))
                self.assertEqual(len(rows), count)
                if filename == "test_summary.csv":
                    recall = [float(r["tum_recall_mean"]) for r in rows]
                    self.assertEqual(recall, sorted(recall, reverse=True))


if __name__ == "__main__":
    unittest.main()

