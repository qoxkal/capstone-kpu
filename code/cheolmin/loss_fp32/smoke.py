"""CPU integration check, runnable from the ABCDEF repository root."""
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tests"))
import train
from test_abcdef import Images
from records import EXTRA, MAIN, load
from train import old, torch


def fixture_protocol(path):
    p, digest = old.load_protocol(path)
    p.update(protocol_id="FIXTURE-loss", batch_size=9)
    p["model"].update(arch="tiny_cnn", pretrained=None)
    p["schedule"]["warmup_updates"] = 2
    p["drw"]["start_update"] = 4
    return p, digest


def check():
    torch.set_num_threads(1)
    images = Images()
    with tempfile.TemporaryDirectory() as tmp, patch.object(old, "TOTAL", 8), patch.object(old, "FORK", 4), patch.object(train, "load_protocol", fixture_protocol):
        w = object.__new__(old.Run)
        w.root = Path(tmp)
        w.args = SimpleNamespace(seed=11, weights=None)
        w.device = torch.device("cpu")
        w.mean, w.std = torch.zeros(1, 3, 1, 1), torch.ones(1, 3, 1, 1)
        w.p = fixture_protocol("configs/protocol_p2.json")[0]
        w.counts = [1000] * 8 + [50]
        w.plan = {"plan_hash": "fixture"}
        w.signature = "fixture"
        w.rows = images.ids
        w.train_images = lambda: images
        w.eval_images = lambda split, role: images
        w.train("A")
        w.test("A")
        # Exercise the shared new loop with CE too. It must reproduce original A.
        for arm in ("ce",) + MAIN[1:] + EXTRA:
            train.train_arm(w, arm)
            result = load(w.root / arm / "test.json")
            assert result["metrics"]["n_tum"] == 4
        a = torch.load(w.root / "A/final.pt", weights_only=False)["model"]
        b = torch.load(w.root / "ce/final.pt", weights_only=False)["model"]
        assert all(torch.equal(a[k], b[k]) for k in a)
        assert load(w.root / "A/test.json")["metrics"] == load(w.root / "ce/test.json")["metrics"]
    print("CPU smoke passed")


if __name__ == "__main__":
    check()

