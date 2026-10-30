"""Offline synthetic checks; never read real images or modify results/."""
import csv
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import gen_mixup_intra as G
from smoke_mixintra import check_smoke, external_path
from v2.plans import build_plan
from v2.data import PlanImages


class FakeManifest:
    data_version = "fixture"
    pool_hash = "a" * 64
    meta = {"image_shape": [8, 8, 3]}

    def __init__(self, pool):
        self.by_id = {}
        self.ids = [f"fixture:train:{i}" for i in range(50)]
        rng = np.random.default_rng(42)
        for oid in self.ids:
            index = int(oid.rsplit(":", 1)[1])
            arr = rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)
            rel = f"{index}.png"
            Image.fromarray(arr).save(pool / rel)
            self.by_id[oid] = dict(official_split="train", class_id=8,
                                   relative_path=rel, pixel_sha256=G.pixel_sha256(arr))

    def tum_parents(self, subset, cond):
        return self.ids

    def condition_hash(self, subset, cond):
        return G.sha256_json(self.ids)

    def train_ids(self, subset, cond):
        return self.ids

    def label(self, oid):
        return self.by_id[oid]["class_id"]


class MixIntraTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.pool = self.root / "pool"
        self.pool.mkdir()
        self.m = FakeManifest(self.pool)

    def config(self, n=2, **over):
        cfg = G.config_for(self.m, "r101", "tum_0050", "fixture_mix", n, 123, 1.0, 0.8, 100)
        cfg.update(over)
        return cfg

    def generate(self, name="bundle", k=2, n=2):
        dest = self.root / name
        G.generate(self.m, self.pool, dest, self.config(n), k)
        return dest

    def edit_rows(self, bundle, transform):
        rows = G.read_generated(bundle / "generated.csv")
        transform(rows)
        with (bundle / "generated.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=G.GEN_COLUMNS)
            w.writeheader()
            w.writerows(rows)

    def test_exact_weighted_pixels(self):
        arrays = {"a": np.full((2, 2, 3), 20, np.uint8), "b": np.full((2, 2, 3), 100, np.uint8)}
        np.testing.assert_array_equal(G.mix_pixels(arrays, ["a", "b"], [.25, .75]), np.full((2, 2, 3), 80, np.uint8))

    def test_reproducible_prefix_and_contribution(self):
        small, large = self.generate("small"), self.generate("large", k=4)
        a = G.read_generated(small / "generated.csv")
        b = G.read_generated(large / "generated.csv")
        self.assertEqual(a, [r for r in b if r["slot_j"] == "1"])
        self.assertEqual(len(b), 150)
        contrib = json.loads((large / "contributions.json").read_text())["by_exposure"]
        self.assertAlmostEqual(sum(contrib["2"].values()), 50)
        self.assertAlmostEqual(sum(contrib["4"].values()), 150)
        self.assertTrue(all(r["qc_human_a"] == "not_reviewed" for r in b))

    def test_three_and_four_parents(self):
        for n in (3, 4):
            bundle = self.generate(f"n{n}", n=n)
            for row in G.read_generated(bundle / "generated.csv"):
                params = json.loads(row["params_json"])
                self.assertEqual(len(set(params["parent_original_ids"])), n)
                self.assertAlmostEqual(sum(params["weights"]), 1)
                self.assertLessEqual(max(params["weights"]), .8)

    def test_full_950_image_bundle(self):
        bundle = self.generate("full", k=20)
        rows = G.read_generated(bundle / "generated.csv")
        self.assertEqual(len(rows), 950)
        self.assertEqual(len({r["pixel_sha256"] for r in rows}), 950)
        binding = json.loads((bundle / "binding_tum_0050.json").read_text())
        for k in (2, 4, 10, 20):
            mapping = G.validate_generated(rows, binding, self.m.ids, self.m.by_id, k)
            self.assertEqual(len(mapping), 50 * (k - 1))

    def test_common_plan_and_generated_loader_contract(self):
        bundle = self.generate()
        binding = G.verify_bundle(self.m, self.pool, bundle, 2)
        rows = G.read_generated(bundle / "generated.csv")
        gen_map = G.validate_generated(rows, binding, self.m.ids, self.m.by_id, 2)
        meta, plan = build_plan(self.m, "r101", "tum_0050", 2)
        orig, gen = PlanImages(plan, "orig"), PlanImages(plan, "gen", gen_map)
        self.assertEqual(meta["n_items"], 100)
        self.assertEqual(orig.original, gen.original)
        np.testing.assert_array_equal(orig.labels, gen.labels)
        for i, row in enumerate(plan):
            self.assertEqual(orig.item_keys[i], row["original_id"])
            if row["slot_j"] == 0:
                self.assertEqual(gen.item_keys[i], row["original_id"])
            else:
                self.assertNotEqual(gen.item_keys[i], row["original_id"])

    def test_secondary_parent_tampering_rejected(self):
        bundle = self.generate()
        def tamper(rows):
            params = json.loads(rows[0]["params_json"])
            params["parent_original_ids"][1] = "fixture:test:999"
            rows[0]["params_json"] = json.dumps(params)
        self.edit_rows(bundle, tamper)
        with self.assertRaisesRegex(ValueError, "Parents/weights"):
            G.verify_bundle(self.m, self.pool, bundle, 2)

    def test_missing_slot_rejected(self):
        bundle = self.generate()
        self.edit_rows(bundle, lambda rows: rows.pop())
        with self.assertRaisesRegex(ValueError, "missing"):
            G.verify_bundle(self.m, self.pool, bundle, 2)

    def test_pixels_and_path_tampering_rejected(self):
        bundle = self.generate()
        row = G.read_generated(bundle / "generated.csv")[0]
        Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(bundle / "images" / row["relative_path"])
        with self.assertRaisesRegex(ValueError, "pixel/recipe"):
            G.verify_bundle(self.m, self.pool, bundle, 2)
        self.edit_rows(bundle, lambda rows: rows[0].update(relative_path="../escape.png"))
        with self.assertRaisesRegex(ValueError, "identity/path"):
            G.verify_bundle(self.m, self.pool, bundle, 2)

    def test_parent_hash_tampering_rejected(self):
        Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(self.pool / "0.png")
        with self.assertRaisesRegex(ValueError, "Parent pixel"):
            self.generate()
        self.assertFalse((self.root / "bundle").exists())
        self.assertFalse((self.root / "bundle.lock").exists())

    def test_no_overwrite_and_existing_lock_preserved(self):
        bundle = self.generate()
        before = (bundle / "generated.csv").read_bytes()
        with self.assertRaises(FileExistsError):
            self.generate()
        self.assertEqual(before, (bundle / "generated.csv").read_bytes())
        lock = self.root / "other.lock"
        lock.mkdir()
        with self.assertRaises(FileExistsError):
            self.generate("other")
        self.assertTrue(lock.exists())

    def test_bounded_retry_and_cleanup(self):
        cfg = self.config(max_attempts_per_parent_slot=2)
        with patch.object(G, "recipe", return_value=(1, self.m.ids[:2], [.99, .01])) as mocked:
            with self.assertRaisesRegex(RuntimeError, "attempt limit"):
                G.generate(self.m, self.pool, self.root / "fail", cfg, 2)
            self.assertEqual(mocked.call_count, 2)
        self.assertFalse((self.root / "fail").exists())
        self.assertFalse(list(self.root.glob(".mixintra-*")))

    def test_invalid_config(self):
        for alpha, cap in ((float("nan"), .8), (0, .8), (1, .5), (1, 1)):
            with self.assertRaises(ValueError):
                G.config_for(self.m, "r101", "tum_0050", "v", 2, 1, alpha, cap, 100)

    def test_smoke_failure_is_not_success(self):
        check_smoke({"st": dict(u=140, attempted=140, skipped=0)}, 140)
        for st in (dict(u=0, attempted=1, skipped=1), dict(u=139, attempted=139, skipped=0)):
            with self.assertRaises(RuntimeError):
                check_smoke({"st": st}, 140)
        with self.assertRaises(ValueError):
            external_path(G.ROOT / "results")


try:
    import torch
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False


def textured_fixture(root):
    # The legacy tiny fixture encodes only a few ID bytes. Its convex mixtures
    # often round back to other originals, correctly rejected by production QC.
    # Use reproducible textured synthetic images for this integration instead.
    import v2_fixtures as F
    delivery = str(Path(root) / "delivery")
    manifests = str(Path(root) / "manifests")
    def image(split, index, class_id):
        seed = [{"train": 1, "val": 2, "test": 3}[split], index, class_id]
        rng = np.random.default_rng(np.random.SeedSequence(seed))
        return rng.integers(0, 256, (8, 8, 3), dtype=np.uint8)
    with patch.object(F, "image", side_effect=image):
        F.make_delivery(delivery)
    F.load_tool("build_data_v2").main(["build", "--legacy-dir", delivery, "--out", manifests, "--image-size", "8"])
    return delivery, manifests


class MixIntraManifestIntegration(unittest.TestCase):
    def test_real_manifest_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            delivery, manifests = textured_fixture(tmp)
            m = G.V2Manifests(manifests)
            config = G.config_for(m, "r101", "tum_0050", "fixture_mix", 2, 123, 1., .8, 100)
            bundle = Path(tmp) / "bundle"
            G.generate(m, delivery, bundle, config, 2)
            binding = G.verify_bundle(m, delivery, bundle, 2)
            rows = G.read_generated(bundle / "generated.csv")
            gen_map = G.validate_generated(rows, binding, m.tum_parents("r101", "tum_0050"), m.by_id, 2)
            meta, plan = build_plan(m, "r101", "tum_0050", 2)
            self.assertEqual(meta["n_items"], 8100)
            images = PlanImages(plan, "gen", gen_map)
            self.assertEqual(len(images.unique_keys), 8100)


@unittest.skipUnless(HAVE_TORCH, "CPU torch integration requires torch")
class MixIntraTrainingIntegration(unittest.TestCase):
    def test_real_loader_and_cpu_training_keep_item_stream(self):
        import v2_fixtures as F
        from v2 import train
        with tempfile.TemporaryDirectory() as local:
            tmp = local
            delivery, manifests = textured_fixture(local)
            root = Path(local)
            m = G.V2Manifests(manifests)
            config = G.config_for(m, "r101", "tum_0050", "fixture_mix", 2, 123, 1., .8, 100)
            G.generate(m, delivery, root / "bundle", config, 2)
            protocol = F.fixture_protocol(local)
            common = dict(method="ce", cond="tum_0050", subset="r101", seed=11,
                          exposure=2, smoke_updates=12)
            b = train.main(F.train_args(tmp, manifests, delivery, protocol, str(root / "results"),
                                       artifacts_root=str(root / "b"), **common))
            c = train.main(F.train_args(tmp, manifests, delivery, protocol, str(root / "results"),
                                       artifacts_root=str(root / "c"), sample_source="gen",
                                       gen_root=str(root / "bundle/images"),
                                       gen_manifest=str(root / "bundle/generated.csv"),
                                       gen_binding=str(root / "bundle/binding_tum_0050.json"), **common))
            check_smoke(c, 12)
            self.assertEqual(b["trace"]["items"], c["trace"]["items"])
            self.assertEqual(b["trace"]["aug"], c["trace"]["aug"])
            self.assertFalse(list((root / "results").rglob("run.json")))


if __name__ == "__main__":
    unittest.main()
