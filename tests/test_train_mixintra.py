"""Full-run safety checks with synthetic records and temporary artifact bytes."""
import copy
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import train_mixintra as T
from v2_records import base_record


class FullRunChecks(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.art, self.res = self.root / "art", self.root / "results"
        self.record = base_record(owner="cheolmin", source="gen", k=2)
        folder = self.art / self.record["run_id"]
        folder.mkdir(parents=True)
        hashes = {}
        for name in ("best.pt", "last.pt", "exposure_trace.json"):
            path = folder / name
            path.write_bytes(b"synthetic fixture only: " + name.encode())
            hashes[name] = T.sha256_file(path)
        self.record["artifacts"] = dict(private=hashes)
        self.path = self.res / "cheolmin" / "ce" / self.record["run_id"] / "run.json"
        self.path.parent.mkdir(parents=True)
        self.path.write_text(json.dumps(self.record), encoding="utf-8")

    def test_complete_record_and_artifacts(self):
        self.assertEqual(T.check_completion(self.record, self.art, self.res), self.path)

    def test_early_stop_or_amp_skip_rejected(self):
        for status, steps, skipped in (("trained", 4199, 0), ("invalid_amp_skip", 30, 1), ("failed", 0, 0)):
            rec = copy.deepcopy(self.record)
            rec["status"] = status
            rec["protocol"]["successful_updates"] = steps
            rec["protocol"]["skipped_steps"] = skipped
            rec["protocol"]["attempted_steps"] = steps + skipped
            with self.assertRaisesRegex(RuntimeError, "FULL TRAIN FAIL"):
                T.check_completion(rec, self.art, self.res)

    def test_checkpoint_corruption_rejected(self):
        (self.art / self.record["run_id"] / "last.pt").write_bytes(b"corrupted")
        with self.assertRaisesRegex(RuntimeError, "artifact"):
            T.check_completion(self.record, self.art, self.res)

    def test_missing_checkpoint_rejected(self):
        (self.art / self.record["run_id"] / "best.pt").unlink()
        with self.assertRaisesRegex(RuntimeError, "artifact"):
            T.check_completion(self.record, self.art, self.res)

    def test_saved_record_mismatch_rejected(self):
        self.path.write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(RuntimeError, "Saved run"):
            T.check_completion(self.record, self.art, self.res)

    def test_private_output_guards(self):
        for art, res in ((T.ROOT / "results", self.res), (self.art, T.ROOT / "anything"),
                         (self.art, self.art), (self.art, self.art / "results")):
            with self.assertRaises(ValueError):
                T.private_outputs(art, res)

    def test_duplicate_lock_and_error_cleanup(self):
        with T.run_lock(self.art, "test"):
            with self.assertRaises(FileExistsError):
                with T.run_lock(self.art, "test"):
                    self.fail("second lock unexpectedly acquired")
            self.assertTrue((self.art / ".locks/test.lock").exists())
        self.assertFalse((self.art / ".locks/test.lock").exists())
        with self.assertRaisesRegex(RuntimeError, "synthetic"):
            with T.run_lock(self.art, "test"):
                raise RuntimeError("synthetic")
        self.assertFalse((self.art / ".locks/test.lock").exists())

    def test_full_run_arguments_exclude_smoke_resume_and_online_mixup(self):
        args = T.train_arguments(SimpleNamespace(manifests="manifest", pool_root="pool", cache_root="cache",
                  owner="cheolmin", exposure=2, seed=11, weights="weights", bundle="bundle"),
                  dict(cond="tum_0050", subset_id="r101"), self.art, self.res)
        for flag in ("--resume", "--smoke-updates", "--mixup", "--evaluate-test"):
            self.assertNotIn(flag, args)
        self.assertEqual(args[args.index("--results-root") + 1], str(self.res))
        self.assertEqual(args[args.index("--device") + 1], "cuda")


if __name__ == "__main__":
    unittest.main()
