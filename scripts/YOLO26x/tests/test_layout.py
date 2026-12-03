"""Checks that moving the public entry points preserves the historical contract."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "models"))
from model_yolo26x import EVIDENCE, RUNTIME, activate, check, digest, frozen_spec, read, selected


class LayoutTests(unittest.TestCase):
    def test_runtime_matches_frozen_spec(self):
        activate()
        self.assertEqual(len(frozen_spec()["code_sha256"]), 11)
        self.assertTrue((RUNTIME / "configs/historical_predictions.json").is_file())

    def test_archived_selection_and_history(self):
        import csv
        chosen = selected()
        complete = read(EVIDENCE / "training_complete.json")
        check(EVIDENCE / "selection.json", read(EVIDENCE / "validation_complete.json")["selection_sha256"])
        self.assertEqual(chosen["checkpoint_sha256"], complete["candidates"][str(chosen["epoch"])])
        self.assertEqual(chosen["epoch"], 25)
        self.assertEqual(complete["spec_sha256"], digest(EVIDENCE / "spec.json"))
        check(EVIDENCE / "epochs.json", complete["epoch_log"])
        check(EVIDENCE / "training/results.csv", complete["results_csv"])
        check(EVIDENCE / "images.csv", frozen_spec()["manifest_sha256"])
        with (EVIDENCE / "training/results.csv").open() as f:
            self.assertEqual([int(row["epoch"]) for row in csv.DictReader(f)], list(range(1, 51)))

    def test_help_from_unrelated_directory(self):
        for directory, name in (("models", "train_yolo26x"), ("models", "predict_yolo26x"),
                                ("evaluate", "evaluate_yolo26x"), ("visualisation", "visualise_yolo26x"),
                                ("visualisation", "plot_checkpoint_selection")):
            with self.subTest(script=name), tempfile.TemporaryDirectory() as tmp:
                subprocess.run([sys.executable, ROOT / directory / (name + ".py"), "--help"],
                               cwd=tmp, stdout=subprocess.DEVNULL, check=True)

    def test_reject_unrelated_weights_before_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp) / "epoch-25.pt"
            fake.write_bytes(b"fixture")
            result = subprocess.run([sys.executable, ROOT / "models/predict_yolo26x.py",
                                     "--checkpoint", fake, "--image", "unused.jpg"],
                                    capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("SHA-256 mismatch", result.stderr)

    def test_annotation_replay(self):
        repo = Path(os.environ.get("PROJECT_ROOT", ROOT.parents[1]))
        data = repo / "dataset/model_ready"
        with tempfile.TemporaryDirectory() as tmp:
            for split in ("validation", "test"):
                out = Path(tmp) / split
                subprocess.run([sys.executable, ROOT / "evaluate/evaluate_yolo26x.py",
                                "--split", split, "--data", data, "--output-dir", out],
                               check=True, stdout=subprocess.DEVNULL)
                result = read(out / f"{split}_metrics.json")
                self.assertEqual(result["images"], 255 if split == "validation" else 639)
                self.assertEqual(result["checkpoint_sha256"], selected()["checkpoint_sha256"])
                self.assertEqual(len(result["metrics"]), 12)


if __name__ == "__main__":
    unittest.main()
