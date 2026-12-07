import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from core import EPOCHS, epoch_rows, lock, sha, write
from inference import original_boxes, postprocess, score
from research import chosen_epoch
from training import WeightedDiagnostics, parameters
from ultralytics.utils.loss import E2ELoss


class PipelineTests(unittest.TestCase):
    def test_global_batch_and_candidate_contract(self):
        p = parameters()
        self.assertEqual(
            (p["device"], p["batch"], p["nbs"], p["epochs"]), ("0,1", 4, 8, 50)
        )
        self.assertEqual(EPOCHS, [5, 10, 15, 20, 25, 30, 35, 40, 45, 50])
        self.assertEqual(p["save_period"], -1)
        self.assertEqual(p["augmentations"], [])
        self.assertEqual(chosen_epoch({10: 0.5, 5: 0.5, 15: 0.4}), 5)
        self.assertEqual(chosen_epoch({5: 0.4, 10: 0.5}), 10)

    def test_ddp_padding_reference(self):
        shards = [
            torch.utils.data.DistributedSampler(list(range(2297)), 2, i, seed=42)
            for i in range(2)
        ]
        indices = [list(s) for s in shards]
        self.assertEqual([len(x) for x in indices], [1149, 1149])
        self.assertEqual(len(set(indices[0]) | set(indices[1])), 2297)
        self.assertEqual(len(set(indices[0]) & set(indices[1])), 1)
        self.assertEqual([len(x) % 2 for x in indices], [1, 1])

    def test_weighted_logging_preserves_stock_objective(self):
        class Head:
            def parse_output(self, p):
                return p

            def loss(self, p, batch):
                return p, dict(box_loss=p[0] / 2, cls_loss=p[1] / 2, dfl_loss=p[2] / 2)

        obj = object.__new__(WeightedDiagnostics)
        obj.one2many = Head()
        obj.one2one = Head()
        obj.o2m = 0.37
        obj.o2o = 0.63
        preds = dict(
            one2many=torch.tensor([2.0, 4.0, 6.0]),
            one2one=torch.tensor([8.0, 10.0, 12.0]),
        )
        a, b = obj(preds, {})
        old, _ = E2ELoss.__call__(obj, preds, {})
        torch.testing.assert_close(a, old)
        torch.testing.assert_close(sum(b.values()), a.sum() / 2)

    def test_nms_class_and_original_coordinates(self):
        raw = torch.zeros((1, 56, 8400))
        raw[0, :4, :3] = torch.tensor(
            [[320, 320, 320], [320, 320, 320], [640, 640, 640], [640, 640, 640]]
        )
        raw[0, 4:6, :3] = torch.tensor([[0.95, 0.91, 0], [0.94, 0, 0.92]])
        result = postprocess(raw, "one_to_many")[0]
        self.assertEqual(len(result), 2)
        self.assertEqual(set(result[:, 5].tolist()), {0.0, 1.0})
        self.assertEqual(
            original_boxes(result, 1920, 1080).tolist(),
            [[0.0, 0.0, 1920.0, 1080.0]] * 2,
        )

    def test_native_o2o_does_not_apply_nms(self):
        raw = torch.zeros(1, 100, 6)
        raw[0, :2] = torch.tensor([[10, 10, 30, 30, 0.9, 0], [10, 10, 30, 30, 0.8, 0]])
        self.assertEqual(len(postprocess(raw, "one_to_one")[0]), 2)
        with self.assertRaisesRegex(ValueError, "shape"):
            postprocess(raw, "one_to_many")

    def test_coco_oracle_and_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "truth.json"
            write(
                f,
                dict(
                    images=[dict(id=1, width=640, height=640, file_name="fixture.jpg")],
                    categories=[dict(id=i, name=str(i)) for i in range(1, 53)],
                    annotations=[
                        dict(
                            id=1,
                            image_id=1,
                            category_id=52,
                            bbox=[5, 5, 50, 50],
                            area=2500,
                            iscrowd=0,
                        )
                    ],
                ),
            )
            result = score(
                f, [dict(image_id=1, category_id=52, bbox=[5, 5, 50, 50], score=0.9)]
            )
            self.assertAlmostEqual(result["metrics"]["map"], 1.0)
            self.assertEqual(result["image_count"], 1)
            self.assertEqual(result["ground_truth"], 1)
            self.assertIsNone(result["per_class"]["1"]["ap"])
            self.assertEqual(score(f, [])["metrics"]["map"], 0.0)
            with self.assertRaisesRegex(ValueError, "bounds"):
                score(
                    f,
                    [dict(image_id=1, category_id=52, bbox=[-1, 0, 50, 50], score=0.9)],
                )

    def test_epoch_log_and_frozen_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "spec.json"
            lock(f, {"setup": 1})
            with self.assertRaises(ValueError):
                lock(f, {"setup": 2})
            p = Path(tmp) / "results.csv"
            p.write_text("epoch, metric\n1, 0.5\n2, nan\n")
            self.assertEqual(epoch_rows(p)[1], {"epoch": 2.0, "metric": None})
            p.write_text("epoch,metric\n1,0.5\n1,0.7\n")
            with self.assertRaises(ValueError):
                epoch_rows(p)


if __name__ == "__main__":
    unittest.main(verbosity=2)
