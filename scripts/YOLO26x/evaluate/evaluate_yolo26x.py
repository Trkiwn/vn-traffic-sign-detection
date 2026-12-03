"""Replay the selected Track A predictions on CPU, or rerun inference with --checkpoint."""
import argparse
import json
import math
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models"))
from model_yolo26x import EVIDENCE, PROJECT, activate, check, digest, read, selected, verify_data

METRICS = "map ap50 ap75 ap_small ap_medium ap_large ar1 ar10 ar100 ar_small ar_medium ar_large".split()


def replay(data, split):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    ref = selected()
    if split == "test":
        path, archived = EVIDENCE / "test/predictions.json", read(EVIDENCE / "test/metrics.json")
        check(path, archived["prediction_sha256"])
        complete = read(EVIDENCE / "test/complete.json")
        for name, signature in complete.items():
            check(EVIDENCE / "test" / name, signature)
    else:
        path = EVIDENCE / "validation/epoch-25.predictions.json"
        archived = read(EVIDENCE / "validation/epoch-25.json")
        check(path, archived["predictions_sha256"])
    if any(archived[k] != ref[k] for k in ("checkpoint_sha256", "inference", "dataset_fingerprint")):
        raise ValueError("Predictions belong to a different checkpoint, protocol or dataset")
    verify_data(data, split)
    gt = COCO(str(data / "annotations" / f"instances_{split}.json"))
    preds = read(path)
    if (sorted(gt.imgs) != archived["evaluated_ids"] or len(preds) != archived["predictions"]
            or len(gt.anns) != archived["ground_truth"]):
        raise ValueError("COCO cohort differs from the archived evaluation")
    ev = COCOeval(gt, gt.loadRes(preds), "bbox")
    ev.params.imgIds = sorted(gt.imgs)
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    metrics = dict(zip(METRICS, ev.stats.tolist(), strict=True))
    for key, value in metrics.items():
        if not math.isclose(value, archived["metrics"][key], rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"{key} differs from the archived result: {value}")
    return dict(mode="prediction_replay", split=split, images=len(gt.imgs), objects=len(gt.anns),
                predictions=len(preds), predictions_sha256=digest(path), metrics=metrics,
                checkpoint_sha256=ref["checkpoint_sha256"], dataset_fingerprint=ref["dataset_fingerprint"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--split", choices=["validation", "test"], required=True)
    p.add_argument("--data", type=Path, default=PROJECT / "dataset/model_ready")
    p.add_argument("--checkpoint", type=Path, help="Fresh inference from the trusted selected epoch-25.pt")
    p.add_argument("--device", default="cpu")
    p.add_argument("--output-dir", type=Path, help="New directory (required for fresh inference)")
    a = p.parse_args()
    if a.output_dir and a.output_dir.exists():
        p.error("--output-dir already exists")
    preds = None
    if a.checkpoint:
        if not a.output_dir:
            p.error("Fresh inference requires --output-dir")
        check(a.checkpoint, selected()["checkpoint_sha256"])
        verify_data(a.data, a.split, images=True)
        activate()
        from core import environment
        from model_yolo26x import frozen_spec
        actual = environment()
        frozen = frozen_spec()["installed"]
        for field in ("packages", "ultralytics_file_hashes"):
            if actual[field] != frozen[field]:
                raise ValueError(f"Fresh evaluation environment differs: {field}")
        from inference import evaluate
        result, preds = evaluate(a.checkpoint, a.data, a.split, a.device)
        result.update(mode="checkpoint_inference", split=a.split,
                      dataset_fingerprint=selected()["dataset_fingerprint"])
    else:
        result = replay(a.data, a.split)
    if a.output_dir:
        a.output_dir.mkdir(parents=True, exist_ok=False)
        if preds is not None:
            pp = a.output_dir / f"{a.split}_predictions.json"
            pp.write_text(json.dumps(preds, indent=2) + "\n", encoding="utf-8")
            result["predictions_sha256"] = digest(pp)
        out = a.output_dir / f"{a.split}_metrics.json"
        out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f'{a.split} AP50-95 = {result["metrics"]["map"]:.10f} ({result["mode"]})')


if __name__ == "__main__":
    main()
