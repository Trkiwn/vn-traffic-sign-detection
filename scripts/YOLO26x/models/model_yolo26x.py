"""Repository paths, frozen-run integrity checks and single-image inference."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

MODULE = Path(__file__).resolve().parents[1]
PROJECT = Path(os.environ.get("PROJECT_ROOT", MODULE.parents[1])).resolve()
EVIDENCE = MODULE / "evidence/track_a"
RUNTIME = MODULE / "models/runtime"
SPEC_SHA = "64fd0dad36e56615422668ba949498e3209987a9065d4554baedd6d8a99ada72"


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check(path, expected):
    if digest(path) != expected:
        raise ValueError(f"SHA-256 mismatch: {path}")


def frozen_spec():
    path = EVIDENCE / "spec.json"
    check(path, SPEC_SHA)
    return read(path)


def selected():
    spec = frozen_spec()
    ref = read(EVIDENCE / "selection.json")
    table = EVIDENCE / "validation/checkpoints.json"
    check(table, ref["validation_results_sha256"])
    candidates = sorted(read(table), key=lambda row: row["epoch"])
    winner = max(candidates, key=lambda row: row["map"])
    if ([row["epoch"] for row in candidates] != spec["candidate_epochs"]
            or (winner["epoch"], winner["map"]) != (ref["epoch"], ref["map"])
            or ref["spec_sha256"] != SPEC_SHA or ref["inference"] != spec["inference"]
            or ref["dataset_fingerprint"] != spec["dataset_fingerprint"]
            or ref["checkpoint_sha256"] != "ee239960f95108df596f935d434679b32588b5886160e05a2911780e7f48d3eb"):
        raise ValueError("Historical selection record differs")
    return ref


def activate():
    expected = frozen_spec()["code_sha256"]
    if {p.name for p in RUNTIME.glob("*.py")} != set(expected):
        raise ValueError("Frozen runtime module inventory differs")
    for name, fingerprint in expected.items():
        check(RUNTIME / name, fingerprint)
    sys.path.insert(0, str(RUNTIME))


def verify_data(root, split, *, images=False):
    spec = frozen_spec()
    check(root / "annotations" / f"instances_{split}.json",
          spec["dataset_details"]["splits"][split]["annotation_sha256"])
    if images:
        path = EVIDENCE / "images.csv"
        check(path, spec["manifest_sha256"])
        with path.open(newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                if row["split"] == split:
                    check(root / "images" / split / row["file_name"], row["sha256"])


def image_args(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Track A candidate epoch-25.pt")
    parser.add_argument("--threshold", type=float, default=0.5, help="Display threshold after frozen NMS")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def predict_image(args):
    if not 0 <= args.threshold <= 1:
        raise ValueError("Expected a display threshold between 0 and 1")
    check(args.checkpoint, selected()["checkpoint_sha256"])
    activate()
    import torch
    from PIL import Image
    from inference import Detector, original_boxes, postprocess, prepared

    with Image.open(args.image) as source:
        image = source.convert("RGB")
    detector = Detector(args.checkpoint, args.device, "one_to_many")
    with torch.inference_mode():
        batch = prepared(image, detector.device).unsqueeze(0)
        boxes = postprocess(detector.net(batch), detector.branch)[0]
        boxes = boxes[boxes[:, 4] >= args.threshold]
        xyxy = original_boxes(boxes, *image.size).cpu().tolist()
        labels = boxes[:, 5].int().cpu().tolist()
        scores = boxes[:, 4].cpu().tolist()
    detections = [
        dict(label=c, category_id=c + 1, name=detector.names[c], score=s, box=b)
        for c, s, b in zip(labels, scores, xyxy) if b[2] > b[0] and b[3] > b[1]
    ]
    return image, detections
