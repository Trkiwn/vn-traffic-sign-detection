#!/usr/bin/env python3
"""Plot test mAP@[.50:.95] against end-to-end inference latency for the benchmarked models.

Reads the output of benchmark_inference.py and the saved COCO test metrics.

Usage (repository root):
    python scripts/benchmark/plot_accuracy_latency.py
    python scripts/benchmark/plot_accuracy_latency.py --precision fp32
    python scripts/benchmark/plot_accuracy_latency.py --rtdetr-metrics path/to/test_metrics.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RTDETR_DIR = ROOT / "outputs" / "rtdetr_r50vd_comparison_50ep"
METRIC_CANDIDATES = {
    "rtdetr": [RTDETR_DIR / "checkpoint-14400" / "test_metrics.json",
               RTDETR_DIR / "checkpoint-14400" / "evaluation" / "test_metrics.json",
               RTDETR_DIR / "checkpoint-4320" / "evaluation" / "test_metrics.json",
               RTDETR_DIR / "evaluation" / "test_metrics.json"],
    "faster_rcnn": [ROOT / "outputs" / "faster_rcnn_comparison_50ep" / "test_metrics_ep40.json",  # reported (epoch 40)
                    ROOT / "outputs" / "faster_rcnn_comparison_50ep" / "test_metrics.json"],
    "yolo11s": [ROOT / "outputs" / "yolo11s" / "max_val_ap_pilot" / "test_metrics.json"],
    "yolo26x": [ROOT / "outputs" / "yolo26x" / "test" / "metrics.json"],
}


def resolve_metrics(candidates, label):
    """Return the first existing metrics file, or explain every location tried."""
    for candidate in candidates:
        if Path(candidate).is_file():
            return Path(candidate)
    tried = "\n  ".join(str(c) for c in candidates)
    raise FileNotFoundError(
        f"Test metrics not found for {label}. Looked in:\n  {tried}\n"
        "Pass the file explicitly with the matching --*-metrics option.")


def read_map(metrics):
    """mAP@[.50:.95] from a metrics file: top-level `map`, or nested under `metrics` (YOLO26x pipeline)."""
    if "map" in metrics:
        return float(metrics["map"])
    return float(metrics["metrics"]["map"])


def load_points(benchmark_path, precision, metric_candidates):
    benchmark = json.loads(Path(benchmark_path).read_text(encoding="utf-8"))
    points = []
    for row in benchmark["rows"]:
        if row["precision"] != precision:
            continue
        metrics_path = resolve_metrics(metric_candidates[row["key"]], row["model"])
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        points.append({"label": row["model"], "map": read_map(metrics),
                       "p50": row["e2e_ms"]["p50"], "p95": row["e2e_ms"]["p95"],
                       "metrics_file": str(metrics_path)})
    if not points:
        raise ValueError(f"No benchmark rows with precision {precision!r} in {benchmark_path}")
    return points, benchmark


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--benchmark", type=Path, default=ROOT / "outputs" / "benchmark" / "benchmark_results.json")
    parser.add_argument("--precision", choices=("fp32", "fp16"), default="fp16")
    parser.add_argument("--rtdetr-metrics", type=Path, help="RT-DETR test_metrics.json (overrides the search).")
    parser.add_argument("--rcnn-metrics", type=Path, help="Faster R-CNN test_metrics.json.")
    parser.add_argument("--yolo-metrics", type=Path, help="YOLO11s test_metrics.json.")
    parser.add_argument("--yolo26x-metrics", type=Path, help="YOLO26x test metrics.json.")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "plot" / "accuracy_vs_latency.png")
    args = parser.parse_args()
    if not args.benchmark.is_file():
        parser.error(f"Benchmark results not found: {args.benchmark}")

    candidates = dict(METRIC_CANDIDATES)
    for key, override in (("rtdetr", args.rtdetr_metrics), ("faster_rcnn", args.rcnn_metrics),
                          ("yolo11s", args.yolo_metrics), ("yolo26x", args.yolo26x_metrics)):
        if override is not None:
            candidates[key] = [override]
    points, benchmark = load_points(args.benchmark, args.precision, candidates)
    for point in points:
        print(f"{point['label']}: mAP {point['map']:.4f} from {point['metrics_file']}")

    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.6))
    for point in points:
        ax.errorbar(point["p50"], point["map"], xerr=[[0], [point["p95"] - point["p50"]]],
                    fmt="o", markersize=8, capsize=3)
        ax.annotate(point["label"], (point["p50"], point["map"]),
                    textcoords="offset points", xytext=(8, 6))
    gpu = benchmark.get("environment", {}).get("gpu_name", "GPU")
    ax.set(xlabel="End-to-end latency, median with p95 whisker (ms)",
           ylabel="Test mAP@[.50:.95]",
           title=f"Accuracy versus latency ({gpu}, batch size 1, {args.precision})")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=160)
    plt.close(fig)
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()