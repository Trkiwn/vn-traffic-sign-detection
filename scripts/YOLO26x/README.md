# YOLO26x on Vietnamese traffic signs

This module adds the YOLO26x Track A run to the project's detector scripts. From the repository root, the same three directories used by RT-DETR and Faster R-CNN expose training and prediction, evaluation, and visualisation.

| Directory | Entry points |
|---|---|
| `models/` | `train_yolo26x.py` for the Kaggle workflow, `model_yolo26x.py` for loading and integrity checks, `predict_yolo26x.py` for JSON detections, and a two-cell replay notebook |
| `evaluate/` | `evaluate_yolo26x.py` for validation or test COCO evaluation |
| `visualisation/` | `visualise_yolo26x.py` for annotated images and `plot_checkpoint_selection.py` for the loss and AP figure |
| `evidence/track_a/` | Selected validation and test predictions, COCO metrics, ten candidate scores, 50-epoch history, split manifest, benchmark timings and provenance |
| `models/runtime/` | Eleven archived Python modules with their original import names, DDP worker path and SHA-256 values. The subdirectory also contains the original tests and bootstrap prediction hashes. |
| `tests/` | CPU checks for the repository layout, selection, history, CLI and COCO replay |

## Check the published result on CPU

Use Python 3.11 or later. Run these commands from the checkout containing `scripts/YOLO26x`. The dataset annotations must exist under `dataset/model_ready/annotations/`. You can pass a different prepared-data directory with `--data`. Replay reads saved predictions and works without image files, weights, PyTorch or a GPU.

```bash
python -m pip install pycocotools==2.0.11
python scripts/YOLO26x/evaluate/evaluate_yolo26x.py --split validation
python scripts/YOLO26x/evaluate/evaluate_yolo26x.py --split test
```

The evaluator verifies the annotation and prediction fingerprints and checks all 12 COCO summary statistics. Supply a new `--output-dir` to save machine-readable results. The same commands are available in [the notebook](models/YOLO26x_Track_A.ipynb).

| Track A result | Validation | Test |
|---|---:|---:|
| Images / ground-truth boxes | 255 / 1,051 | 639 / 1,645 |
| Predictions | 1,442 | 2,317 |
| COCO AP50–95 (0–1) | 0.723678 | 0.743545 |

Ten candidate epochs, 5 through 50 in steps of 5, entered validation selection. Epoch 25 had the highest COCO AP50–95. Exact ties go to the earlier epoch. The selected checkpoint SHA-256 is `ee239960f95108df596f935d434679b32588b5886160e05a2911780e7f48d3eb`.

## Predict, evaluate weights and draw results

Retrieve `candidates/epoch-25.pt` from the run archive for checkpoint inference. Supply this file locally and use the recorded Kaggle packages. The loader verifies its hash before deserialization. Fresh split evaluation also verifies the split's image bytes, package versions and Ultralytics source hashes. The original environment used torch 2.11.0+cu130 and torchvision 0.26.0+cu130. Inspect [the frozen specification](evidence/track_a/spec.json) before installing the [Kaggle-specific dependencies](requirements-kaggle.txt). Preserve a matching Kaggle torch/CUDA installation.

```bash
python scripts/YOLO26x/models/predict_yolo26x.py --image example.jpg --checkpoint /path/to/epoch-25.pt --threshold 0.5
python scripts/YOLO26x/visualisation/visualise_yolo26x.py --image example.jpg --checkpoint /path/to/epoch-25.pt --threshold 0.5 --output outputs/predictions/yolo26x/example.png
python scripts/YOLO26x/evaluate/evaluate_yolo26x.py --split test --checkpoint /path/to/epoch-25.pt --device cuda:0 --output-dir outputs/yolo26x-replay/test-01
python scripts/YOLO26x/visualisation/plot_checkpoint_selection.py --output-dir outputs/yolo26x-replay/figures-01
```

The demo JSON records original-pixel `xyxy`, a zero-based label and a COCO category ID of label + 1. Split evaluation exports COCO `xywh` in original pixels. Both use the one-to-many branch with class-aware NMS at IoU 0.7, confidence floor 0.001, single-class-per-box predictions and a global cap of 100. Display threshold 0.5 applies only to the single-image demo. The plot command reads the bundled history and writes PNG and SVG with NumPy, Pillow and Matplotlib.

## Reproduce the Kaggle workflow

The output archive identifies run `yolo26x-track-a-full-01`, VNTS v8 and upstream commit `ef8f563e581c450ea55fe9c8ebfc3964d2a651bb`. Once this module is committed to a newer revision, the frozen trainer still needs a **second, clean checkout of the historical commit** for its `--repo` input. In a Git clone, run the following from the new code checkout. Choose fresh, writable paths and make sure the historical checkout contains the original image files and prepared annotations.

```bash
git worktree add --detach ../vnts-track-a-input ef8f563e581c450ea55fe9c8ebfc3964d2a651bb
python -m pip install -r scripts/YOLO26x/requirements-kaggle.txt
python scripts/YOLO26x/models/train_yolo26x.py --help
RUNNER=scripts/YOLO26x/models/train_yolo26x.py
INPUT=../vnts-track-a-input
WORK=/kaggle/working/vgu_yolo26
python "$RUNNER" PREFLIGHT --track A --repo "$INPUT" --work "$WORK"
```

For a new run the original workflow uses the official COCO initializer, bicubic stretch to 640 × 640, AdamW, seed 42, 50 epochs, global microbatch 4, nominal batch 8 and two T4 GPUs. Training requires verified smoke recovery and explicit free compute budget. On Kaggle, pass a trusted local initializer via `--weights` for offline use. Keep the paths below for the current session and substitute the actual mounted path after attaching a persisted snapshot.

| Stage | Mode and additional arguments following the common `--repo` and `--work` arguments |
|---|---|
| First smoke | `SMOKE_TEST --run-id smoke-a --persist /kaggle/working/smoke-epoch1` |
| Verify recovery | Persist the entire epoch-1 snapshot outside the session, reattach it as an input, rerun PREFLIGHT in the new session, then use `SMOKE_RESTORE --run-id smoke-b --restore /kaggle/input/<mount>/<snapshot>` |
| New full run | `TRAIN --run-id study-01 --authorize --quota-hours <confirmed-free-hours> --session-hours <available-hours>` |
| Pause and resume | Add `--pause-epoch N --persist <new-directory>` to the training command. Persist and reattach the verified snapshot. Use `RESUME --run-id <unused-destination-id> --restore <snapshot> --authorize --quota-hours <hours> --session-hours <hours>` |
| Final selection, testing and benchmarking | Run `SELECT_CHECKPOINT`, then `EVALUATE_TEST`, then `BENCHMARK` with the same completed run ID, input and work directory. Use `VISUALIZE` to generate figures. |
| Export | `EXPORT --run-id study-01 --persist <new-snapshot-directory>`. Save outside the active Kaggle session and verify the attached copy. |

For example, the first smoke command is `python "$RUNNER" SMOKE_TEST --repo "$INPUT" --work "$WORK" --run-id smoke-a --persist /kaggle/working/smoke-epoch1`. Each mode is a separate invocation. The packaged evidence is for reporting and CPU replay. Recovery requires a complete snapshot including `persistence.json`, histories, lineage and optimizer state. Epoch 50 completes the fixed training budget. The epoch-25 candidate serves inference only.

## Comparison with the other detectors

On the same 639 historical test images, RT-DETR R50vd scored 75.91 AP points, YOLO26x 74.35 and Faster R-CNN ResNet-50 FPN v2 72.80. The paired block-bootstrap difference for YOLO26x minus Faster R-CNN was +1.56 points (95% interval −0.52 to +3.47). YOLO26x has 58.93 M unfused parameters and 55.69 M in the fused NMS graph. For context, the reported RT-DETR and Faster R-CNN counts are approximately 42.8 M and 43.5 M. Checkpoint availability and selection opportunities, training recipes and postprocessing also differ.

Track A has 349 of 639 test images with a dHash neighbour at distance ≤6 in training or validation. Report these results as historical-split performance. A scene-grouped comparison requires retraining all detectors on the same new split. The YOLO26x T4 benchmark used the selected epoch-25 model. A matched same-session speed comparison with the accuracy checkpoints of both other models remains open.

## Verification

```bash
python -m unittest discover -s scripts/YOLO26x/tests -v
# Additional original model tests in the pinned torch / Ultralytics environment
python -m unittest discover -s scripts/YOLO26x/models/runtime/tests -v
```

The layout tests require NumPy, Pillow, pycocotools and access to the prepared validation and test annotation JSONs. `PROJECT_ROOT` can point at a separate checkout containing the dataset. The archived GPU tests and new repository-layout checks have different execution requirements.

[Full YOLO26x evidence and weights](https://drive.google.com/drive/folders/1zJzBO-BzzXuIc5rnF8Hb1wpaDILniVyo) · [Historical experiment archive](https://www.kaggle.com/datasets/kiennt25/trkiwn-working-repo) · [Pinned comparison repository](https://github.com/Trkiwn/vn-traffic-sign-detection/tree/ef8f563e581c450ea55fe9c8ebfc3964d2a651bb)
