"""Recreate the published validation-selection plot from the bundled Track A logs."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "models"))
from model_yolo26x import EVIDENCE, activate, check, read, selected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True, help="New directory for PNG and SVG")
    args = p.parse_args()
    selected()
    check(EVIDENCE / "epochs.json", read(EVIDENCE / "training_complete.json")["epoch_log"])
    activate()
    from visuals import setup, checkpoint_fig
    args.output_dir.mkdir(parents=True, exist_ok=False)
    setup()
    checkpoint_fig(EVIDENCE, args.output_dir)
    print(args.output_dir)


if __name__ == "__main__":
    main()
