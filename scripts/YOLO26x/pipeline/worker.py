"""Spawned by torchrun so each DDP rank imports the exact same trainer subclass."""

import sys
from pathlib import Path
from training import worker

if __name__ == "__main__":
    run, data, weights, resume, stop = sys.argv[1:]
    worker(Path(run), Path(data), Path(weights), bool(int(resume)), int(stop))
