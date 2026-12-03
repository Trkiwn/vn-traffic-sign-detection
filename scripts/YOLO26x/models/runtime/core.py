"""Shared immutable protocol and evidence I/O."""

import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
from importlib.metadata import version
from pathlib import Path

VGU = "ef8f563e581c450ea55fe9c8ebfc3964d2a651bb"
ULTRA = "953b4939c2e0333b5c768964a6bf6cf46cfe56da"
WEIGHT_SHA = "9fdd44a31c504547ffb81d2c6d9e6dac3493c8eaa8b0398d3f43bae6c7003e92"
WEIGHT_URL = "https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo26x.pt"
GROUP_SHA = "5129ed2ebff769730f44f331b66f6dad995d48bbf23dddaed4989a760a4a1f8d"
EPOCHS = list(range(5, 51, 5))
SPLITS = ("train", "validation", "test")
PROTOCOL = dict(
    branch="one_to_many",
    confidence=0.001,
    nms_iou=0.7,
    max_det=100,
    multi_label=False,
    class_agnostic=False,
    resize="RGB Pillow bicubic stretch 640x640",
    fusion="fuse a disposable inference instance",
)
PIN = {"ultralytics": "8.4.189", "pycocotools": "2.0.11", "Pillow": "13.0.0"}


def require(ok, why):
    if not ok:
        raise ValueError(why)


def sha(p):
    with Path(p).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fingerprint(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    ).hexdigest()


def load(path):
    return json.loads(Path(path).read_bytes())


def write(path, obj):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    tmp.write_text(
        json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(tmp, p)


def lock(path, obj):
    if path.exists():
        require(load(path) == obj, f"Immutable record differs: {path}")
    else:
        write(path, obj)


def copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name("." + dst.name + ".tmp")
    shutil.copyfile(src, tmp)
    os.replace(tmp, dst)


def rows(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as f:
        return [{k.strip(): v.strip() for k, v in r.items()} for r in csv.DictReader(f)]


def csv_write(file, data):
    with file.open("w", newline="", encoding="utf-8") as f:
        out = csv.DictWriter(f, fieldnames=list(data[0]))
        out.writeheader()
        out.writerows(data)


def epoch_rows(path):
    hist = []
    for r in rows(path):
        parsed = {}
        for k, v in r.items():
            try:
                x = float(v)
            except ValueError:
                x = None
            parsed[k] = x if x is None or math.isfinite(x) else None
        require(
            parsed.get("epoch") == len(hist) + 1,
            "Nonconsecutive or duplicate results.csv epoch",
        )
        hist.append(parsed)
    return hist


def environment():
    import platform
    import torch, cv2

    pkgs = {
        n: version(n) for n in (*PIN, "numpy", "torch", "torchvision", "matplotlib")
    }
    require(all(pkgs[n] == p for n, p in PIN.items()), f"Package pins differ: {pkgs}")
    import ultralytics

    uf = Path(ultralytics.__file__).parent
    tracked = [
        "engine/trainer.py",
        "engine/validator.py",
        "models/yolo/detect/train.py",
        "models/yolo/detect/val.py",
        "nn/modules/head.py",
        "utils/loss.py",
        "utils/nms.py",
    ]
    return dict(
        packages=pkgs,
        ultralytics_revision=ULTRA,
        ultralytics_file_hashes={p: sha(uf / p) for p in tracked},
        python=platform.python_version(),
        cuda=torch.version.cuda,
        nccl=torch.distributed.is_nccl_available(),
        cudnn=torch.backends.cudnn.version(),
        opencv=cv2.__version__,
        gpus=[
            dict(
                name=torch.cuda.get_device_name(i),
                bytes=torch.cuda.get_device_properties(i).total_memory,
                free_bytes=torch.cuda.mem_get_info(i)[0],
            )
            for i in range(torch.cuda.device_count())
        ],
    )


def gate(path, name, status, **evidence):
    doc = load(path) if path.exists() else {}
    doc[name] = dict(status=status, **evidence)
    write(path, doc)


def git_sha(root):
    return subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
