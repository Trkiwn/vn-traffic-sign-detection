"""Portable, hashed train-state snapshots and strict restoration."""

import shutil
import tempfile
import torch
from core import *


def torch_read(path):
    # Only use for the official hash or checkpoints created or persisted by this project.
    return torch.load(path, map_location="cpu", weights_only=False)


def torch_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name("." + path.name + ".tmp")
    torch.save(data, tmp)
    os.replace(tmp, path)


def encode_run(run):
    files = [
        run / "spec.json",
        run / "lineage.json",
        run / "epochs.json",
        run / "training/args.yaml",
        run / "training/results.csv",
        run / "recovery/last-full.pt",
    ]
    native_best = run / "training/weights/best.pt"
    if native_best.exists():
        files.append(native_best)
    files += sorted((run / "candidates").glob("epoch-*.pt"))
    files += sorted((run / "candidates").glob("epoch-*.json"))
    files += sorted(run.glob("train-*.log"))
    for pattern in (
        "training_complete.json",
        "validation_complete.json",
        "acceptance.json",
        "selection.json",
        "smoke_complete.json",
        "benchmark.json",
        "rank-*-setup.json",
        "budget-after-*.json",
        "*_smoke*.json",
        "validation/*.json",
        "test/*.json",
        "figures/*",
    ):
        files.extend(f for f in sorted(run.glob(pattern)) if f.is_file())
    return files


def snapshot(run, destination):
    require(
        not destination.exists()
        and not destination.resolve().is_relative_to(run.resolve()),
        "Snapshot must be outside the active run and new",
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as t:
        stage = Path(t) / "snapshot"
        stage.mkdir()
        manifest = {}
        for f in encode_run(run):
            rel = f.relative_to(run)
            dst = stage / rel
            copy(f, dst)
            manifest[str(rel)] = sha(dst)
        write(
            stage / "persistence.json",
            dict(
                files=manifest,
                epoch=len(epoch_rows(stage / "training/results.csv")),
                spec_sha256=sha(stage / "spec.json"),
                lineage=load(stage / "lineage.json"),
            ),
        )
        verify_snapshot(stage)
        stage.rename(destination)
    return load(destination / "persistence.json")


def verify_snapshot(path):
    p = load(path / "persistence.json")
    for f, h in p["files"].items():
        q = path / f
        require(
            q.resolve().is_relative_to(path.resolve()) and sha(q) == h,
            "Persisted file hash mismatch: " + f,
        )
    require(
        p["spec_sha256"] == sha(path / "spec.json")
        and p["lineage"] == load(path / "lineage.json"),
        "Snapshot provenance",
    )
    require(
        p["epoch"]
        == len(epoch_rows(path / "training/results.csv"))
        == len(load(path / "epochs.json")),
        "Snapshot epochs",
    )
    return p


def resume_state(run, spec):
    p = run / "recovery/last-full.pt"
    ck = torch_read(p)
    ep = ck["epoch"] + 1
    csv_log = epoch_rows(run / "training/results.csv")
    embedded = ck["train_results"]
    require(
        spec == load(run / "spec.json")
        and ck.get("vgu_lineage") == load(run / "lineage.json"),
        "Resume specification or lineage differs",
    )
    require(
        0 < ep < 50
        and ck.get("optimizer")
        and ck.get("ema") is not None
        and "scaler" in ck
        and ck["updates"] > 0,
        "Missing recoverable checkpoint state",
    )
    require(
        ep == len(csv_log) == len(load(run / "epochs.json"))
        and embedded["epoch"] == list(range(1, ep + 1)),
        "Checkpoint history differs from CSV",
    )
    require(
        all(len(v) == ep for v in embedded.values()), "Embedded history column length"
    )
    expected = spec["training"]
    changed = {
        k: (expected[k], ck["train_args"].get(k))
        for k in expected
        if k != "device" and ck["train_args"].get(k) != expected[k]
    }
    require(not changed, f"Checkpoint args differ: {changed}")
    for e in spec["candidate_epochs"]:
        if e <= ep:
            validate_candidate(run, e)
    return ep


def validate_candidate(run, e):
    p = run / "candidates" / f"epoch-{e:02}.pt"
    m = load(p.with_suffix(".json"))
    require(
        m["epoch"] == e
        and m["sha256"] == sha(p)
        and m["spec_hash"] == sha(run / "spec.json"),
        "Candidate integrity",
    )
    return p


def restore(snapshot_dir, run):
    state = verify_snapshot(snapshot_dir)
    require(not run.exists(), "Restore destination already exists")
    run.mkdir(parents=True)
    for f in state["files"]:
        copy(snapshot_dir / f, run / f)
    return state


def capture(trainer, run, epoch, spec):
    ck = torch_read(trainer.last)
    require(
        ck["epoch"] == epoch - 1 and len(ck["train_results"]["epoch"]) == epoch,
        "Framework checkpoint epoch differs",
    )
    require(
        ck.get("optimizer") and ck.get("ema") is not None and "scaler" in ck,
        "Incomplete resumable state",
    )
    ck["vgu_lineage"] = load(run / "lineage.json")
    torch_write(run / "recovery/last-full.pt", ck)
    if epoch in spec["candidate_epochs"]:
        path = run / "candidates" / f"epoch-{epoch:02}.pt"
        require(not path.exists(), "Duplicate candidate")
        candidate = {
            k: ck[k] for k in ("epoch", "ema", "model", "train_args", "version")
        }
        torch_write(path, candidate)
        lock(
            path.with_suffix(".json"),
            dict(
                epoch=epoch,
                framework_epoch=ck["epoch"],
                sha256=sha(path),
                spec_hash=sha(run / "spec.json"),
            ),
        )
