"""Kaggle research entry point. Each mode writes evidence to an isolated run."""

import argparse
from pathlib import Path
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from core import *
from data import audit, stage

HERE = Path(__file__).resolve().parent
MODES = (
    "PREFLIGHT",
    "SMOKE_TEST",
    "EXPORT",
    "SMOKE_RESTORE",
    "TRAIN",
    "RESUME",
    "RESTORE_ARTIFACTS",
    "SELECT_CHECKPOINT",
    "EVALUATE_TEST",
    "BENCHMARK",
    "VISUALIZE",
    "ANALYZE",
)


def verified_weights(path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(".download-" + path.name)
        with (
            urllib.request.urlopen(WEIGHT_URL, timeout=120) as response,
            temp.open("wb") as f,
        ):
            shutil.copyfileobj(response, f)
        require(sha(temp) == WEIGHT_SHA, "Official initializer SHA-256 differs")
        os.replace(temp, path)
    require(sha(path) == WEIGHT_SHA, "Official YOLO26x asset fingerprint mismatch")
    return path


def resource_report(a, env):
    disk = shutil.disk_usage(a.work)
    return dict(
        kaggle=(Path("/kaggle/input").is_dir() and Path("/kaggle/working").is_dir()),
        gpus=env["gpus"],
        nccl=env["nccl"],
        free_gib=disk.free / 2**30,
        quota_hours=a.quota_hours,
        session_hours=a.session_hours,
        permissions="User confirms free GPU access in Kaggle Settings",
        budget_authorized=a.authorize,
        external_snapshot="Hash-validated files on a separate mount or reattached Kaggle output",
        network_required="Clone and official asset at setup, or attach trusted local copies",
    )


def ensure_kaggle_resources(r):
    require(
        r["kaggle"] and r["nccl"] and len(r["gpus"]) >= 2,
        "Requires a Kaggle session with two visible NCCL GPUs",
    )
    require(
        all("T4" in x["name"] for x in r["gpus"][:2]),
        "This frozen device configuration uses Tesla T4 x2",
    )
    require(
        r["free_gib"] >= 6,
        "Insufficient free space for staged PNGs/checkpoints in this session",
    )


def specification(a, d, env, w, smoke):
    from training import parameters
    from ultralytics.utils import DEFAULT_CFG_DICT
    from checkpoint import torch_read
    from inference import head_state

    init = torch_read(w)
    model = init["ema"] if init.get("ema") is not None else init["model"]
    head = head_state(model, 80)
    packages = env["packages"]
    keys = (
        "python",
        "cuda",
        "nccl",
        "cudnn",
        "opencv",
        "ultralytics_revision",
        "ultralytics_file_hashes",
    )
    return dict(
        schema=1,
        kind="gpu_smoke" if smoke else "full",
        track=a.track,
        dataset_fingerprint=d["fingerprint"],
        dataset_details=d,
        manifest_sha256=d["manifest_sha256"],
        upstream_git=VGU,
        weights=dict(
            url=WEIGHT_URL,
            sha256=sha(w),
            nc=head.nc,
            scale="x",
            reg_max=head.reg_max,
            architecture_fingerprint=fingerprint(model.yaml),
        ),
        code_sha256={p.name: sha(p) for p in sorted(HERE.glob("*.py"))},
        installed=dict(packages=packages, **{k: env[k] for k in keys}),
        hardware=[x["name"] for x in env["gpus"][:2]],
        training=parameters(),
        framework_defaults_sha256=fingerprint(DEFAULT_CFG_DICT),
        candidate_epochs=[1, 2] if smoke else EPOCHS,
        inference=PROTOCOL,
        checkpoint_rule="Maximum validation COCO map@[.50:.95], exact ties choose earliest epoch",
        planned_compute=dict(
            authorization=a.authorize,
            quota_hours=a.quota_hours,
            session_hours=a.session_hours,
            paid=False,
        ),
        resume_notes="Ultralytics EMA/FP16 optimizer/scaler recovery. No RNG, scheduler object or pending gradients in native format.",
    )


def worker_process(a, run, staged, weight, resume, stop, log):
    cmd = [
        sys.executable,
        "-m",
        "torch.distributed.run",
        "--standalone",
        "--nproc_per_node=2",
        str(HERE / "worker.py"),
        str(run),
        str(staged),
        str(weight),
        str(int(resume)),
        str(stop),
    ]
    env = {
        **os.environ,
        "YOLO_OFFLINE": "true",
        "YOLO_AUTOINSTALL": "false",
        "WANDB_MODE": "disabled",
        "COMET_MODE": "DISABLED",
        "MLFLOW_TRACKING_URI": "",
        "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
    }
    with log.open("x", encoding="utf-8") as f:
        p = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        try:
            for line in p.stdout:
                f.write(line)
                f.flush()
                print(line, end="", flush=True)
        except BaseException:
            p.terminate()
            p.wait()
            raise
        require(p.wait() == 0, f"Trainer failed. See {log}")
    require(
        all((run / f"rank-{i}-setup.json").exists() for i in (0, 1)),
        "Trainer did not report from both ranks",
    )


def export_evidence(a, run):
    from checkpoint import snapshot

    require(a.persist is not None, "Provide an explicit snapshot output directory")
    p = snapshot(run, a.persist)
    print(f"Snapshot verified for epoch {p['epoch']}: {a.persist}")
    return p


def execute(a):
    env = environment()
    resources = resource_report(a, env)
    local = (
        a.work / "yolo26x" / ("historical" if a.track == "A" else "scene_grouped")
    ).resolve()
    local.mkdir(parents=True, exist_ok=True)
    auditpath = local / "preflight"
    auditpath.mkdir(exist_ok=True)
    gp = auditpath / "gates.json"
    run = local / a.run_id

    def cached_data():
        d = load(auditpath / "dataset.json")
        require(
            sha(auditpath / "images.csv") == d["manifest_sha256"], "Stale dataset audit"
        )
        return d

    if a.mode == "PREFLIGHT":
        lock(
            auditpath / "environment-source.json",
            dict(
                packages=env["packages"],
                revision=ULTRA,
                hashes=env["ultralytics_file_hashes"],
            ),
        )
        write(auditpath / "resources.json", resources)
        gate(gp, "environment", "PASS", packages=env["packages"])
        d = audit(a.repo, a.data, a.track, auditpath)
        w = verified_weights(a.weights)
        gate(gp, "source", "PASS", git=VGU, initializer=sha(w), ultralytics=ULTRA)
        gate(gp, "dataset", "PASS", fingerprint=d["fingerprint"])
        for n in (
            "preprocessing",
            "forward_backward",
            "native_validation",
            "checkpoint",
            "cross_session_recovery",
            "resource_budget",
            "full_training",
        ):
            if not gp.exists() or n not in load(gp):
                gate(gp, n, "NOT_RUN")
        if not resources["kaggle"] or len(env["gpus"]) < 2:
            gate(
                gp,
                "resource_budget",
                "BLOCKED",
                reason="Kaggle T4 x2 and account quota unobserved",
            )
        print(json.dumps(resources, indent=2))
        print("Dataset", d["fingerprint"])
        return
    if a.mode == "EXPORT":
        export_evidence(a, run)
        return
    if a.mode == "RESTORE_ARTIFACTS":
        from checkpoint import restore, verify_snapshot

        require(a.restore is not None, "Specify the attached snapshot directory")
        d = cached_data()
        m = verify_snapshot(a.restore)
        require(
            load(a.restore / "spec.json")["dataset_fingerprint"] == d["fingerprint"],
            "Snapshot has different data",
        )
        restore(a.restore, run)
        print("Restored evidence to", run, "after epoch", m["epoch"])
        return
    if a.mode in ("SMOKE_TEST", "SMOKE_RESTORE", "TRAIN", "RESUME"):
        from checkpoint import (
            restore,
            resume_state,
            verify_snapshot,
            validate_candidate,
        )

        ensure_kaggle_resources(resources)
        # Revalidate bytes at every training/resume boundary.
        d = audit(a.repo, a.data, a.track, auditpath)
        w = verified_weights(a.weights)
        smoke = a.mode.startswith("SMOKE")
        resume = a.mode in ("SMOKE_RESTORE", "RESUME")
        require(
            (a.mode == "SMOKE_TEST") == (smoke and not resume), "Unexpected smoke mode"
        )
        if not smoke:
            if a.mode == "RESUME":
                require(a.restore is not None, "Attach verified snapshot")
                verify_snapshot(a.restore)
                statuses = load(a.restore / "acceptance.json")
            else:
                statuses = load(gp)
            for n in (
                "source",
                "dataset",
                "environment",
                "preprocessing",
                "forward_backward",
                "native_validation",
                "checkpoint",
                "cross_session_recovery",
            ):
                require(
                    statuses.get(n, {}).get("status") == "PASS", f"{n} gate is not PASS"
                )
            rec = statuses["cross_session_recovery"]
            require(
                rec["dataset_fingerprint"] == d["fingerprint"]
                and rec["packages"] == env["packages"]
                and rec["hardware"] == [x["name"] for x in env["gpus"][:2]],
                "Smoke gate does not cover this host/dataset",
            )
            require(
                rec["code_sha256"]
                == {p.name: sha(p) for p in sorted(HERE.glob("*.py"))},
                "Runtime source differs from recovery smoke",
            )
            budget = float(rec["projected_hours"])
            require(
                shutil.disk_usage(a.work).free >= rec["estimated_working_bytes"],
                "Measured smoke estimate exceeds free disk",
            )
            prior = (
                load(a.restore / "persistence.json")["epoch"]
                if a.mode == "RESUME"
                else 0
            )
            end = a.pause_epoch or 50
            require(
                prior < end <= 50, "Pause epoch must follow the last persisted epoch"
            )
            remaining = budget * (50 - prior) / 50
            segment = budget * (end - prior) / 50
            require(
                a.authorize
                and a.quota_hours >= remaining
                and a.session_hours >= segment,
                "Insufficient confirmed authorized GPU quota or session time for this segment",
            )
            if end < 50:
                require(
                    a.persist is not None,
                    "A paused segment must be exported to a new snapshot destination",
                )
            gate(
                gp,
                "resource_budget",
                "PASS",
                remaining_estimate_hours=remaining,
                segment_estimate_hours=segment,
                quota_hours=a.quota_hours,
                session_hours=a.session_hours,
            )
        if resume:
            require(
                a.restore is not None,
                "Attach or point to a verified persistent snapshot",
            )
            if a.mode == "SMOKE_RESTORE":
                require(
                    a.restore.resolve().is_relative_to(Path("/kaggle/input").resolve()),
                    "The cross-session smoke must be reattached under /kaggle/input",
                )
            manifest = verify_snapshot(a.restore)
            spec = load(a.restore / "spec.json")
            check = specification(a, d, env, w, smoke)
            require(
                all(spec[k] == v for k, v in check.items() if k != "planned_compute"),
                "Resume data/environment/protocol differs from source",
            )
            restore(a.restore, run)
            start_ep = resume_state(run, spec)
            require(
                a.mode != "SMOKE_RESTORE" or start_ep == 1,
                "Expected exactly one archived smoke epoch",
            )
            weight = run / "recovery/last-full.pt"
        else:
            require(not run.exists(), "Use a new, unique run ID")
            spec = specification(a, d, env, w, smoke)
            run.mkdir()
            lock(run / "spec.json", spec)
            lock(
                run / "lineage.json",
                dict(origin_run=a.run_id, spec_sha256=sha(run / "spec.json")),
            )
            start_ep = 0
            weight = w
        if not smoke:
            lock(run / "acceptance.json", statuses)
            write(
                run / f"budget-after-{start_ep:02}.json",
                dict(
                    quota_hours=a.quota_hours,
                    session_hours=a.session_hours,
                    segment_target=a.pause_epoch or 50,
                    authorized=a.authorize,
                ),
            )
        stage_started = time.monotonic()
        staged = stage(
            a.data,
            local / "staged" / ("gpu-smoke" if smoke else "full"),
            auditpath / "images.csv",
            [33, 16] if smoke else None,
        )
        staging_seconds = time.monotonic() - stage_started
        try:
            import fcntl

            with (a.work / ".gpu_session.lock").open("a") as active:
                fcntl.flock(active.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                worker_process(
                    a,
                    run,
                    staged,
                    weight,
                    resume,
                    (2 if resume else 1) if smoke else a.pause_epoch,
                    run / f"train-after-{start_ep:02}.log",
                )
        except Exception as e:
            gate(
                gp,
                "full_training" if not smoke else "gpu_smoke",
                "FAIL",
                reason=str(e),
                run=str(run),
            )
            raise
        epochs = load(run / "epochs.json")
        if smoke:
            from checkpoint import torch_read

            end = 2 if resume else 1
            require(
                len(epochs) == end and all(x["optimizer_updates"] > 0 for x in epochs),
                "Smoke optimizer/history incomplete",
            )
            ranks = [load(run / f"rank-{i}-setup.json") for i in (0, 1)]
            require(
                all(
                    x["per_device_batch"] == 2
                    and x["amp"]
                    and x["global_sampler_padding"] == 1
                    and x["resume_first_human_epoch"] == (2 if resume else 1)
                    for x in ranks
                ),
                "DDP smoke evidence differs",
            )
            from inference import evaluate

            for branch in ("one_to_many", "one_to_one"):
                result, records = evaluate(
                    validate_candidate(run, end),
                    a.data,
                    "validation",
                    "cuda:0",
                    branch,
                    4,
                )
                write(run / (branch + "_smoke.json"), result)
                write(run / (branch + "_smoke_predictions.json"), records)
            for n in (
                "preprocessing",
                "forward_backward",
                "native_validation",
                "checkpoint",
            ):
                gate(gp, n, "PASS", run=str(run), rank_setup=ranks)
            smoke_ck = run / "recovery/last-full.pt"
            ck = torch_read(smoke_ck)
            require(
                ck.get("optimizer")
                and ck.get("scaler")
                and ck["train_results"]["epoch"] == list(range(1, end + 1)),
                "GPU recoverable state is incomplete",
            )
            write(
                run / "smoke_complete.json",
                dict(epochs=end, checkpoint_sha256=sha(smoke_ck), rank_setup=ranks),
            )
            if resume:
                train_ratio = d["splits"]["train"]["images"] / 33
                val_ratio = d["splits"]["validation"]["images"] / 16
                epoch_seconds = max(
                    x["train_seconds"] * train_ratio
                    + x["validation_seconds"] * val_ratio
                    + max(
                        0,
                        x["wall_seconds"]
                        - x["train_seconds"]
                        - x["validation_seconds"],
                    )
                    for x in epochs
                )
                projected = (
                    (epoch_seconds * 50 + staging_seconds * train_ratio) * 1.25 / 3600
                )
                checkpoint_bytes = smoke_ck.stat().st_size
                candidate_bytes = validate_candidate(run, end).stat().st_size
                staged_bytes = sum(
                    f.stat().st_size for f in staged.parent.rglob("*.png")
                )
                storage = int(
                    (
                        staged_bytes * train_ratio
                        + checkpoint_bytes * 4
                        + candidate_bytes * len(EPOCHS)
                    )
                    * 1.25
                )
                gate(
                    gp,
                    "cross_session_recovery",
                    "PASS",
                    snapshot=str(a.restore),
                    from_epoch=1,
                    to_epoch=2,
                    projected_hours=projected,
                    estimated_working_bytes=storage,
                    mean_staged_png_bytes=staged_bytes / 49,
                    train_scale=train_ratio,
                    val_scale=val_ratio,
                    latest_full_bytes=checkpoint_bytes,
                    one_candidate_bytes=candidate_bytes,
                    ranks=ranks,
                    dataset_fingerprint=d["fingerprint"],
                    packages=env["packages"],
                    hardware=[x["name"] for x in env["gpus"][:2]],
                    code_sha256=spec["code_sha256"],
                )
            else:
                gate(
                    gp,
                    "cross_session_recovery",
                    "BLOCKED",
                    reason="Save snapshot externally, then reattach for SMOKE_RESTORE",
                )
            if a.persist:
                export_evidence(a, run)
        else:
            if a.pause_epoch and a.pause_epoch < 50:
                require(
                    len(epochs) == a.pause_epoch,
                    "Training did not reach its planned pause",
                )
                export_evidence(a, run)
                gate(
                    gp,
                    "full_training",
                    "NOT_RUN",
                    reason="Controlled pause",
                    completed_epochs=len(epochs),
                    snapshot=str(a.persist),
                )
                return
            require(
                len(epochs) == len(epoch_rows(run / "training/results.csv")) == 50,
                "Full run did not complete 50 epochs",
            )
            cands = {str(e): sha(validate_candidate(run, e)) for e in EPOCHS}
            lock(
                run / "training_complete.json",
                dict(
                    spec_sha256=sha(run / "spec.json"),
                    epoch_log=sha(run / "epochs.json"),
                    results_csv=sha(run / "training/results.csv"),
                    candidates=cands,
                ),
            )
            gate(gp, "full_training", "PASS", run=str(run))
            if a.persist:
                export_evidence(a, run)
        return
    from research import downstream

    downstream(a, run, auditpath, cached_data())


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=MODES)
    p.add_argument("--track", choices=("A", "B"), default="A")
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--data", type=Path)
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--weights", type=Path)
    p.add_argument("--run-id", default="yolo26x-track-a-01")
    p.add_argument("--pause-epoch", type=int, default=0)
    p.add_argument("--persist", type=Path)
    p.add_argument("--restore", type=Path)
    p.add_argument("--authorize", action="store_true")
    p.add_argument("--quota-hours", type=float, default=0)
    p.add_argument("--session-hours", type=float, default=0)
    p.add_argument("--eval-device", default="cuda:0")
    p.add_argument("--historical-predictions", type=Path)
    p.add_argument("--historical-weights", type=Path)
    a = p.parse_args()
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", a.run_id), "Invalid run ID")
    a.repo = a.repo.resolve()
    a.work = a.work.resolve()
    a.work.mkdir(exist_ok=True, parents=True)
    require(
        a.work != a.repo
        and not a.work.is_relative_to(a.repo / "dataset")
        and not a.work.is_relative_to(a.repo / "outputs"),
        "Use dedicated research work root outside inputs and historical outputs",
    )
    a.data = (
        a.data
        or a.repo
        / "dataset"
        / ("model_ready" if a.track == "A" else "model_ready_scene_group_v2")
    ).resolve()
    a.weights = (a.weights or a.work / "official/yolo26x.pt").resolve()
    return a


if __name__ == "__main__":
    execute(parse())
