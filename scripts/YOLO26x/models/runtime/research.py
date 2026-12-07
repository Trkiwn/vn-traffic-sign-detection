"""Validation-only selection, sealed final testing and paired statistics."""

from contextlib import redirect_stdout
from io import StringIO
import numpy as np
from core import *
from checkpoint import validate_candidate
from data import coco_path
from inference import evaluate, score


def expected(run, d):
    spec = load(run / "spec.json")
    require(
        spec["kind"] == "full"
        and spec["candidate_epochs"] == EPOCHS
        and spec["inference"] == PROTOCOL,
        "Expected the frozen full run",
    )
    require(
        d["fingerprint"] == spec["dataset_fingerprint"] and d["track"] == spec["track"],
        "Dataset identity differs",
    )
    from run import HERE

    require(
        spec["code_sha256"] == {p.name: sha(p) for p in sorted(HERE.glob("*.py"))},
        "Experiment code differs from specification",
    )
    complete = load(run / "training_complete.json")
    require(
        complete["spec_sha256"] == sha(run / "spec.json")
        and complete["epoch_log"] == sha(run / "epochs.json")
        and len(load(run / "epochs.json"))
        == len(epoch_rows(run / "training/results.csv"))
        == 50
        and complete["results_csv"] == sha(run / "training/results.csv"),
        "Training completion record differs",
    )
    for e in EPOCHS:
        require(
            sha(validate_candidate(run, e)) == complete["candidates"][str(e)],
            "Candidate changed",
        )
    return spec


def verify_split(data, auditpath, d, split):
    from data import coco_path

    require(
        sha(coco_path(data, split)) == d["splits"][split]["annotation_sha256"],
        "Annotation hash differs",
    )
    for r in rows(auditpath / "images.csv"):
        if r["split"] == split:
            require(
                sha(data / "images" / split / r["file_name"]) == r["sha256"],
                "Image hash differs from experiment",
            )


def chosen_epoch(metrics):
    require(
        all(isinstance(v, float) and 0 <= v <= 1 for v in metrics.values()),
        "Invalid candidate AP",
    )
    return max(sorted(metrics), key=metrics.get)


def selection(run):
    s = load(run / "selection.json")
    e = s["epoch"]
    require(
        s["inference"] == PROTOCOL and s["spec_sha256"] == sha(run / "spec.json"),
        "Selection protocol mismatch",
    )
    require(
        s["checkpoint_sha256"] == sha(validate_candidate(run, e)),
        "Selection checkpoint changed",
    )
    table = run / "validation" / "checkpoints.json"
    require(
        sha(table) == s["validation_results_sha256"],
        "Validation selection evidence changed",
    )
    results = {int(r["epoch"]): r["map"] for r in load(table)}
    require(
        sorted(results) == EPOCHS
        and e == chosen_epoch(results)
        and s["map"] == results[e],
        "Selection rule mismatch",
    )
    return s, validate_candidate(run, e)


def select(run, a, d):
    out = run / "validation"
    out.mkdir(exist_ok=True)
    metrics = {}
    for e in EPOCHS:
        cp = validate_candidate(run, e)
        base = out / f"epoch-{e:02}"
        res = base.with_suffix(".json")
        pred = base.with_suffix(".predictions.json")
        if res.exists():
            r = load(res)
            require(
                r["checkpoint_sha256"] == sha(cp)
                and r["inference"] == PROTOCOL
                and r["dataset_fingerprint"] == d["fingerprint"]
                and r["predictions_sha256"] == sha(pred)
                and r["evaluated_ids"]
                == sorted(
                    x["id"] for x in load(coco_path(a.data, "validation"))["images"]
                ),
                "Cached evaluation differs",
            )
        else:
            r, ps = evaluate(cp, a.data, "validation", a.eval_device)
            write(pred, ps)
            write(
                res,
                {
                    **r,
                    "dataset_fingerprint": d["fingerprint"],
                    "predictions_sha256": sha(pred),
                },
            )
        metrics[e] = r["metrics"]["map"]
        print("Validation candidate", e, metrics[e], flush=True)
    table = out / "checkpoints.json"
    lock(table, [dict(epoch=k, map=v) for k, v in metrics.items()])
    selected = chosen_epoch(metrics)
    lock(
        run / "selection.json",
        dict(
            epoch=selected,
            map=metrics[selected],
            checkpoint_sha256=sha(validate_candidate(run, selected)),
            validation_results_sha256=sha(table),
            spec_sha256=sha(run / "spec.json"),
            inference=PROTOCOL,
            dataset_fingerprint=d["fingerprint"],
        ),
    )
    lock(
        run / "validation_complete.json",
        dict(selection_sha256=sha(run / "selection.json"), epochs=EPOCHS),
    )
    return selection(run)


def test(run, a, auditpath, d):
    s, cp = selection(run)
    require(
        load(run / "validation_complete.json")["selection_sha256"]
        == sha(run / "selection.json"),
        "Selection incomplete",
    )
    out = run / "test"
    out.mkdir(exist_ok=True)
    require(not (out / "complete.json").exists(), "Completed final test already exists")
    lock(
        out / "frozen_test.json",
        dict(
            selection_sha256=sha(run / "selection.json"),
            checkpoint_sha256=sha(cp),
            dataset_fingerprint=d["fingerprint"],
            inference=PROTOCOL,
        ),
    )
    r, p = evaluate(cp, a.data, "test", a.eval_device)
    write(out / "predictions.json", p)
    r.update(
        epoch=s["epoch"],
        dataset_fingerprint=d["fingerprint"],
        prediction_sha256=sha(out / "predictions.json"),
    )
    write(out / "metrics.json", r)
    clean = {}
    for t, ids in load(auditpath / "filtered_test_ids.json").items():
        clean[t] = dict(test_ids=ids, **score(coco_path(a.data, "test"), p, ids))
    write(out / "filtered.json", clean)
    lock(
        out / "complete.json",
        {
            k: sha(out / k)
            for k in (
                "metrics.json",
                "predictions.json",
                "frozen_test.json",
                "filtered.json",
            )
        },
    )
    print("Final test mAP", r["metrics"]["map"])


def checked_test(run):
    require(
        all(
            sha(run / "test" / p) == h
            for p, h in load(run / "test/complete.json").items()
        ),
        "Test artifact was changed",
    )
    s, cp = selection(run)
    t = load(run / "test/metrics.json")
    require(
        t["checkpoint_sha256"] == sha(cp)
        and t["dataset_fingerprint"] == s["dataset_fingerprint"]
        and t["inference"] == PROTOCOL,
        "Test mismatch",
    )
    return t, cp


def paired(repo, data, predict_paths, subsets, output, replicates=1000):
    import sys
    from pycocotools.coco import COCO

    sys.path.insert(0, str(repo / "scripts/analysis"))
    from clean_test_and_bootstrap import prepare_model, analyse_subset, stem_key

    with redirect_stdout(StringIO()):
        gt = COCO(str(coco_path(data, "test")))
    ids = sorted(gt.imgs)
    for path in predict_paths.values():
        ps = load(path)
        require(
            ps
            and {p["image_id"] for p in ps} <= gt.imgs.keys()
            and {p["category_id"] for p in ps} <= gt.cats.keys(),
            "Archival predictions do not match the fixed test IDs/categories",
        )
    models = {
        n: prepare_model(gt, path, check=True) for n, path in predict_paths.items()
    }
    order = sorted(
        range(len(ids)), key=lambda i: stem_key(Path(gt.imgs[ids[i]]["file_name"]).stem)
    )
    ans = {}
    for title, subset in {"full": ids, **subsets}.items():
        keep = set(subset)
        require(keep and keep <= gt.imgs.keys(), "Invalid paired cohort")
        ans[title] = analyse_subset(
            models, [i for i in order if ids[i] in keep], len(ids), 10, replicates, 42
        )
    write(
        output,
        dict(
            block_size=10,
            replicates=replicates,
            seed=42,
            annotation_sha256=sha(coco_path(data, "test")),
            predictions={n: sha(p) for n, p in predict_paths.items()},
            results=ans,
        ),
    )
    return ans


def downstream(a, run, auditpath, d):
    expected(run, d)
    pinned = load(run / "spec.json")["installed"]["packages"]
    require(
        environment()["packages"] == pinned,
        "Use the frozen package versions for scoring",
    )
    mode = a.mode
    if mode == "SELECT_CHECKPOINT":
        verify_split(a.data, auditpath, d, "validation")
        select(run, a, d)
        return
    if mode == "EVALUATE_TEST":
        verify_split(a.data, auditpath, d, "test")
        test(run, a, auditpath, d)
        return
    if mode == "VISUALIZE":
        from visuals import run_plots

        run_plots(run, a.data, auditpath)
        return
    result, cp = checked_test(run)
    verify_split(a.data, auditpath, d, "test")
    if mode == "BENCHMARK":
        from speed import bench

        bench(a, run, d, cp)
        return
    require(
        mode == "ANALYZE" and a.track == "A" and a.historical_predictions,
        "Paired tests require Track A and archived predictions",
    )
    from pathlib import Path

    names = ("RT-DETR R50vd", "Faster R-CNN", "YOLO11s")
    paths = {
        n: a.historical_predictions / f"{f}.json"
        for n, f in zip(names, ("rtdetr", "faster", "yolo11s"))
    }
    known = load(Path(__file__).parent / "configs/historical_predictions.json")
    require(
        all(sha(p) == known[p.stem] for p in paths.values()),
        "Historical archived predictions differ",
    )
    paths["YOLO26x"] = run / "test/predictions.json"
    out = run / "test" / "paired_block_bootstrap.json"
    require(not out.exists(), "Bootstrap evidence already exists")
    paired(a.repo, a.data, paths, load(auditpath / "filtered_test_ids.json"), out)
