"""Render observed data only. Supports reports generated before or after final testing."""

from collections import defaultdict
import numpy as np
from PIL import Image, ImageDraw
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from core import *
from data import coco_path


def setup():
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
            "axes.titleweight": "bold",
            "axes.grid": True,
            "grid.alpha": 0.15,
        }
    )


def save(fig, path):
    fig.savefig(path.with_suffix(".png"), dpi=200, bbox_inches="tight")
    fig.savefig(path.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def plot_scales(data, out):
    setup()
    fig, ax = plt.subplots(figsize=(10, 4.6), layout="constrained")
    names = [r["variant"] for r in data]
    x = np.arange(len(names))
    ax.bar(
        x - 0.16,
        [r["total_training"] / 1e6 for r in data],
        0.32,
        label="52-class dual-head training",
        color="#155e75",
    )
    ax.bar(
        x + 0.16,
        [r["fused"]["one_to_many"] / 1e6 for r in data],
        0.32,
        label="52-class fused NMS inference",
        color="#55a89d",
    )
    for y, c, l in [
        (42.8, "#9c452e", "RT-DETR (archived)"),
        (43.5, "#81604d", "Faster R-CNN (archived)"),
        (9.4, "#5674bc", "YOLO11s (archived)"),
    ]:
        ax.axhline(y, color=c, lw=1, linestyle="--", label=f"{l} · {y:.1f}M")
    ax.set(
        xticks=x,
        xticklabels=names,
        ylabel="Parameters (millions)",
        title="YOLO26 capacity on 52 VNTS classes",
    )
    ax.legend(fontsize=8, ncol=2)
    save(fig, out / "model_capacity")


def checkpoint_fig(run, out):
    r = load(run / "epochs.json")
    ep = [x["epoch"] for x in r]
    tr = [x["loss_total"]["train"] for x in r]
    val = [x["loss_total"]["val"] for x in r]
    fig, ax = plt.subplots(figsize=(10, 5))
    other = ax.twinx()
    ax.plot(ep, tr, label="Train loss", c="#286ccd")
    ax.plot(ep, val, label="Validation loss", c="#e98630")
    valid = [i for i, v in enumerate(val) if v is not None]
    if valid:
        i = min(valid, key=lambda i: val[i])
        ax.scatter(
            ep[i],
            val[i],
            marker="D",
            c="#bd2727",
            label=f"Min validation loss · {ep[i]}",
        )
    native = [x["native_metrics"].get("metrics/mAP50-95(B)") for x in r]
    if any(x is not None for x in native):
        other.plot(
            ep,
            native,
            c="#49a286",
            alpha=0.55,
            label="Ultralytics native validation mAP",
        )
    f = run / "validation/checkpoints.json"
    if f.exists():
        tab = load(f)
        other.scatter(
            [x["epoch"] for x in tab],
            [x["map"] for x in tab],
            c="#10724f",
            label="COCOeval candidate AP",
        )
        s = load(run / "selection.json")
        other.scatter(
            s["epoch"],
            s["map"],
            c="#e1a500",
            edgecolors="#765400",
            marker="*",
            s=210,
            label=f"Selected · {s['epoch']}",
        )
    ax.set(
        xlabel="Completed epoch",
        ylabel="Weighted training objective",
        title="YOLO26x validation and checkpoint selection",
    )
    other.set(ylabel="Validation mAP @ IoU .50–.95", ylim=(0, 1))
    other.grid(False)
    a, la = ax.get_legend_handles_labels()
    b, lb = other.get_legend_handles_labels()
    ax.legend(a + b, la + lb, fontsize=8)
    save(fig, out / "checkpoint_selection")


def leakage_plot(audit, out):
    a = load(audit / "dataset.json")
    x = [int(t) for t in a["near_duplicates"]]
    n = a["splits"]["test"]["images"]
    y = [
        100 * v["test_images_with_train_or_validation"] / n
        for v in a["near_duplicates"].values()
    ]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(x, y, marker="o", c="#007668")
    ax.set(
        xticks=x,
        xlabel="Maximum dHash Hamming distance",
        ylabel="Test images flagged (%)",
        ylim=(-2, 100),
        title=f"VNTS track {a['track']} · near-neighbour sensitivity",
    )
    save(fig, out / "leakage")


def confusion_and_examples(gt, preds, root, out):
    ims = {i["id"]: i for i in gt["images"]}
    aa = defaultdict(list)
    pp = defaultdict(list)
    for a in gt["annotations"]:
        if not a.get("iscrowd", 0):
            aa[a["image_id"]].append(a)
    for d in preds:
        pp[d["image_id"]].append(d)
    counts = np.zeros((53, 53), int)
    summ = []

    def iou(a, b):
        x, y, w, h = a
        y0, y1, W, H = b
        inter = max(0, min(x + w, y0 + W) - max(x, y0)) * max(
            0, min(y + h, y1 + H) - max(y, y1)
        )
        return inter / (w * h + W * H - inter)

    for i in sorted(ims):
        a = aa[i]
        p = [v for v in pp[i] if v["score"] >= 0.25]
        choices = sorted(
            (
                (-iou(g["bbox"], d["bbox"]), j, k)
                for j, g in enumerate(a)
                for k, d in enumerate(p)
            ),
            key=lambda t: t,
        )
        ai = set()
        pi = set()
        wrong = 0
        for dist, j, k in choices:
            if dist > -0.5:
                break
            if j in ai or k in pi:
                continue
            ai.add(j)
            pi.add(k)
            c = a[j]["category_id"]
            d = p[k]["category_id"]
            counts[c - 1, d - 1] += 1
            wrong += c != d
        for j, g in enumerate(a):
            if j not in ai:
                counts[g["category_id"] - 1, 52] += 1
        for k, d in enumerate(p):
            if k not in pi:
                counts[52, d["category_id"] - 1] += 1
        summ.append(
            dict(
                id=i,
                unmatched_gt=len(a) - len(ai),
                unmatched_pred=len(p) - len(pi),
                wrong_class=int(wrong),
            )
        )
    fig, ax = plt.subplots(figsize=(12, 11), layout="constrained")
    cl = [str(i) for i in range(1, 53)] + ["BG"]
    fig.colorbar(
        ax.imshow(
            np.log1p(counts), cmap="mako" if "mako" in plt.colormaps() else "Blues"
        ),
        ax=ax,
        label="log(1 + count)",
    )
    ax.set(
        xticks=range(53),
        yticks=range(53),
        xticklabels=cl,
        yticklabels=cl,
        xlabel="Predicted COCO category",
        ylabel="True COCO category",
        title="Diagnostic confusion · score ≥0.25 · greedy IoU ≥0.50",
    )
    ax.tick_params(labelsize=6)
    save(fig, out / "confusion")
    write(
        out / "confusion.json",
        dict(
            class_order=cl,
            score=0.25,
            iou=0.5,
            counts=counts.tolist(),
            image_counts=summ,
        ),
    )
    chosen = []
    used = set()
    for title, key in [
        ("Unmatched ground truth", "unmatched_gt"),
        ("Unmatched predictions", "unmatched_pred"),
        ("Wrong class", "wrong_class"),
    ]:
        r = next(
            (
                r
                for r in sorted(summ, key=lambda r: (-r[key], r["id"]))
                if r["id"] not in used and r[key]
            ),
            None,
        )
        if r:
            used.add(r["id"])
            chosen.append((title, r["id"]))
    chosen.extend(("Test example", i) for i in sorted(ims)[:3] if i not in used)
    if not chosen:
        return
    fig, axs = plt.subplots(2, 3, figsize=(12, 7), layout="constrained")
    for ax in axs.flat:
        ax.axis("off")
    for ax, (title, i) in zip(axs.flat, chosen):
        with Image.open(root / "images/test" / ims[i]["file_name"]) as im:
            rgb = im.convert("RGB")
        pen = ImageDraw.Draw(rgb)
        for entries, col, need_filter in [
            (aa[i], "#33e0ff", False),
            (pp[i], "#ff9e39", True),
        ]:
            for r in entries:
                if need_filter and r["score"] < 0.25:
                    continue
                x, y, w, h = r["bbox"]
                pen.rectangle((x, y, x + w, y + h), outline=col, width=3)
        ax.imshow(rgb)
        ax.set_title(f"{title} · {ims[i]['file_name']}", fontsize=9)
    fig.suptitle("Cyan: ground truth · orange: predictions (score ≥0.25)")
    save(fig, out / "test_examples")


def run_plots(run, root, audit):
    setup()
    out = run / "figures"
    out.mkdir(exist_ok=True)
    checkpoint_fig(run, out)
    leakage_plot(audit, out)
    if not (run / "test/complete.json").exists():
        return
    from research import checked_test

    test, _ = checked_test(run)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(test["recall_axis"], test["mean_precision_at_iou50"], c="#047c70")
    ax.set(
        xlabel="Recall",
        ylabel="Interpolated precision",
        ylim=(0, 1.02),
        title="Macro COCO precision–recall at IoU 0.50",
    )
    save(fig, out / "precision_recall")
    data = [v for v in test["per_class"].values() if v["ap"] is not None]
    data.sort(key=lambda r: r["ap"])
    fig, ax = plt.subplots(figsize=(9, max(5, len(data) * 0.29)), layout="constrained")
    ax.barh(
        [f"{r['name']} · n={r['objects']}" for r in data],
        [r["ap"] for r in data],
        color="#1d8a80",
    )
    ax.set(
        xlim=(0, 1),
        xlabel="COCO AP @ IoU .50–.95",
        title="Per-class AP and ground-truth support",
    )
    save(fig, out / "per_class_ap")
    metrics = test["metrics"]
    support = [
        (k, metrics["ap_" + k])
        for k in ("small", "medium", "large")
        if metrics["ap_" + k] is not None
    ]
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.bar([k for k, _ in support], [v for _, v in support], color="#237996")
    ax.set(ylabel="COCO AP", ylim=(0, 1), title="AP by native-coordinate object size")
    save(fig, out / "size_ap")
    confusion_and_examples(
        load(coco_path(root, "test")), load(run / "test/predictions.json"), root, out
    )
    if (run / "benchmark.json").exists():
        b = load(run / "benchmark.json")
        r = [v for v in b["rows"] if v["key"] == "yolo26x"]
        fig, ax = plt.subplots(figsize=(7, 4))
        for v in r:
            ax.scatter(v["e2e_ms"]["p50"], metrics["map"], label=v["precision"])
        ax.set(
            xlabel="p50 decoded-image latency (ms)",
            ylabel="Test COCO mAP",
            ylim=(0, 1),
            title="Selected YOLO26x checkpoint on Tesla T4",
        )
        ax.legend()
        save(fig, out / "accuracy_latency")
    bp = run / "test/paired_block_bootstrap.json"
    if bp.exists():
        b = load(bp)["results"]["full"]["differences"]
        items = [(k, v) for k, v in b.items() if "YOLO26x" in k]
        fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
        for i, (k, v) in enumerate(items):
            ax.plot(v["ci"], [i, i], c="#047c70")
            ax.scatter(v["point"], i, c="#047c70")
        ax.set(
            yticks=range(len(items)),
            yticklabels=[k for k, _ in items],
            xlabel="Paired COCO mAP difference",
            title="Full-test paired block-bootstrap 95% intervals",
        )
        ax.axvline(0, c="#777", ls="--")
        save(fig, out / "bootstrap")
