"""Explicit YOLO26 head activation, scoring and shared COCO evaluation."""

from contextlib import redirect_stdout
from io import StringIO
from collections import Counter
import numpy as np
import torch
from ultralytics.nn.tasks import load_checkpoint
from ultralytics.utils.nms import non_max_suppression
from PIL import Image
from core import *
from data import coco_path

NAMES = (
    "map",
    "ap50",
    "ap75",
    "ap_small",
    "ap_medium",
    "ap_large",
    "ar1",
    "ar10",
    "ar100",
    "ar_small",
    "ar_medium",
    "ar_large",
)


def prepared(image, device):
    a = np.array(image.resize((640, 640), Image.Resampling.BICUBIC), copy=True)
    return torch.from_numpy(a).to(device).permute(2, 0, 1).float().div_(255.0)


def head_state(model, nc):
    head = model.model[-1]
    require(
        head.nc == nc
        and head.reg_max == 1
        and head.cv2 is not None
        and head.one2one_cv2 is not None,
        "Expected unfused dual YOLO26 heads",
    )
    require(model.yaml.get("scale") == "x", "Expected standard x architecture")
    return head


def tensor(raw):
    return raw[0] if isinstance(raw, (tuple, list)) else raw


def postprocess(raw, branch):
    pred = tensor(raw).float()
    if branch == "one_to_many":
        require(
            pred.ndim == 3 and pred.shape[1:] == (56, 8400),
            f"Wrong one-to-many shape {tuple(pred.shape)}",
        )
    else:
        require(
            pred.ndim == 3 and pred.shape[1:] == (100, 6),
            f"Wrong one-to-one shape {tuple(pred.shape)}",
        )
    return non_max_suppression(
        pred,
        conf_thres=0.001,
        iou_thres=0.7,
        nc=52,
        max_det=100,
        multi_label=False,
        agnostic=False,
        end2end=branch == "one_to_one",
    )


class Detector:
    def __init__(self, path, device, branch="one_to_many"):
        require(branch in ("one_to_many", "one_to_one"), "Unsupported branch")
        self.device = torch.device(device)
        self.branch = branch
        net, _ = load_checkpoint(str(path), device=self.device, fuse=False)
        head = head_state(net, 52)
        self.names = {int(k): v for k, v in net.names.items()}
        self.unfused_params = sum(p.numel() for p in net.parameters())
        net.end2end = branch == "one_to_one"
        head.max_det = 100
        self.net = net.eval().fuse(verbose=False)
        require(
            head.end2end == (branch == "one_to_one")
            and (head.cv2 is None if head.end2end else head.one2one_cv2 is None),
            "Expected fused active head only",
        )
        self.fused_params = sum(p.numel() for p in self.net.parameters())


def original_boxes(pred, width, height):
    boxes = pred[:, :4].clone()
    boxes[:, [0, 2]] = (boxes[:, [0, 2]] * width / 640).clamp(0, width)
    boxes[:, [1, 3]] = (boxes[:, [1, 3]] * height / 640).clamp(0, height)
    return boxes


@torch.inference_mode()
def predict(det, root, split, limit=None, batch=2):
    truth = load(coco_path(root, split))
    ims = sorted(truth["images"], key=lambda im: im["id"])[:limit]
    require(
        det.names == {c["id"] - 1: c["name"] for c in truth["categories"]},
        "Checkpoint class mapping",
    )
    records = []
    for i in range(0, len(ims), batch):
        group = ims[i : i + batch]
        pixels = []
        for im in group:
            with Image.open(root / "images" / split / im["file_name"]) as img:
                pixels.append(prepared(img.convert("RGB"), det.device))
        dets = postprocess(det.net(torch.stack(pixels)), det.branch)
        require(len(dets) == len(group), "Inference batch shape")
        for im, d in zip(group, dets):
            require(len(d) <= 100, "Global detection cap violated")
            b = original_boxes(d, im["width"], im["height"])
            for (x, y, x2, y2), score, c in zip(
                b.tolist(), d[:, 4].tolist(), d[:, 5].tolist()
            ):
                require(
                    c == int(c) and 0 <= c < 52 and 0.001 <= score <= 1,
                    "Detection value or class mapping",
                )
                if x2 > x and y2 > y:
                    records.append(
                        dict(
                            image_id=im["id"],
                            category_id=int(c) + 1,
                            bbox=[x, y, x2 - x, y2 - y],
                            score=score,
                        )
                    )
    return records, [x["id"] for x in ims]


def score(truth, records, ids=None, strict=True):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval

    with redirect_stdout(StringIO()):
        gt = COCO(str(truth))
        ids = sorted(gt.imgs) if ids is None else sorted(ids)
        ids_set = set(ids)
        require(
            ids and len(ids_set) == len(ids) and ids_set <= gt.imgs.keys(),
            "Invalid image cohort",
        )
        counts = Counter()
        for r in records:
            if r["image_id"] not in ids_set:
                continue
            x, y, w, h = r["bbox"]
            im = gt.imgs[r["image_id"]]
            require(
                r["category_id"] in gt.cats
                and np.isfinite([x, y, w, h, r["score"]]).all()
                and min(w, h) > 0,
                "Bad detection",
            )
            if strict:
                require(
                    min(x, y) >= 0
                    and x + w <= im["width"] + 1e-4
                    and y + h <= im["height"] + 1e-4
                    and 0.001 <= r["score"] <= 1,
                    "Predicted box bounds or score",
                )
            counts[r["image_id"]] += 1
        require(
            not strict or all(n <= 100 for n in counts.values()), "Global detection cap"
        )
        rows = [r.copy() for r in records if r["image_id"] in ids_set]
        if rows:
            dt = gt.loadRes(rows)
        else:
            dt = COCO()
            dt.dataset = {**gt.dataset, "annotations": []}
            dt.createIndex()
        ev = COCOeval(gt, dt, "bbox")
        ev.params.imgIds = ids
        ev.evaluate()
        ev.accumulate()
        ev.summarize()
    present = Counter(
        a["category_id"]
        for a in gt.anns.values()
        if a["image_id"] in ids_set and not a.get("iscrowd", 0)
    )
    curves = {}
    ap = {}
    for j, cid in enumerate(ev.params.catIds):
        pr = ev.eval["precision"][:, :, j, 0, 2]
        valid = pr >= 0
        ap[str(cid)] = dict(
            name=gt.cats[cid]["name"],
            ap=float(pr[valid].mean()) if valid.any() else None,
            objects=present[cid],
        )
        curves[str(cid)] = np.where(pr[0] >= 0, pr[0], np.nan)
    curve = np.stack(list(curves.values()))
    mask = np.isfinite(curve)
    avg = np.divide(
        np.nansum(curve, axis=0),
        mask.sum(axis=0),
        out=np.zeros(curve.shape[1]),
        where=mask.sum(axis=0) > 0,
    )
    return dict(
        metrics={k: float(v) if v >= 0 else None for k, v in zip(NAMES, ev.stats)},
        per_class=ap,
        image_count=len(ids),
        predictions=len(rows),
        ground_truth=sum(a["image_id"] in ids_set for a in gt.anns.values()),
        classes_with_support=sum(bool(n) for n in present.values()),
        recall_axis=ev.params.recThrs.tolist(),
        mean_precision_at_iou50=avg.tolist() if mask.any() else None,
        coco=dict(
            maxDets=ev.params.maxDets,
            iouThrs=ev.params.iouThrs.tolist(),
            areaRng=ev.params.areaRng,
        ),
    )


def evaluate(path, root, split, device, branch="one_to_many", limit=None):
    det = Detector(path, device, branch)
    rows, ids = predict(det, root, split, limit)
    result = score(coco_path(root, split), rows, ids)
    result.update(
        checkpoint_sha256=sha(path),
        inference={**PROTOCOL, "branch": branch},
        evaluated_ids=ids,
        unfused_parameters=det.unfused_params,
        fused_parameters=det.fused_params,
    )
    return result, rows
