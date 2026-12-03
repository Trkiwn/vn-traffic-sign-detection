"""Measure real instantiated 52-class model variants without downloading five weights."""

import argparse
from copy import deepcopy
import torch
from ultralytics.nn.tasks import DetectionModel
from core import *
from inference import tensor

OFFICIAL = {
    "n": [2.4, 5.5, 40.9, 40.1, 1.7],
    "s": [9.5, 20.9, 48.6, 47.8, 2.5],
    "m": [20.4, 68.4, 53.1, 52.5, 4.7],
    "l": [24.8, 86.8, 55.0, 54.4, 6.2],
    "x": [55.7, 194.4, 57.5, 56.9, 11.8],
}


def total(model):
    return sum(p.numel() for p in model.parameters())


def counts():
    ans = []
    for name, baseline in OFFICIAL.items():
        model = DetectionModel(f"yolo26{name}.yaml", nc=52, verbose=False).eval()
        h = model.model[-1]
        one = total(h.one2one_cv2) + total(h.one2one_cv3)
        many = total(h.cv2) + total(h.cv3)
        fused = {}
        for mode in ("one_to_many", "one_to_one"):
            m = deepcopy(model)
            m.end2end = mode == "one_to_one"
            m.model[-1].max_det = 100
            m.fuse(verbose=False)
            fused[mode] = total(m)
            if name == "x":
                with torch.inference_mode():
                    shape = list(tensor(m(torch.zeros(1, 3, 640, 640))).shape)
                require(
                    shape == ([1, 100, 6] if mode == "one_to_one" else [1, 56, 8400]),
                    "Head output shape",
                )
                fused[mode + "_shape"] = shape
            del m
        ans.append(
            dict(
                variant="YOLO26" + name,
                classes=52,
                reg_max=h.reg_max,
                total_training=total(model),
                trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                unfused_inference=total(model),
                backbone_and_neck=total(model) - one - many,
                one_to_many_head=many,
                one_to_one_head=one,
                one_to_many_retained_unfused=total(model) - one,
                one_to_one_retained_unfused=total(model) - many,
                fused=fused,
                published_coco=dict(
                    zip(
                        ("params_m", "GFLOPs", "AP_NMS", "AP_E2E", "T4_TensorRT_ms"),
                        baseline,
                    )
                ),
            )
        )
    return ans


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    a = p.parse_args()
    write(a.out, counts())
    print(a.out)
