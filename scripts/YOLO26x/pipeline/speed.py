"""Use the historical benchmark loop with a branch-verified YOLO26 adapter."""

import gc
import sys
import torch
from types import SimpleNamespace
from core import *
from inference import Detector, prepared, postprocess, original_boxes


def bench(a, run, d, cp):
    require(not (run / "benchmark.json").exists(), "Benchmark already archived")
    sys.path.insert(0, str(a.repo / "scripts/benchmark"))
    import benchmark_inference as b

    runtime = b.make_runtime(a.eval_device)
    require(
        runtime.is_cuda and "T4" in torch.cuda.get_device_name(runtime.device),
        "Matched benchmark needs one Tesla T4",
    )
    images, ids = b.load_images(a.data / "images/test", 100, 42)
    require(len(ids) == 100, "Expected 100 decoded test images")

    class Adapter(b.TorchAdapter):
        def __init__(self, fp16):
            super().__init__(runtime, fp16)
            self.det = Detector(cp, self.device)
            self.params = self.det.unfused_params
            self.fused_params = self.det.fused_params
            _, self.weights_bytes = b.module_size(self.det.net)

        def preprocess(self, img):
            return prepared(img, self.device).unsqueeze(0)

        def _infer(self, x):
            return self.det.net(x)

        def postprocess(self, x, size):
            det = postprocess(x, "one_to_many")[0]
            return original_boxes(det, *size).cpu(), det[:, 4].cpu(), det[:, 5].cpu()

        def example_input(self):
            return torch.zeros(1, 3, 640, 640, device=self.device)

    modes = [("yolo26x", False), ("yolo26x", True)]
    factories = {"yolo26x": lambda fp: Adapter(fp)}
    if a.historical_weights:
        require(a.track == "A", "Historical rebenchmark requires Track A")
        hw = a.historical_weights
        wm = load(hw / "matched_checkpoints.json")
        ck = {
            name: hw / wm[name]["file"] for name in ("rtdetr", "faster_rcnn", "yolo11s")
        }
        require(
            [wm[x]["selected_epoch"] for x in ck] == [50, 40, 36],
            "Historical checkpoint declarations differ",
        )
        for k, p in ck.items():
            expected = wm[k]["sha256"]
            observed = (
                {
                    str(f.relative_to(p)): sha(f)
                    for f in sorted(p.rglob("*"))
                    if f.is_file()
                }
                if p.is_dir()
                else sha(p)
            )
            require(expected == observed, "Historical checkpoint hash mismatch")
        factories.update(
            rtdetr=lambda fp: b.RTDetrAdapter(runtime, fp, ck["rtdetr"], 0.001),
            faster_rcnn=lambda fp: b.FasterRCNNAdapter(
                runtime, fp, ck["faster_rcnn"], 0.001
            ),
            yolo11s=lambda fp: b.Yolo11sAdapter(
                runtime, fp, ck["yolo11s"], 0.001, 0.7, 100, False
            ),
        )
        modes = [(m, v) for v in (False, True) for m in factories]
    else:
        wm = None
    b.DISPLAY["yolo26x"] = "YOLO26x"
    acc = {}
    snap = []
    for repeat in range(3):
        for k, fp in modes[repeat % len(modes) :] + modes[: repeat % len(modes)]:
            runtime.release()
            runtime.reset_peak()
            ad = factories[k](fp)
            rec = acc.setdefault(
                (k, fp),
                dict(
                    e2e=[],
                    pre=[],
                    fwd=[],
                    post=[],
                    repeat_e2e_medians=[],
                    params=ad.params,
                    weights_bytes=ad.weights_bytes,
                    fused_parameters=getattr(ad, "fused_params", None),
                    gflops=ad.gflops() if not repeat else None,
                    peak_mem_mb=0,
                    forward_includes_postprocess=ad.forward_includes_postprocess,
                ),
            )
            before = b.gpu_snapshot(runtime.device_index())
            with runtime.inference_context():
                data = b.run_timed_loop(ad, images, 50, 300, runtime.sync)
            snap.append(
                dict(
                    model=k,
                    fp16_autocast=fp,
                    repeat=repeat + 1,
                    before=before,
                    after=b.gpu_snapshot(runtime.device_index()),
                )
            )
            for key, values in data.items():
                rec[key].extend(values)
            rec["repeat_e2e_medians"].append(b.percentile(data["e2e"], 50))
            rec["peak_mem_mb"] = max(rec["peak_mem_mb"], runtime.peak_mem_mb())
            del ad
    write(
        run / "benchmark.json",
        dict(
            protocol=PROTOCOL,
            checkpoint_sha256=sha(cp),
            checkpoint_bytes=cp.stat().st_size,
            dataset_fingerprint=d["fingerprint"],
            environment=b.collect_environment(runtime),
            images=ids,
            warmup=50,
            iterations=300,
            repeats=3,
            matched_historical_checkpoints=wm,
            rows=[
                b.build_row(k, "fp16_autocast" if v else "fp32", acc[(k, v)])
                for k, v in modes
            ],
            gpu_snapshots=snap,
            raw_timings=[
                dict(model=k, fp16_autocast=v, **acc[(k, v)]) for k, v in modes
            ],
            fps_definition="Reciprocal median decoded-image latency in single-frame loop",
        ),
    )
