"""Instrument the pinned detection trainer without changing its optimized loss."""

from copy import copy as shallow_copy
import time
import os
from collections import Counter
import numpy as np
import torch
import torch.distributed as dist
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator
from ultralytics.utils import RANK, DEFAULT_CFG_DICT
from ultralytics.utils.loss import E2ELoss
from ultralytics.utils.torch_utils import unwrap_model
from core import *
from checkpoint import capture
from inference import postprocess, head_state


def parameters(device="0,1", batch=4, amp=True):
    return dict(
        epochs=50,
        imgsz=640,
        batch=batch,
        nbs=8,
        device=device,
        amp=amp,
        seed=42,
        deterministic=True,
        workers=0,
        optimizer="AdamW",
        lr0=0.000179,
        lrf=0.01,
        momentum=0.937,
        weight_decay=0.0005,
        warmup_epochs=3.0,
        warmup_bias_lr=0.1,
        warmup_momentum=0.8,
        cos_lr=False,
        box=7.5,
        cls=0.5,
        dfl=1.5,
        patience=0,
        mosaic=0.0,
        mixup=0.0,
        cutmix=0.0,
        copy_paste=0.0,
        close_mosaic=0,
        degrees=0.0,
        translate=0.0,
        scale=0.0,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.0,
        bgr=0.0,
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,
        multi_scale=0.0,
        augmentations=[],
        rect=False,
        cache=False,
        val=True,
        save=True,
        save_period=-1,
        plots=False,
        conf=0.001,
        iou=0.7,
        max_det=100,
        nms=True,
        agnostic_nms=False,
        compile=False,
        fraction=1.0,
    )


class WeightedDiagnostics(E2ELoss):
    def __call__(self, preds, batch):
        preds = self.one2many.parse_output(preds)
        left, li = self.one2many.loss(preds["one2many"], batch)
        right, ri = self.one2one.loss(preds["one2one"], batch)
        require(li.keys() == ri.keys(), "YOLO26 head loss terms differ")
        weighted = {k: self.o2m * li[k] + self.o2o * ri[k] for k in li}
        return left * self.o2m + right * self.o2o, weighted


def instrument(model, updates):
    criterion = WeightedDiagnostics(model)
    if updates:
        criterion.updates = updates - 1
        criterion.update()
    model.criterion = criterion
    return criterion


class ResearchValidator(DetectionValidator):
    def postprocess(self, preds):
        require(not self.end2end, "Native validation branch differs")
        out = postprocess(preds, "one_to_many")
        return [
            dict(bboxes=x[:, :4], conf=x[:, 4], cls=x[:, 5], extra=x[:, 6:])
            for x in out
        ]

    def get_model(self, model, trainer=None, **kwargs):
        net = super().get_model(model, trainer, **kwargs)
        if trainer is not None:
            instrument(net, trainer.epoch + 1)
        return net


class ResearchTrainer(DetectionTrainer):
    def __init__(self, run, spec, overrides, stop_epoch):
        self.research_run = run
        self.spec = spec
        self.stop_epoch = stop_epoch
        cfg = {**DEFAULT_CFG_DICT, "save_dir": ""}
        super().__init__(cfg=cfg, overrides=overrides)
        self.add_callback("on_pretrain_routine_end", self.audit_setup)
        self.add_callback("on_train_epoch_start", self.start_epoch_audit)
        self.add_callback("on_model_save", self.archive_epoch)

    def build_dataset(self, img_path, mode="train", batch=None):
        from ultralytics.data import build_yolo_dataset

        stride = max(int(unwrap_model(self.model).stride.max()), 32)
        return build_yolo_dataset(
            self.args, img_path, batch, self.data, mode=mode, rect=False, stride=stride
        )

    def final_eval(self):
        # Native validation already ran at every epoch; keep the unfused checkpoint and optimizer.
        # The framework default strips last.pt and runs an extra independent validation pass.
        return None

    def get_validator(self):
        return ResearchValidator(
            self.test_loader,
            save_dir=self.save_dir,
            args=shallow_copy(self.args),
            _callbacks=self.callbacks,
        )

    def audit_setup(self, _):
        net = unwrap_model(self.model)
        h = head_state(net, 52)
        require(h.one2one_cv2 is not None, "Expected dual-head training")
        require(
            self.batch_size == self.spec["training"]["batch"] and self.epochs == 50,
            "Trainer changed research budget",
        )
        sampler = self.train_loader.sampler
        if self.device.type == "cuda":
            require(bool(self.amp), "AMP unexpectedly disabled")
        tr = self.train_loader.dataset
        # Inspect the real dataset sample for a no-augmentation geometry and pixel round-trip.
        from PIL import Image

        for ds in (tr, self.test_loader.dataset):
            for i in (0, min(1, len(ds) - 1)):
                with Image.open(ds.im_files[i]) as image:
                    ref = np.asarray(image.convert("RGB"))
                for _ in range(3):
                    obs = ds[i]
                    require(
                        np.array_equal(obs["img"].permute(1, 2, 0).numpy(), ref),
                        "Actual loader transforms modified pixels",
                    )
                    labels = np.loadtxt(Path(ds.label_files[i]), ndmin=2)
                    require(
                        len(labels) == len(obs["cls"])
                        and np.allclose(
                            obs["bboxes"].numpy(), labels[:, 1:], atol=2e-6
                        ),
                        "Actual loader transforms modified boxes",
                    )
        instrument(net, self.start_epoch)
        groups = [
            dict(label=g.get("param_group"), weight_decay=g["weight_decay"], lr=g["lr"])
            for g in self.optimizer.param_groups
        ]
        record = dict(
            rank=RANK,
            resume_first_human_epoch=self.start_epoch + 1,
            train_count=len(tr),
            validation_count=len(self.test_loader.dataset),
            per_device_batch=self.train_loader.batch_size,
            rank_samples=len(sampler),
            loader_batches=len(self.train_loader),
            drop_last=self.train_loader.drop_last,
            global_sampler_padding=(len(sampler) * self.world_size - len(tr))
            if self.world_size > 1
            else 0,
            warmup_batches=self._get_warmup_iterations(len(self.train_loader)),
            initial_accumulation=self.accumulate,
            optimizer_groups=groups,
            amp=bool(self.amp),
            trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
            criterion=type(net.criterion).__name__,
            loss_gains={k: getattr(self.args, k) for k in ("box", "cls", "dfl")},
            samples_pixel_and_label_verified=4,
        )
        if RANK == -1:
            write(self.research_run / "rank--1-setup.json", record)
        else:
            records = [None] * self.world_size
            dist.all_gather_object(records, record)
            if RANK == 0:
                for r in records:
                    write(self.research_run / f"rank-{r['rank']}-setup.json", r)

    def start_epoch_audit(self, _):
        self.started = time.monotonic()
        self.optim_count = 0
        self.amp_skips = 0
        self.acc_hist = Counter()
        self.batch_hist = Counter()
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

    def preprocess_batch(self, batch):
        batch = super().preprocess_batch(batch)
        if hasattr(self, "batch_hist"):
            self.batch_hist[len(batch["img"])] += 1
            self.acc_hist[self.accumulate] += 1
        return batch

    def optimizer_step(self):
        before = self.scaler.get_scale()
        super().optimizer_step()
        self.optim_count += 1
        self.amp_skips += int(self.scaler.get_scale() < before)

    def validate(self):
        start = time.monotonic()
        self.train_seconds = start - self.started
        ans = super().validate()
        self.validation_seconds = time.monotonic() - start
        return ans

    def archive_epoch(self, _):
        require(RANK in (-1, 0), "Non-primary write")
        ep = self.epoch + 1
        raw = epoch_rows(self.csv)
        require(
            len(raw) == ep and self.batch_size == self.spec["training"]["batch"],
            "Bad CSV or automatic batch change",
        )
        data = (
            load(self.research_run / "epochs.json")
            if (self.research_run / "epochs.json").exists()
            else []
        )
        require(len(data) == ep - 1, "History lineage")
        terms = {
            p: {
                k.split("/", 1)[1].replace("l1_loss", "ltrb_l1_loss"): v
                for k, v in raw[-1].items()
                if k.startswith(p + "/") and k.endswith("_loss")
            }
            for p in ("train", "val")
        }
        require(all(v for v in terms.values()), "Native train/val loss missing")
        sums = {
            k: sum(v.values()) if None not in v.values() else None
            for k, v in terms.items()
        }
        net = unwrap_model(self.model)
        data.append(
            dict(
                epoch=ep,
                loss_components=terms,
                loss_total=sums,
                loss_reduction="train rank-0 iteration mean, validation rank-reduced batch mean, batch-size-normalization as stock",
                native_metrics=raw[-1],
                wall_seconds=time.monotonic() - self.started,
                train_seconds=self.train_seconds,
                validation_seconds=self.validation_seconds,
                cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(self.device)
                if self.device.type == "cuda"
                else None,
                rank0_batch_size_histogram=dict(self.batch_hist),
                rank0_accumulation_histogram=dict(self.acc_hist),
                optimizer_attempts=self.optim_count,
                amp_skipped=self.amp_skips,
                optimizer_updates=self.optim_count - self.amp_skips,
                next_o2m=net.criterion.o2m,
                next_o2o=net.criterion.o2o,
            )
        )
        write(self.research_run / "epochs.json", data)
        capture(self, self.research_run, ep, self.spec)
        if self.stop_epoch == ep:
            self.stop = True


def worker(run, data, weights, resume, stop_epoch):
    spec = load(run / "spec.json")
    args = spec["training"].copy()
    args.update(
        model=str(weights),
        data=str(data),
        project=str(run),
        name="training",
        exist_ok=True,
        save_dir=str(run / "training"),
        task="detect",
    )
    if resume:
        args["resume"] = str(weights)
    trainer = ResearchTrainer(run, spec, args, stop_epoch)
    trainer.train()
