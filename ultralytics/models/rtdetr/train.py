# Ultralytics 🚀 AGPL-3.0 License - https://ultralytics.com/license

from __future__ import annotations

from copy import copy

from ultralytics.models.yolo.detect import DetectionTrainer
from ultralytics.nn.tasks import RTDETRDetectionModel
from ultralytics.utils import RANK, colorstr

from .val import RTDETRDataset, RTDETROBBValidator, RTDETRValidator


class RTDETRTrainer(DetectionTrainer):
    """Trainer shared by RT-DETR HBB and FMC-Wave RT-DETR-OBB."""

    def get_model(self, cfg: dict | None = None, weights: str | None = None, verbose: bool = True):
        model = RTDETRDetectionModel(cfg, nc=self.data["nc"], ch=self.data["channels"], verbose=verbose and RANK == -1)
        if weights:
            model.load(weights)
        return model

    def build_dataset(self, img_path: str, mode: str = "val", batch: int | None = None):
        return RTDETRDataset(
            img_path=img_path,
            imgsz=self.args.imgsz,
            batch_size=batch,
            augment=mode == "train",
            hyp=self.args,
            rect=False,
            cache=self.args.cache or None,
            single_cls=self.args.single_cls or False,
            prefix=colorstr(f"{mode}: "),
            classes=self.args.classes,
            data=self.data,
            fraction=self.args.fraction if mode == "train" else 1.0,
            task=self.args.task,
        )

    def preprocess_batch(self, batch):
        """Preprocess a batch and attach deterministic OBB curriculum progress on every DDP rank."""
        batch = super().preprocess_batch(batch)
        if self.args.task == "obb":
            batch["_obb_loss_epoch"] = int(self.epoch)
            batch["_obb_loss_total_epochs"] = int(self.epochs)
        return batch

    def _terminal_loss_names(self) -> tuple[str, ...]:
        """Show only six optimized OBB losses while retaining all CSV diagnostics."""
        names = tuple(self.loss_names)
        return names[:6] if self.args.task == "obb" else names

    def get_validator(self):
        if self.args.task == "obb":
            self.loss_names = (
                "gwd_loss", "cls_loss", "l1_loss", "angle_loss", "riou_loss", "corner_loss",
                "gwd_raw", "riou_raw", "corner_raw", "angle_raw", "angle_weight",
                "hqps_progress", "hqps_schedule", "hqps_quality_mix",
                "hqps_gwd_weight", "hqps_riou_weight", "hqps_corner_weight", "hqps_probiou_fallbacks",
            )
            return RTDETROBBValidator(self.test_loader, save_dir=self.save_dir, args=copy(self.args))
        self.loss_names = "giou_loss", "cls_loss", "l1_loss"
        return RTDETRValidator(self.test_loader, save_dir=self.save_dir, args=copy(self.args))
