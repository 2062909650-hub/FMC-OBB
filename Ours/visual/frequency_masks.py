#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Export frequency masks (P2/P3/P4) from FMC-Wave-RT-DETR / FMC-OBB models.

Edit the Config section directly in this file.
No command-line arguments are required.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch


@dataclass(frozen=True)
class Config:
    project_root: str = "/workspace/FMC-OBB/ultralytics-main"
    weights: str = (
        "/workspace/FMC-OBB/ultralytics-main/Ours/result/SODA-A-Official_FMC-L_800-new/weights/best.pt"
    )
    input_path: str = (
        "/workspace/FMC-OBB/ultralytics-main/Ours/datasets/SODA-A-OBB-OFF/test/images/02273__800__2600___1300.jpg"
    )
    output_dir: str = (
        "/workspace/FMC-OBB/ultralytics-main/Ours/visual/model_new"
    )
    device: str = "cuda:4"
    imgsz: int = 800
    max_images: int = 50
    save_raw_gray: bool = True
    save_color_heatmap: bool = True
    save_overlay: bool = True
    save_binary: bool = False
    save_panel: bool = True
    overlay_alpha: float = 0.45
    colormap: int = cv2.COLORMAP_JET
    binary_threshold: float = 0.5
    half: bool = True
    verbose: bool = True


CFG = Config()
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def norm01(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32)
    xmin, xmax = float(x.min()), float(x.max())
    if xmax - xmin < 1e-12:
        return np.zeros_like(x, dtype=np.float32)
    return (x - xmin) / (xmax - xmin)


def tensor_to_hw(mask: torch.Tensor) -> np.ndarray:
    arr = mask.detach().float().cpu().numpy()
    if arr.ndim == 4:
        arr = arr[0]
        arr = arr[0] if arr.shape[0] == 1 else arr.mean(axis=0)
    elif arr.ndim == 3:
        if arr.shape[0] <= 4 and arr.shape[1] > 4 and arr.shape[2] > 4:
            arr = arr[0] if arr.shape[0] == 1 else arr.mean(axis=0)
        elif arr.shape[2] <= 4:
            arr = arr.mean(axis=2)
    elif arr.ndim != 2:
        raise ValueError(f"Unsupported mask ndim={arr.ndim}")
    return arr.astype(np.float32)


def resize_mask_to_image(mask_hw: np.ndarray, image_bgr: np.ndarray) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    return cv2.resize(mask_hw, (w, h), interpolation=cv2.INTER_LINEAR)


def heatmap_bgr(mask01: np.ndarray, colormap: int) -> np.ndarray:
    u8 = np.clip(mask01 * 255.0, 0, 255).astype(np.uint8)
    return cv2.applyColorMap(u8, colormap)


def overlay_heatmap(image_bgr: np.ndarray, heat_bgr: np.ndarray, alpha: float) -> np.ndarray:
    return cv2.addWeighted(heat_bgr, alpha, image_bgr, 1.0 - alpha, 0.0)


def make_panel(items):
    cell_h = max(img.shape[0] for _, img in items)
    cell_w = max(img.shape[1] for _, img in items)
    rendered = []
    for title, img in items:
        canvas = np.full((cell_h + 36, cell_w, 3), 255, dtype=np.uint8)
        ih, iw = img.shape[:2]
        scale = min(cell_w / iw, cell_h / ih)
        nw, nh = max(1, int(round(iw * scale))), max(1, int(round(ih * scale)))
        resized = cv2.resize(img, (nw, nh))
        x0 = (cell_w - nw) // 2
        y0 = 36 + (cell_h - nh) // 2
        canvas[y0:y0+nh, x0:x0+nw] = resized
        cv2.putText(canvas, title, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
        rendered.append(canvas)

    cols = 2 if len(rendered) <= 4 else 3
    rows = math.ceil(len(rendered) / cols)
    blank = np.full_like(rendered[0], 255)
    while len(rendered) < rows * cols:
        rendered.append(blank.copy())

    row_imgs = []
    for r in range(rows):
        row_imgs.append(cv2.hconcat(rendered[r*cols:(r+1)*cols]))
    return cv2.vconcat(row_imgs)


def load_bgr(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"Failed to read image: {path}")
    return image


def list_images(input_path: Path, max_images: int):
    if input_path.is_file():
        return [input_path]
    images = sorted(
        p for p in input_path.rglob("*")
        if p.is_file() and p.suffix.lower() in IMG_EXTS
    )
    return images[:max_images]


def setup_project(project_root: Path):
    sys.path = [p for p in sys.path if "YOLO26/ultralytics-main" not in str(p)]
    if str(project_root) in sys.path:
        sys.path.remove(str(project_root))
    sys.path.insert(0, str(project_root))
    import ultralytics
    from ultralytics import RTDETR
    actual = Path(ultralytics.__file__).resolve()
    expected = (project_root / "ultralytics").resolve()
    if expected not in actual.parents:
        raise RuntimeError(
            f"Imported wrong ultralytics package.\nExpected: {expected}\nActual: {actual}"
        )
    return ultralytics, RTDETR


class Collector:
    def __init__(self, verbose=True):
        self.verbose = verbose
        self.records = []
        self.handles = []

    def _extract(self, output: Any):
        cands = []
        if isinstance(output, torch.Tensor):
            cands.append(output)
        elif isinstance(output, (tuple, list)):
            for obj in output:
                if isinstance(obj, torch.Tensor):
                    cands.append(obj)
                elif isinstance(obj, dict):
                    for v in obj.values():
                        if isinstance(v, torch.Tensor):
                            cands.append(v)
        elif isinstance(output, dict):
            for v in output.values():
                if isinstance(v, torch.Tensor):
                    cands.append(v)
        for t in cands:
            if t.ndim in (3, 4):
                if t.ndim == 4 and t.shape[1] == 1:
                    return t
                if t.ndim == 3:
                    return t
        return None

    def _hook(self, name):
        def fn(module, inputs, output):
            mask = None
            for attr in ["last_freq_mask", "freq_mask", "last_mask", "mask"]:
                if hasattr(module, attr):
                    obj = getattr(module, attr)
                    if isinstance(obj, torch.Tensor):
                        mask = obj
                        break
            if mask is None:
                mask = self._extract(output)
            if mask is not None:
                self.records.append({
                    "module_name": name,
                    "module_type": module.__class__.__name__,
                    "mask": mask.detach().cpu(),
                })
                if self.verbose:
                    print(f"[HOOK] {name} {tuple(mask.shape)}")
        return fn

    def register(self, model):
        for name, module in model.named_modules():
            flag = False
            if hasattr(module, "produces_freq_mask") and bool(getattr(module, "produces_freq_mask")):
                flag = True
            if "HSG_WAVE" in module.__class__.__name__:
                flag = True
            if "freq" in name.lower() or "wave" in name.lower():
                flag = flag or hasattr(module, "forward")
            if flag:
                if self.verbose:
                    print(f"[REGISTER] {name} ({module.__class__.__name__})")
                self.handles.append(module.register_forward_hook(self._hook(name)))

    def clear(self):
        self.records = []

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []


def choose_level_names(n):
    if n == 1:
        return ["P?"]
    if n == 2:
        return ["P3", "P4"]
    if n == 3:
        return ["P2", "P3", "P4"]
    return [f"L{i+1}" for i in range(n)]


def save_mask_family(image_bgr, stem, level_tag, mask_tensor, out_root, cfg):
    level_dir = out_root / stem / level_tag
    ensure_dir(level_dir)
    mask_hw = tensor_to_hw(mask_tensor)
    mask01 = resize_mask_to_image(norm01(mask_hw), image_bgr)
    saved = {}

    if cfg.save_raw_gray:
        gray = (mask01 * 255.0).clip(0, 255).astype(np.uint8)
        cv2.imwrite(str(level_dir / f"{stem}_{level_tag}_gray.png"), gray)
        saved["gray"] = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    if cfg.save_color_heatmap:
        heat = heatmap_bgr(mask01, cfg.colormap)
        cv2.imwrite(str(level_dir / f"{stem}_{level_tag}_heat.png"), heat)
        saved["heat"] = heat

    if cfg.save_overlay:
        heat = saved["heat"] if "heat" in saved else heatmap_bgr(mask01, cfg.colormap)
        overlay = overlay_heatmap(image_bgr, heat, cfg.overlay_alpha)
        cv2.imwrite(str(level_dir / f"{stem}_{level_tag}_overlay.png"), overlay)
        saved["overlay"] = overlay

    if cfg.save_binary:
        binary = (mask01 >= cfg.binary_threshold).astype(np.uint8) * 255
        cv2.imwrite(str(level_dir / f"{stem}_{level_tag}_binary.png"), binary)
        saved["binary"] = cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)

    return saved


def main():
    cfg = CFG
    project_root = Path(cfg.project_root).resolve()
    weights = Path(cfg.weights).resolve()
    input_path = Path(cfg.input_path).resolve()
    out_root = Path(cfg.output_dir).resolve()
    ensure_dir(out_root)

    ultralytics, RTDETR = setup_project(project_root)
    print("Ultralytics:", ultralytics.__file__)
    print("Weights    :", weights)
    print("Input      :", input_path)
    print("Output     :", out_root)

    device = torch.device(cfg.device if (torch.cuda.is_available() and "cuda" in cfg.device) else "cpu")
    use_half = cfg.half and device.type == "cuda"

    model = RTDETR(str(weights))
    core = model.model
    core.eval().to(device)
    if use_half:
        core.half()

    collector = Collector(verbose=cfg.verbose)
    collector.register(core)

    image_paths = list_images(input_path, cfg.max_images)
    if not image_paths:
        raise RuntimeError("No images found.")

    summary = []
    for path in image_paths:
        collector.clear()
        image_bgr = load_bgr(path)
        print(f"[IMAGE] {path}")
        model.predict(
            source=[image_bgr],
            imgsz=cfg.imgsz,
            device=cfg.device,
            half=use_half,
            verbose=False,
            conf=0.25,
            iou=0.7,
            max_det=300,
        )

        if not collector.records:
            print("  WARNING: no masks captured.")
            summary.append(f"{path.name}\tNO_MASK_CAPTURED")
            continue

        level_names = choose_level_names(len(collector.records))
        panel_items = [("Image", image_bgr)]
        for rec, lvl in zip(collector.records, level_names):
            saved = save_mask_family(image_bgr, path.stem, lvl, rec["mask"], out_root, cfg)
            panel_img = saved.get("overlay", saved.get("heat", saved.get("gray")))
            if panel_img is not None:
                panel_items.append((f"{lvl}", panel_img))
            summary.append(f"{path.name}\t{lvl}\t{rec['module_name']}\t{tuple(rec['mask'].shape)}")

        if cfg.save_panel:
            panel = make_panel(panel_items)
            panel_dir = out_root / path.stem
            ensure_dir(panel_dir)
            cv2.imwrite(str(panel_dir / f"{path.stem}_panel.png"), panel)

    collector.remove()
    (out_root / "mask_capture_summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("Done.")


if __name__ == "__main__":
    main()
