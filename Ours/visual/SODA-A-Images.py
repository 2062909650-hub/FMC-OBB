#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
SODA-A 单张图像 OBB 推理与可视化。

模式：
- original：输入原始高清大图，按官方参数切成 800×800 patch，推理后映射回原图并做跨 patch Polygon NMS。
- patch：输入已经切好的 800×800 patch，直接推理并绘制。
- auto：800×800 自动按 patch，其余按 original。

所有路径直接在 Config 中修改，不使用命令行参数。
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


SODA_A_NAMES = [
    "airplane",
    "helicopter",
    "small-vehicle",
    "large-vehicle",
    "ship",
    "container",
    "storage-tank",
    "swimming-pool",
    "windmill",
]

# SODA-A 官方切片配置。
PATCH_SIZE = 800
OVERLAP = 150
STEP = PATCH_SIZE - OVERLAP  # 650
IMAGE_RATE_THRESHOLD = 0.6
PADDING_BGR = (104, 116, 124)


@dataclass(frozen=True)
class Config:
    # 工程路径：确保优先导入你修改后的 Ultralytics。
    project_root: str = "/workspace/FMC-OBB/ultralytics-main"

    # 预训练权重。
    weights: str = (
        "/workspace/FMC-OBB/ultralytics-main/Ours/result/SODA-A-Official_FMC-L_800/weights/best.pt"
    )

    # 输入图片：可以是原始高清大图，也可以是 800×800 test patch。
    input_image: str = (
        "/workspace/FMC-OBB/ultralytics-main/Ours/datasets/SODA-A/Images/00006.jpg"
    )

    # 最终可视化图片的完整保存路径。
    output_image: str = (
        "/workspace/FMC-OBB/ultralytics-main/Ours/visual/Images/00006/predict1.jpg"
    )

    # original / patch / auto
    mode: str = "original"

    # 推理参数。
    device: str = "0"
    imgsz: int = 800
    confidence_threshold: float = 0.25
    patch_nms_iou: float = 0.70
    merge_nms_iou: float = 0.50
    inference_batch_size: int = 8
    max_det_per_patch: int = 1000
    max_det_whole_image: int = 20000
    pre_nms_topk_per_class: int = 5000
    half: bool = True

    # 可视化。
    draw_labels: bool = False
    draw_confidence: bool = False
    fill_boxes: bool = False
    fill_alpha: float = 0.10
    line_thickness: int = 0  # 0 表示自动
    font_scale: float = 0.0  # 0 表示自动
    jpeg_quality: int = 95

    # 同名保存预测坐标。
    save_prediction_json: bool = False
    save_prediction_txt: bool = False
    verbose: bool = True


CONFIG = Config()


@dataclass
class Detection:
    class_id: int
    score: float
    quad: np.ndarray
    patch_index: int = -1
    patch_x: int = 0
    patch_y: int = 0


def validate_config(cfg: Config) -> tuple[Path, Path, Path, Path]:
    project_root = Path(cfg.project_root).expanduser().resolve()
    weights = Path(cfg.weights).expanduser().resolve()
    input_image = Path(cfg.input_image).expanduser().resolve()
    output_image = Path(cfg.output_image).expanduser().resolve()

    if not project_root.is_dir():
        raise FileNotFoundError(f"工程目录不存在：{project_root}")
    if not weights.is_file():
        raise FileNotFoundError(f"权重不存在：{weights}")
    if not input_image.is_file():
        raise FileNotFoundError(f"输入图片不存在：{input_image}")
    if cfg.mode not in {"original", "patch", "auto"}:
        raise ValueError("mode 必须为 original、patch 或 auto")
    if cfg.inference_batch_size < 1:
        raise ValueError("inference_batch_size 必须大于等于 1")
    if not 0.0 <= cfg.confidence_threshold <= 1.0:
        raise ValueError("confidence_threshold 必须在 [0,1]")
    if not 0.0 <= cfg.merge_nms_iou <= 1.0:
        raise ValueError("merge_nms_iou 必须在 [0,1]")

    output_image.parent.mkdir(parents=True, exist_ok=True)
    return project_root, weights, input_image, output_image


def setup_framework(project_root: Path):
    sys.path.insert(0, str(project_root))
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    import torch
    import ultralytics
    from ultralytics import RTDETR

    expected = project_root / "ultralytics"
    actual = Path(ultralytics.__file__).resolve()
    if expected not in actual.parents:
        raise RuntimeError(
            "导入了错误的 Ultralytics。\n"
            f"期望：{expected}\n实际：{actual}"
        )

    torch.backends.cudnn.benchmark = True
    return torch, ultralytics, RTDETR


def axis_starts(length: int) -> list[int]:
    if length <= PATCH_SIZE:
        return [0]
    count = math.ceil((length - PATCH_SIZE) / STEP + 1)
    starts = [STEP * i for i in range(count)]
    if len(starts) > 1 and starts[-1] + PATCH_SIZE > length:
        starts[-1] = length - PATCH_SIZE
    return list(dict.fromkeys(starts))


def generate_windows(width: int, height: int) -> list[tuple[int, int, int, int]]:
    candidates = []
    for x in axis_starts(width):
        for y in axis_starts(height):
            x2, y2 = x + PATCH_SIZE, y + PATCH_SIZE
            visible_w = max(0, min(width, x2) - max(0, x))
            visible_h = max(0, min(height, y2) - max(0, y))
            rate = visible_w * visible_h / float(PATCH_SIZE * PATCH_SIZE)
            candidates.append((x, y, x2, y2, rate))

    valid = [w for w in candidates if w[4] > IMAGE_RATE_THRESHOLD]
    if valid:
        return [w[:4] for w in valid]

    max_rate = max(w[4] for w in candidates)
    return [w[:4] for w in candidates if abs(w[4] - max_rate) < 0.01]


def crop_and_pad(image: np.ndarray, window: tuple[int, int, int, int]) -> np.ndarray:
    x1, y1, x2, y2 = window
    h, w = image.shape[:2]
    crop = image[max(0, y1):min(h, y2), max(0, x1):min(w, x2)]
    if crop.size == 0:
        raise RuntimeError(f"空切片：{window}")
    if crop.shape[:2] == (PATCH_SIZE, PATCH_SIZE):
        return crop.copy()

    pad = np.empty((PATCH_SIZE, PATCH_SIZE, 3), dtype=np.uint8)
    pad[...] = PADDING_BGR
    pad[:crop.shape[0], :crop.shape[1]] = crop
    return pad


def names_to_dict(names: Any) -> dict[int, str]:
    if isinstance(names, dict):
        return {int(k): str(v) for k, v in names.items()}
    if isinstance(names, (list, tuple)):
        return {i: str(v) for i, v in enumerate(names)}
    return {i: name for i, name in enumerate(SODA_A_NAMES)}


def extract_detections(
    result: Any,
    x_offset: int = 0,
    y_offset: int = 0,
    patch_index: int = -1,
    image_width: int | None = None,
    image_height: int | None = None,
) -> list[Detection]:
    if result.obb is None:
        raise RuntimeError(
            "result.obb=None。请确认加载的是 OBB 权重，且自定义 RTDETR 推理输出为 OBB Results。"
        )
    if len(result.obb) == 0:
        return []

    quads = result.obb.xyxyxyxy.detach().cpu().numpy().astype(np.float32)
    scores = result.obb.conf.detach().cpu().numpy().astype(np.float32)
    classes = result.obb.cls.detach().cpu().numpy().astype(np.int64)

    output = []
    for quad, score, class_id in zip(quads, scores, classes):
        q = np.asarray(quad, np.float32).reshape(4, 2)
        q[:, 0] += x_offset
        q[:, 1] += y_offset

        if image_width is not None:
            q[:, 0] = np.clip(q[:, 0], 0, max(0, image_width - 1))
        if image_height is not None:
            q[:, 1] = np.clip(q[:, 1], 0, max(0, image_height - 1))

        if abs(float(cv2.contourArea(q))) <= 1e-6:
            continue

        output.append(
            Detection(
                class_id=int(class_id),
                score=float(score),
                quad=q,
                patch_index=patch_index,
                patch_x=x_offset,
                patch_y=y_offset,
            )
        )
    return output


def quad_aabb(quad: np.ndarray) -> tuple[float, float, float, float]:
    q = np.asarray(quad, np.float32).reshape(4, 2)
    return float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max())


def aabb_overlap(a, b) -> bool:
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def polygon_iou(q1: np.ndarray, q2: np.ndarray, a1: float, a2: float) -> float:
    p1 = cv2.convexHull(np.asarray(q1, np.float32)).reshape(-1, 2)
    p2 = cv2.convexHull(np.asarray(q2, np.float32)).reshape(-1, 2)
    try:
        inter, _ = cv2.intersectConvexConvex(p1, p2)
    except cv2.error:
        return 0.0
    inter = max(0.0, float(inter))
    union = a1 + a2 - inter
    return 0.0 if union <= 1e-8 else inter / union


def polygon_nms_one_class(
    detections: list[Detection],
    iou_threshold: float,
    topk: int,
) -> list[Detection]:
    detections = sorted(detections, key=lambda d: d.score, reverse=True)[:topk]
    n = len(detections)
    if n == 0:
        return []

    aabbs = [quad_aabb(d.quad) for d in detections]
    areas = [abs(float(cv2.contourArea(d.quad.astype(np.float32)))) for d in detections]
    suppressed = np.zeros(n, dtype=bool)
    keep = []

    for i in range(n):
        if suppressed[i]:
            continue
        keep.append(detections[i])
        for j in range(i + 1, n):
            if suppressed[j] or not aabb_overlap(aabbs[i], aabbs[j]):
                continue
            if polygon_iou(detections[i].quad, detections[j].quad, areas[i], areas[j]) > iou_threshold:
                suppressed[j] = True
    return keep


def classwise_polygon_nms(
    detections: list[Detection],
    iou_threshold: float,
    topk_per_class: int,
    max_det: int,
    verbose: bool,
) -> list[Detection]:
    grouped = defaultdict(list)
    for d in detections:
        grouped[d.class_id].append(d)

    merged = []
    for class_id in sorted(grouped):
        before = len(grouped[class_id])
        kept = polygon_nms_one_class(grouped[class_id], iou_threshold, topk_per_class)
        merged.extend(kept)
        if verbose:
            print(f"  class={class_id}: merge前={before}, merge后={len(kept)}")

    merged.sort(key=lambda d: d.score, reverse=True)
    return merged[:max_det]


def predict_batch(model: Any, images: list[np.ndarray], cfg: Config, use_half: bool):
    return model.predict(
        source=images,
        imgsz=cfg.imgsz,
        conf=cfg.confidence_threshold,
        iou=cfg.patch_nms_iou,
        device=cfg.device,
        half=use_half,
        max_det=cfg.max_det_per_patch,
        verbose=False,
    )


def infer_patch(model, image, cfg, use_half):
    start = time.perf_counter()
    result = predict_batch(model, [image], cfg, use_half)[0]
    detections = extract_detections(
        result,
        image_width=image.shape[1],
        image_height=image.shape[0],
    )
    return detections, names_to_dict(result.names), {
        "mode": "patch",
        "patch_count": 1,
        "raw_detections": len(detections),
        "merged_detections": len(detections),
        "elapsed_seconds": time.perf_counter() - start,
    }


def infer_original(model, image, cfg, use_half):
    h, w = image.shape[:2]
    windows = generate_windows(w, h)
    if cfg.verbose:
        print(f"原图尺寸：{w}×{h}")
        print(f"切片数量：{len(windows)}，patch=800，overlap=150，step=650")

    all_detections = []
    names = {i: n for i, n in enumerate(SODA_A_NAMES)}
    start = time.perf_counter()

    for batch_start in range(0, len(windows), cfg.inference_batch_size):
        batch_windows = windows[batch_start:batch_start + cfg.inference_batch_size]
        batch_images = [crop_and_pad(image, win) for win in batch_windows]
        results = predict_batch(model, batch_images, cfg, use_half)

        for local_index, (result, win) in enumerate(zip(results, batch_windows)):
            patch_index = batch_start + local_index
            x1, y1, _, _ = win
            names = names_to_dict(result.names)
            all_detections.extend(
                extract_detections(
                    result,
                    x_offset=x1,
                    y_offset=y1,
                    patch_index=patch_index,
                    image_width=w,
                    image_height=h,
                )
            )

        if cfg.verbose:
            done = min(batch_start + cfg.inference_batch_size, len(windows))
            print(f"  patch {done}/{len(windows)}，累计候选={len(all_detections)}")

    inference_seconds = time.perf_counter() - start
    merge_start = time.perf_counter()
    merged = classwise_polygon_nms(
        all_detections,
        cfg.merge_nms_iou,
        cfg.pre_nms_topk_per_class,
        cfg.max_det_whole_image,
        cfg.verbose,
    )
    merge_seconds = time.perf_counter() - merge_start

    return merged, names, {
        "mode": "original",
        "original_width": w,
        "original_height": h,
        "patch_size": PATCH_SIZE,
        "overlap": OVERLAP,
        "step": STEP,
        "patch_count": len(windows),
        "raw_detections": len(all_detections),
        "merged_detections": len(merged),
        "inference_seconds": inference_seconds,
        "merge_seconds": merge_seconds,
        "elapsed_seconds": inference_seconds + merge_seconds,
    }


def class_color(class_id: int) -> tuple[int, int, int]:
    palette = [
        (255, 110, 80), (80, 180, 255), (90, 220, 120),
        (220, 130, 255), (60, 220, 220), (255, 190, 70),
        (180, 120, 70), (120, 150, 255), (180, 220, 80),
    ]
    return palette[class_id % len(palette)]


def drawing_sizes(image: np.ndarray, cfg: Config) -> tuple[int, float]:
    ref = max(image.shape[:2])
    thickness = cfg.line_thickness if cfg.line_thickness > 0 else max(2, round(ref / 1600))
    font_scale = cfg.font_scale if cfg.font_scale > 0 else max(0.45, ref / 2800)
    return int(thickness), float(font_scale)


def draw_label(image, text, anchor, color, font_scale, thickness):
    font = cv2.FONT_HERSHEY_SIMPLEX
    text_thickness = max(1, thickness - 1)
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, text_thickness)
    x = int(np.clip(anchor[0], 0, image.shape[1] - 1))
    y = int(np.clip(anchor[1], th + baseline + 5, image.shape[0] - 1))
    cv2.rectangle(image, (x, y - th - baseline - 5), (min(image.shape[1] - 1, x + tw + 6), y + 2), color, -1)
    brightness = 0.114 * color[0] + 0.587 * color[1] + 0.299 * color[2]
    text_color = (0, 0, 0) if brightness > 150 else (255, 255, 255)
    cv2.putText(image, text, (x + 3, y - baseline - 1), font, font_scale, text_color, text_thickness, cv2.LINE_AA)


def draw_predictions(image, detections, names, cfg):
    canvas = image.copy()
    thickness, font_scale = drawing_sizes(canvas, cfg)

    if cfg.fill_boxes and detections:
        overlay = canvas.copy()
        for d in detections:
            cv2.fillPoly(overlay, [np.rint(d.quad).astype(np.int32)], class_color(d.class_id))
        cv2.addWeighted(overlay, cfg.fill_alpha, canvas, 1.0 - cfg.fill_alpha, 0, canvas)

    for d in detections:
        points = np.rint(d.quad).astype(np.int32)
        color = class_color(d.class_id)
        cv2.polylines(canvas, [points], True, color, thickness, cv2.LINE_AA)
        if cfg.draw_labels:
            name = names.get(d.class_id, str(d.class_id))
            text = f"{name} {d.score:.2f}" if cfg.draw_confidence else name
            anchor = points[int(np.argmin(d.quad[:, 0] + d.quad[:, 1]))]
            draw_label(canvas, text, anchor, color, font_scale, thickness)
    return canvas


def save_image(path: Path, image: np.ndarray, quality: int):
    params = []
    if path.suffix.lower() in {".jpg", ".jpeg"}:
        params = [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)]
    if not cv2.imwrite(str(path), image, params):
        raise RuntimeError(f"无法保存预测图：{path}")


def save_prediction_files(output_image, detections, names, summary, cfg):
    if cfg.save_prediction_json:
        payload = {
            "summary": summary,
            "detections": [
                {
                    "class_id": d.class_id,
                    "class_name": names.get(d.class_id, str(d.class_id)),
                    "confidence": d.score,
                    "quad_xy": d.quad.astype(float).tolist(),
                    "patch_index": d.patch_index,
                    "patch_x": d.patch_x,
                    "patch_y": d.patch_y,
                }
                for d in detections
            ],
        }
        output_image.with_suffix(".json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    if cfg.save_prediction_txt:
        lines = []
        for d in detections:
            coords = " ".join(f"{v:.3f}" for v in d.quad.reshape(-1))
            lines.append(f"{d.class_id} {d.score:.8f} {coords}")
        output_image.with_suffix(".txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8"
        )


def main():
    cfg = CONFIG
    project_root, weights, input_path, output_path = validate_config(cfg)
    torch, ultralytics, RTDETR = setup_framework(project_root)

    image = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"无法读取图片：{input_path}")

    h, w = image.shape[:2]
    mode = cfg.mode
    if mode == "auto":
        mode = "patch" if (h, w) == (PATCH_SIZE, PATCH_SIZE) else "original"

    use_half = bool(
        cfg.half
        and str(cfg.device).lower() != "cpu"
        and torch.cuda.is_available()
    )

    print("=" * 90)
    print("Ultralytics :", ultralytics.__file__)
    print("Weights     :", weights)
    print("Input       :", input_path)
    print("Output      :", output_path)
    print("Image size  :", f"{w}×{h}")
    print("Mode        :", mode)
    print("Half        :", use_half)
    print("=" * 90)

    model = RTDETR(str(weights))

    if mode == "patch":
        detections, names, summary = infer_patch(model, image, cfg, use_half)
    else:
        detections, names, summary = infer_original(model, image, cfg, use_half)

    prediction_image = draw_predictions(image, detections, names, cfg)
    save_image(output_path, prediction_image, cfg.jpeg_quality)

    class_counts = Counter(d.class_id for d in detections)
    summary["input_image"] = str(input_path)
    summary["output_image"] = str(output_path)
    summary["class_counts"] = {
        names.get(class_id, str(class_id)): count
        for class_id, count in sorted(class_counts.items())
    }

    save_prediction_files(output_path, detections, names, summary, cfg)

    print("\n推理完成")
    print("最终框数：", len(detections))
    print("类别统计：", summary["class_counts"])
    print("总耗时：", f"{summary['elapsed_seconds']:.3f}s")
    print("预测图：", output_path)
    if cfg.save_prediction_json:
        print("JSON：", output_path.with_suffix(".json"))
    if cfg.save_prediction_txt:
        print("TXT：", output_path.with_suffix(".txt"))


if __name__ == "__main__":
    main()
