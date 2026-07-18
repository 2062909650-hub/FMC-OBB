#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os

# 1. 缓解显存碎片化
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# 2. 🌟 修复物理卡映射：假设你就是想用服务器上的 6 号和 7 号卡
os.environ['CUDA_VISIBLE_DEVICES'] = '0,1,2,3'

# 3. 🌟 恢复多卡高速通信通道！(如果开启后训练卡死在 Epoch 0，再把它们加回来)
os.environ['NCCL_P2P_DISABLE'] = '1'  # 保持注释
os.environ['NCCL_IB_DISABLE'] = '1'   # 保持注释

"""Recommended first formal SODA-A OBB training configuration."""
from ultralytics import RTDETR

MODEL = "/workspace/FMC-OBB/ultralytics-main/Ours/model/FMC-new-3-s-obb.yaml"
DATA = "/workspace/FMC-OBB/ultralytics-main/Ours/datasets/SODA-A-OBB/data.yaml"
HBB_WEIGHTS = None  # set to your HBB best.pt to partially initialize shared weights

model = RTDETR(MODEL)
if HBB_WEIGHTS:
    model.load(HBB_WEIGHTS)

model.train(
    task="obb",
    data=DATA,
    pretrained=False,
    epochs=500,
    imgsz=1280,
    batch=24,
    device="0,1,2,3",
    workers=8,
    optimizer="AdamW",
    max_det=1000,
    lr0=8e-5,
    lrf=0.01,
    weight_decay=1e-4,
    warmup_epochs=5.0,
    warmup_momentum=0.8,
    warmup_bias_lr=0.01,
    cos_lr=True,
    amp=True,  # keep False for the first stable run; enable only after no NaN is confirmed
    deterministic=False,
    mosaic=0.0,  # first formal OBB run: isolate model correctness before enabling aggressive augmentation
    mixup=0.0,
    copy_paste=0.0,
    degrees=0.0,
    shear=0.0,
    perspective=0.0,
    close_mosaic=30,
    val=True,
    plots=False,
    save=True,
    save_period=10,
    patience=80,
    seed=42,
    project="/workspace/FMC-OBB/ultralytics-main/Ours/result",
    name="SODA-A-OBB_FMC-S_1280",
)
