import os
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(
    "/workspace/FMC-OBB/ultralytics-main"
).resolve()

sys.path.insert(0, str(PROJECT_ROOT))

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

# 当前服务器删除后 DDP 会卡住，暂时保留
os.environ["NCCL_P2P_DISABLE"] = "1"

# 单机训练不强制禁用 IB
os.environ.pop("NCCL_IB_DISABLE", None)

os.environ["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "1"

torch.backends.cudnn.benchmark = True
torch.backends.cudnn.deterministic = False
torch.use_deterministic_algorithms(False)

from ultralytics import RTDETR


MODEL = (
    PROJECT_ROOT
    / "Ours/model/FMC-new-3-l-obb-hqps.yaml"
)

DATA = (
    PROJECT_ROOT
    / "Ours/datasets/SODA-A-OBB-OFF/data.yaml"
)

model = RTDETR(str(MODEL))

model.train(
    task="obb",
    data=str(DATA),

    epochs=200,
    imgsz=800,

    # 先尝试40，稳定后再试48
    batch=40,

    device="0,1,2,3",

    # 注意：DDP中可能是每个进程各自创建workers
    workers=16,

    optimizer="AdamW",
    lr0=5e-5,
    lrf=0.01,
    weight_decay=1e-4,
    cos_lr=True,

    warmup_epochs=5.0,
    warmup_momentum=0.8,
    warmup_bias_lr=0.01,

    # 自定义loss完成dtype修复后开启
    amp=True,

    deterministic=False,
    seed=42,

    mosaic=0.0,
    mixup=0.0,
    copy_paste=0.0,

    degrees=0.0,
    perspective=0.0,
    shear=0.0,

    translate=0.1,
    scale=0.5,
    fliplr=0.5,
    flipud=0.5,

    max_det=1000,

    patience=30,
    val=True,

    save=True,
    save_period=10,
    plots=True,

    project=str(PROJECT_ROOT / "Ours/result"),
    name="SODA-A-Official_FMC-L_800-new-HQPS",
)