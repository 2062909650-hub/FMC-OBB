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

LAST = (
    "/workspace/FMC-OBB/ultralytics-main/Ours/result/SODA-A-Official_FMC-L_800-new/weights/last.pt"
)

# 不再加载 YAML，直接加载 last.pt
model = RTDETR(LAST)

model.train(
    resume=True,

    # 为避免再次 OOM，可以覆盖这些参数
    batch=40,
    device="0,1,2,3",
    workers=16,
    amp=True,
)