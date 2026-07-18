from __future__ import annotations

import math
import random
from typing import Iterator

import torch
import torch.distributed as dist
from torch.utils.data import Sampler


class PositivePreservedNegativeBatchSampler(Sampler[list[int]]):
    """
    SODA-A 正图全保留、空图动态采样的分布式批采样器。

    默认目标：
        - 每个 epoch 保留全部正图
        - 每个 epoch 无放回抽取 6907 张空图
        - 空图比例约为 25%
        - 4 GPU、global batch=8 时，每个全局 batch 为 6 正 + 2 空
        - 保证每个 rank 的 local batch 至少含一张正图

    参数
    ----
    dataset:
        Ultralytics 训练 Dataset，需要包含 dataset.labels。
    local_batch_size:
        每张 GPU 上的 batch size。
        global batch=8、world_size=4 时，该值应为 2。
    negative_per_epoch:
        每个 epoch 抽取的空图数量。
    negative_ratio:
        每个全局 batch 中空图目标比例。
    seed:
        基础随机种子。
    """

    def __init__(
        self,
        dataset,
        local_batch_size: int,
        negative_per_epoch: int = 6907,
        negative_ratio: float = 0.25,
        seed: int = 42,
        num_replicas: int | None = None,
        rank: int | None = None,
    ) -> None:
        if num_replicas is None:
            num_replicas = (
                dist.get_world_size()
                if dist.is_available() and dist.is_initialized()
                else 1
            )

        if rank is None:
            rank = (
                dist.get_rank()
                if dist.is_available() and dist.is_initialized()
                else 0
            )

        self.dataset = dataset
        self.local_batch_size = int(local_batch_size)
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.negative_per_epoch = int(negative_per_epoch)
        self.negative_ratio = float(negative_ratio)
        self.seed = int(seed)
        self.epoch = 0

        if self.local_batch_size <= 0:
            raise ValueError(
                f"local_batch_size must be positive, got {local_batch_size}"
            )

        if not 0.0 < self.negative_ratio < 1.0:
            raise ValueError(
                f"negative_ratio must be in (0, 1), got {negative_ratio}"
            )

        if not hasattr(dataset, "labels"):
            raise AttributeError(
                "Dataset has no 'labels' attribute. "
                "Expected an Ultralytics detection/OBB dataset."
            )

        self.positive_indices: list[int] = []
        self.negative_indices: list[int] = []

        for index, label in enumerate(dataset.labels):
            cls = label.get("cls")

            if cls is None:
                num_objects = 0
            elif isinstance(cls, torch.Tensor):
                num_objects = int(cls.numel())
            else:
                num_objects = int(len(cls))

            if num_objects > 0:
                self.positive_indices.append(index)
            else:
                self.negative_indices.append(index)

        if not self.positive_indices:
            raise RuntimeError("No positive training images were found.")

        if self.negative_per_epoch > len(self.negative_indices):
            raise ValueError(
                "negative_per_epoch exceeds available empty images: "
                f"{self.negative_per_epoch} > {len(self.negative_indices)}"
            )

        self.global_batch_size = (
            self.local_batch_size * self.num_replicas
        )

        self.negatives_per_global_batch = max(
            1,
            int(round(
                self.global_batch_size * self.negative_ratio
            )),
        )
        self.positives_per_global_batch = (
            self.global_batch_size
            - self.negatives_per_global_batch
        )

        # 为保证每个 rank 至少有一张正图，
        # 每个全局 batch 的正图数不能少于 rank 数。
        if self.positives_per_global_batch < self.num_replicas:
            raise ValueError(
                "Too many negatives per global batch to guarantee "
                "one positive image per rank. "
                f"global_batch={self.global_batch_size}, "
                f"positive_per_batch={self.positives_per_global_batch}, "
                f"world_size={self.num_replicas}"
            )

        # local batch 中至少保留一个正图，因此每个 rank 最多只能
        # 放 local_batch_size - 1 个空图。
        max_negatives_without_empty_rank = (
            self.num_replicas
            * max(self.local_batch_size - 1, 0)
        )

        if (
            self.negatives_per_global_batch
            > max_negatives_without_empty_rank
        ):
            raise ValueError(
                "Current local batch is too small to distribute negatives "
                "while keeping at least one positive on every rank. "
                f"negatives_per_global_batch="
                f"{self.negatives_per_global_batch}, "
                f"maximum={max_negatives_without_empty_rank}"
            )

        positive_batches = math.ceil(
            len(self.positive_indices)
            / self.positives_per_global_batch
        )
        negative_batches = math.ceil(
            self.negative_per_epoch
            / self.negatives_per_global_batch
        )

        self.num_global_batches = max(
            positive_batches,
            negative_batches,
        )

        self.required_positive_count = (
            self.num_global_batches
            * self.positives_per_global_batch
        )
        self.required_negative_count = (
            self.num_global_batches
            * self.negatives_per_global_batch
        )

    def set_epoch(self, epoch: int) -> None:
        """设置当前 epoch，使每轮抽取不同但可复现的空图。"""
        self.epoch = int(epoch)

    @staticmethod
    def _pad_to_length(
        indices: list[int],
        required_length: int,
    ) -> list[int]:
        """
        将索引补齐到固定长度。

        只在最后一个不完整 batch 出现极少量重复，不会丢掉正图。
        """
        if len(indices) >= required_length:
            return indices[:required_length]

        if not indices:
            raise RuntimeError("Cannot pad an empty index list.")

        result = list(indices)
        need = required_length - len(result)

        while need > 0:
            take = min(need, len(indices))
            result.extend(indices[:take])
            need -= take

        return result

    def _build_epoch_indices(
        self,
    ) -> tuple[list[int], list[int]]:
        """
        生成当前 epoch 的：
            - 全部随机排列后的正图
            - 随机抽取的空图
        """
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)

        positive_perm = torch.randperm(
            len(self.positive_indices),
            generator=generator,
        ).tolist()

        negative_perm = torch.randperm(
            len(self.negative_indices),
            generator=generator,
        )[:self.negative_per_epoch].tolist()

        selected_positive = [
            self.positive_indices[i]
            for i in positive_perm
        ]
        selected_negative = [
            self.negative_indices[i]
            for i in negative_perm
        ]

        selected_positive = self._pad_to_length(
            selected_positive,
            self.required_positive_count,
        )
        selected_negative = self._pad_to_length(
            selected_negative,
            self.required_negative_count,
        )

        return selected_positive, selected_negative

    def __iter__(self) -> Iterator[list[int]]:
        positive, negative = self._build_epoch_indices()

        pos_cursor = 0
        neg_cursor = 0

        python_rng = random.Random(self.seed + self.epoch)

        for batch_idx in range(self.num_global_batches):
            pos_chunk = positive[
                pos_cursor:
                pos_cursor + self.positives_per_global_batch
            ]
            neg_chunk = negative[
                neg_cursor:
                neg_cursor + self.negatives_per_global_batch
            ]

            pos_cursor += self.positives_per_global_batch
            neg_cursor += self.negatives_per_global_batch

            local_batches: list[list[int | None]] = [
                [None] * self.local_batch_size
                for _ in range(self.num_replicas)
            ]

            # 每个 global batch 轮换 rank 顺序，
            # 避免总是同一批 GPU 接收空图。
            rank_order = [
                (batch_idx + offset) % self.num_replicas
                for offset in range(self.num_replicas)
            ]

            pos_idx = 0

            # 第一个位置全部填正图，保证每个 rank 至少一张正图。
            for rank_id in rank_order:
                local_batches[rank_id][0] = pos_chunk[pos_idx]
                pos_idx += 1

            # 构建各 rank 的剩余槽位。
            remaining_slots: list[tuple[int, int]] = []

            for slot_id in range(
                1,
                self.local_batch_size,
            ):
                for rank_id in rank_order:
                    remaining_slots.append(
                        (rank_id, slot_id)
                    )

            # 先把空图放入不同 rank 的剩余槽位。
            for neg_index, (rank_id, slot_id) in zip(
                neg_chunk,
                remaining_slots[
                    :self.negatives_per_global_batch
                ],
            ):
                local_batches[rank_id][slot_id] = neg_index

            # 其余槽位全部填正图。
            for rank_id, slot_id in remaining_slots[
                self.negatives_per_global_batch:
            ]:
                local_batches[rank_id][slot_id] = pos_chunk[pos_idx]
                pos_idx += 1

            local_batch = local_batches[self.rank]

            if any(index is None for index in local_batch):
                raise RuntimeError(
                    "Batch construction left an unfilled slot."
                )

            # local batch 内部再轻微打乱，避免固定正/负位置。
            final_batch = [int(index) for index in local_batch]
            python_rng.shuffle(final_batch)

            yield final_batch

    def __len__(self) -> int:
        """每个 rank 每个 epoch 的 batch 数。"""
        return self.num_global_batches