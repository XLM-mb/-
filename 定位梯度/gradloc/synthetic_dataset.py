from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader, TensorDataset

DATASET_VERSION = "two-moons-v1"


@dataclass(frozen=True)
class DatasetSplits:
    train: TensorDataset
    val: TensorDataset
    test: TensorDataset
    feature_mean: torch.Tensor
    feature_std: torch.Tensor


def make_two_moons_with_noise(
    n_samples: int = 2000,
    noise: float = 0.15,
    n_nuisance_features: int = 3,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """生成双月牙数据并拼接噪声特征,返回 (X[float32, N×D], y[int64, N])。"""
    if n_samples < 2:
        raise ValueError("n_samples 至少为 2")
    g = torch.Generator().manual_seed(seed)
    n0 = n_samples // 2
    n1 = n_samples - n0
    t0 = torch.rand(n0, generator=g) * math.pi
    t1 = torch.rand(n1, generator=g) * math.pi
    moon0 = torch.stack([torch.cos(t0), torch.sin(t0)], dim=1)
    moon1 = torch.stack([1.0 - torch.cos(t1), 0.5 - torch.sin(t1)], dim=1)
    xy = torch.cat([moon0, moon1], dim=0)
    xy = xy + noise * torch.randn(xy.shape, generator=g)
    nuisance = torch.randn(n_samples, n_nuisance_features, generator=g)
    x = torch.cat([xy, nuisance], dim=1).float()
    y = torch.cat([torch.zeros(n0), torch.ones(n1)]).long()
    perm = torch.randperm(n_samples, generator=g)
    return x[perm], y[perm]


def split_and_standardize(
    x: torch.Tensor,
    y: torch.Tensor,
    fractions: tuple[float, float, float] = (0.7, 0.15, 0.15),
) -> DatasetSplits:
    """按比例切分(输入应已打乱),只用train统计量做标准化。"""
    if abs(sum(fractions) - 1.0) > 1e-9:
        raise ValueError("fractions之和必须为1")
    n = len(x)
    n_train = int(n * fractions[0])
    n_val = int(n * fractions[1])
    x_train, y_train = x[:n_train], y[:n_train]
    x_val, y_val = x[n_train : n_train + n_val], y[n_train : n_train + n_val]
    x_test, y_test = x[n_train + n_val :], y[n_train + n_val :]
    mean = x_train.mean(dim=0)
    std = x_train.std(dim=0).clamp_min(1e-8)

    def norm(t: torch.Tensor) -> torch.Tensor:
        return (t - mean) / std

    return DatasetSplits(
        train=TensorDataset(norm(x_train), y_train),
        val=TensorDataset(norm(x_val), y_val),
        test=TensorDataset(norm(x_test), y_test),
        feature_mean=mean,
        feature_std=std,
    )


def build_dataloaders(
    splits: DatasetSplits, batch_size: int = 64, seed: int = 0
) -> dict[str, DataLoader]:
    """train打乱且drop_last=True(避免最后出现size=1的批,BatchNorm训练模式会报错);
    val/test不打乱、不丢样本。"""
    g = torch.Generator().manual_seed(seed)
    return {
        "train": DataLoader(splits.train, batch_size=batch_size, shuffle=True, drop_last=True, generator=g),
        "val": DataLoader(splits.val, batch_size=batch_size, shuffle=False, drop_last=False),
        "test": DataLoader(splits.test, batch_size=batch_size, shuffle=False, drop_last=False),
    }


def make_default_splits(seed: int = 0, n_samples: int = 2000) -> DatasetSplits:
    x, y = make_two_moons_with_noise(n_samples=n_samples, seed=seed)
    return split_and_standardize(x, y)
