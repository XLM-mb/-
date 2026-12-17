"""随机种子与确定性设置。
"""
from __future__ import annotations

import random

import torch

DEFAULT_SEED = 20261215


def set_global_seed(seed: int = DEFAULT_SEED) -> None:
    """同时设定Python与PyTorch(CPU)的随机种子。"""
    random.seed(seed)
    torch.manual_seed(seed)


def enable_determinism(num_threads: int = 1) -> None:
    """强制使用确定性算法并固定线程数,消除CPU多线程归约带来的浮点抖动。"""
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(num_threads)
