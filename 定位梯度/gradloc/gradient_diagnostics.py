from __future__ import annotations

from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator

import torch
from torch import nn


def snapshot_parameters(model: nn.Module) -> dict[str, torch.Tensor]:
    return {n: p.detach().clone() for n, p in model.named_parameters()}


def parameter_changes(before: dict[str, torch.Tensor], model: nn.Module) -> dict[str, float]:
    """返回每个参数的最大绝对变化量。"""
    return {n: (p.detach() - before[n]).abs().max().item() for n, p in model.named_parameters()}


@dataclass(frozen=True)
class GradInfo:
    is_none: bool
    norm: float
    finite: bool


def gradient_summary(model: nn.Module) -> dict[str, GradInfo]:
    out = {}
    for n, p in model.named_parameters():
        if p.grad is None:
            out[n] = GradInfo(is_none=True, norm=0.0, finite=True)
        else:
            out[n] = GradInfo(False, p.grad.norm().item(), bool(torch.isfinite(p.grad).all()))
    return out


def total_grad_norm(model: nn.Module) -> float:
    sq = [p.grad.pow(2).sum() for p in model.parameters() if p.grad is not None]
    return torch.stack(sq).sum().sqrt().item() if sq else 0.0


@contextmanager
def count_gradient_accumulations(model: nn.Module) -> Iterator[Counter]:
    """统计上下文内 backward 向每个参数写入梯度的次数。"""
    counter: Counter = Counter()
    handles = []
    for name, p in model.named_parameters():
        if p.requires_grad:
            handles.append(p.register_post_accumulate_grad_hook(lambda _p, _n=name: counter.update([_n])))
    try:
        yield counter
    finally:
        for h in handles:
            h.remove()


def params_missing_from_optimizer(model: nn.Module, optimizer: torch.optim.Optimizer) -> list[str]:
    registered = {id(p) for g in optimizer.param_groups for p in g["params"]}
    return [n for n, p in model.named_parameters() if p.requires_grad and id(p) not in registered]


@dataclass(frozen=True)
class ForwardRecord:
    training: bool
    grad_enabled: bool


@contextmanager
def record_forward_context(model: nn.Module) -> Iterator[list[ForwardRecord]]:
    records: list[ForwardRecord] = []

    def hook(module: nn.Module, _inputs):
        records.append(ForwardRecord(module.training, torch.is_grad_enabled()))

    handle = model.register_forward_pre_hook(hook)
    try:
        yield records
    finally:
        handle.remove()


def batchnorm_running_stats(model: nn.Module) -> dict[str, torch.Tensor]:
    stats = {}
    for name, m in model.named_modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            stats[f"{name}.running_mean"] = m.running_mean.clone()
            stats[f"{name}.running_var"] = m.running_var.clone()
            stats[f"{name}.num_batches_tracked"] = m.num_batches_tracked.clone()
    return stats


def stats_equal(a: dict[str, torch.Tensor], b: dict[str, torch.Tensor]) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)
