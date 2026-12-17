"""正确的最小训练程序。

  前向:      z = f_θ(x),   L(θ) = (1/B) Σ_i CE(z_i, y_i)
  清零:      g ← 0                       optimizer.zero_grad()
  反向:      g ← ∇_θ L(θ)                loss.backward()   (autograd把梯度"累加"进.grad)
  更新(SGD+动量μ):
             v ← μ·v + g,  θ ← θ − η·v    optimizer.step()
  评估:      model.eval()  关闭Dropout、BN改用running统计量且不再更新
             torch.no_grad()  不记录计算图,输出requires_grad=False,省显存/内存
  训练:      model.train()  每个epoch开始时切回训练模式(评估之后必须切回)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable

import torch
from torch import nn

Batch = tuple[torch.Tensor, torch.Tensor]
LossFn = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def build_sgd_optimizer(model: nn.Module, lr: float = 0.1, momentum: float = 0.9) -> torch.optim.Optimizer:
    """优化器必须覆盖模型的全部可训练参数。"""
    return torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum)


def train_step(model: nn.Module, batch: Batch, loss_fn: LossFn, optimizer: torch.optim.Optimizer) -> float:
    inputs, targets = batch
    optimizer.zero_grad(set_to_none=True)  # (1)清零:本步梯度不与上一步累加
    logits = model(inputs)  # (2)前向
    loss = loss_fn(logits, targets)
    if not torch.isfinite(loss):  # 边界保护:NaN/Inf时在更新参数之前就失败
        raise FloatingPointError(f"loss 非有限值: {loss.item()}")
    loss.backward()  # (3)反向:填充每个参数的.grad
    optimizer.step()  # (4)更新:θ ← θ − η·v
    return loss.item()


def train_one_epoch(
    model: nn.Module,
    loader: Iterable[Batch],
    loss_fn: LossFn,
    optimizer: torch.optim.Optimizer,
    step_fn: Callable[..., float] = train_step,
) -> float:
    model.train()  # 评估后必须切回训练模式
    total, count = 0.0, 0
    for batch in loader:
        loss = step_fn(model, batch, loss_fn, optimizer)
        bs = len(batch[1])
        total += loss * bs
        count += bs
    if count == 0:
        raise ValueError("训练DataLoader为空")
    return total / count


@dataclass
class EvalResult:
    loss: float
    accuracy: float
    logits: torch.Tensor


def evaluate(model: nn.Module, loader: Iterable[Batch], loss_fn: LossFn) -> EvalResult:
    model.eval()  # 关闭Dropout;BN使用并冻结running统计量
    logits_list: list[torch.Tensor] = []
    targets_list: list[torch.Tensor] = []
    with torch.no_grad():  # 不构建计算图
        for inputs, targets in loader:
            logits_list.append(model(inputs))
            targets_list.append(targets)
        if not logits_list:
            raise ValueError("评估DataLoader为空")
        logits = torch.cat(logits_list)
        targets = torch.cat(targets_list)
        loss = loss_fn(logits, targets).item()
        accuracy = (logits.argmax(dim=1) == targets).float().mean().item()
    return EvalResult(loss=loss, accuracy=accuracy, logits=logits)
