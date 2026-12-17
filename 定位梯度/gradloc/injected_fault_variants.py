"""刻意注入的故障版本。每个函数/类相对correct_training_loop.py只改动一处,
标注为 [FAULT-Fx],便于对照diff讲解"症状 → 定位 → 根因 → 修复"。

F1 missing_zero_grad            训练步不清零梯度 → 梯度跨步累加
F2 missing_backward             训练步不调用loss.backward() → 没有梯度,参数不动
F3 missing_optimizer_step       训练步不调用optimizer.step() → 有梯度但参数不动
F4 zero_grad_after_backward     zero_grad放在backward与step之间 → 梯度刚算完就被清掉
F5 evaluate_missing_eval_mode   评估不调用model.eval() → Dropout仍随机、BN统计量被验证集污染
F6 train_missing_train_mode     epoch开始不调用 model.train() → 第一次评估后一直以eval模式训练
F7 evaluate_missing_no_grad     评估不包torch.no_grad() → 构建计算图、输出带梯度
F8 detached_backbone            模型前向中误用.detach() → 计算图断开,backbone无梯度
F9 optimizer_missing_params     优化器只注册了head的参数 → backbone有梯度但永不更新
"""
from __future__ import annotations

from typing import Iterable

import torch
from torch import nn

from .correct_training_loop import Batch, EvalResult, LossFn, train_step
from .mlp_model import MLPClassifier


# ---------------- 训练步相关 ----------------
def train_step_missing_zero_grad(model: nn.Module, batch: Batch, loss_fn: LossFn, optimizer) -> float:
    inputs, targets = batch
    # [FAULT-F1]缺少optimizer.zero_grad()
    loss = loss_fn(model(inputs), targets)
    if not torch.isfinite(loss):
        raise FloatingPointError(f"loss 非有限值: {loss.item()}")
    loss.backward()
    optimizer.step()
    return loss.item()


def train_step_missing_backward(model: nn.Module, batch: Batch, loss_fn: LossFn, optimizer) -> float:
    inputs, targets = batch
    optimizer.zero_grad(set_to_none=True)
    loss = loss_fn(model(inputs), targets)
    if not torch.isfinite(loss):
        raise FloatingPointError(f"loss非有限值: {loss.item()}")
    # [FAULT-F2]缺少loss.backward()
    optimizer.step()
    return loss.item()


def train_step_missing_optimizer_step(model: nn.Module, batch: Batch, loss_fn: LossFn, optimizer) -> float:
    inputs, targets = batch
    optimizer.zero_grad(set_to_none=True)
    loss = loss_fn(model(inputs), targets)
    if not torch.isfinite(loss):
        raise FloatingPointError(f"loss非有限值: {loss.item()}")
    loss.backward()
    # [FAULT-F3]缺少optimizer.step()
    return loss.item()


def train_step_zero_grad_after_backward(model: nn.Module, batch: Batch, loss_fn: LossFn, optimizer) -> float:
    inputs, targets = batch
    loss = loss_fn(model(inputs), targets)
    if not torch.isfinite(loss):
        raise FloatingPointError(f"loss非有限值: {loss.item()}")
    loss.backward()
    optimizer.zero_grad(set_to_none=True)  # [FAULT-F4]清零放错位置:在backward之后、step之前
    optimizer.step()
    return loss.item()


# ---------------- 评估/模式相关 ----------------
def evaluate_missing_eval_mode(model: nn.Module, loader: Iterable[Batch], loss_fn: LossFn) -> EvalResult:
    # [FAULT-F5]缺少model.eval()
    logits_list, targets_list = [], []
    with torch.no_grad():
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


def train_one_epoch_missing_train_mode(
    model: nn.Module, loader: Iterable[Batch], loss_fn: LossFn, optimizer, step_fn=train_step
) -> float:
    # [FAULT-F6]缺少model.train()
    total, count = 0.0, 0
    for batch in loader:
        loss = step_fn(model, batch, loss_fn, optimizer)
        bs = len(batch[1])
        total += loss * bs
        count += bs
    if count == 0:
        raise ValueError("训练DataLoader为空")
    return total / count


def evaluate_missing_no_grad(model: nn.Module, loader: Iterable[Batch], loss_fn: LossFn) -> EvalResult:
    model.eval()
    logits_list, targets_list = [], []
    # [FAULT-F7]缺少with torch.no_grad():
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


# ---------------- 模型 / 优化器相关 ----------------
class DetachedBackboneMLP(MLPClassifier):
    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x).detach()  # [FAULT-F8]误用detach,梯度无法回传到backbone


def build_detached_backbone_mlp(seed: int = 0, **kwargs) -> DetachedBackboneMLP:
    torch.manual_seed(seed)
    return DetachedBackboneMLP(**kwargs)


def build_sgd_optimizer_head_only(model: nn.Module, lr: float = 0.1, momentum: float = 0.9) -> torch.optim.Optimizer:
    # [FAULT-F9]只把head的参数交给优化器
    return torch.optim.SGD(model.head.parameters(), lr=lr, momentum=momentum)
