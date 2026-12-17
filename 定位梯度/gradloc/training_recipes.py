from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Callable

import torch
from torch import nn

from . import correct_training_loop as ok
from . import injected_fault_variants as bad
from .mlp_model import build_mlp
from .reproducibility import set_global_seed


@dataclass(frozen=True)
class TrainingRecipe:
    name: str
    fault_id: str  # "-" 表示正确实现
    build_model: Callable[..., nn.Module] = build_mlp
    build_optimizer: Callable[..., torch.optim.Optimizer] = ok.build_sgd_optimizer
    train_step: Callable[..., float] = ok.train_step
    train_one_epoch: Callable[..., float] = ok.train_one_epoch
    evaluate: Callable[..., ok.EvalResult] = ok.evaluate
    changed_component: str = "-"
    symptom: str = "-"
    fix: str = "-"
    extra: dict = field(default_factory=dict)


CORRECT = TrainingRecipe(name="correct", fault_id="-", symptom="无", fix="无")

_FAULTS = [
    replace(CORRECT, name="missing_zero_grad", fault_id="F1",
            train_step=bad.train_step_missing_zero_grad, changed_component="train_step",
            symptom="梯度跨步累加:两次相同step后 ‖g₂‖/‖g₁‖≈2;训练早期震荡/发散",
            fix="在forward之前调用optimizer.zero_grad(set_to_none=True)"),
    replace(CORRECT, name="missing_backward", fault_id="F2",
            train_step=bad.train_step_missing_backward, changed_component="train_step",
            symptom="所有参数.grad为None,梯度累加钩子0次触发,参数不变,loss不下降",
            fix="在optimizer.step()之前调用loss.backward()"),
    replace(CORRECT, name="missing_optimizer_step", fault_id="F3",
            train_step=bad.train_step_missing_optimizer_step, changed_component="train_step",
            symptom="梯度存在且有限,但所有参数在step前后完全相同",
            fix="backward之后调用optimizer.step()"),
    replace(CORRECT, name="zero_grad_after_backward", fault_id="F4",
            train_step=bad.train_step_zero_grad_after_backward, changed_component="train_step",
            symptom="梯度累加钩子触发了,但step结束时.grad为None,参数不变",
            fix="把zero_grad移到forward之前(backward与step之间不能有清零)"),
    replace(CORRECT, name="evaluate_missing_eval_mode", fault_id="F5",
            evaluate=bad.evaluate_missing_eval_mode, changed_component="evaluate",
            symptom="评估时model.training=True;两次评估结果不同;BN running_mean被验证集改写",
            fix="评估开始时调用model.eval()"),
    replace(CORRECT, name="train_missing_train_mode", fault_id="F6",
            train_one_epoch=bad.train_one_epoch_missing_train_mode, changed_component="train_one_epoch",
            symptom="第一次评估后训练前向中 model.training=False(Dropout关闭、BN不更新)",
            fix="每个epoch开始调用model.train()"),
    replace(CORRECT, name="evaluate_missing_no_grad", fault_id="F7",
            evaluate=bad.evaluate_missing_no_grad, changed_component="evaluate",
            symptom="评估前向时torch.is_grad_enabled()=True,输出logits.requires_grad=True",
            fix="评估循环包在with torch.no_grad(): 中"),
    replace(CORRECT, name="detached_backbone", fault_id="F8",
            build_model=bad.build_detached_backbone_mlp, changed_component="model.forward",
            symptom="head参数有梯度,backbone 参数.grad为None(钩子未触发)→ 计算图在backbone输出处断开",
            fix="删除前向中的.detach()"),
    replace(CORRECT, name="optimizer_missing_params", fault_id="F9",
            build_optimizer=bad.build_sgd_optimizer_head_only, changed_component="build_optimizer",
            symptom="backbone有有限非零梯度但step后不变;这些参数不在optimizer.param_groups中",
            fix="用model.parameters()构造优化器"),
]

RECIPES: dict[str, TrainingRecipe] = {CORRECT.name: CORRECT, **{r.name: r for r in _FAULTS}}
FAULT_RECIPES: dict[str, TrainingRecipe] = {r.name: r for r in _FAULTS}


def fit_recipe(
    recipe: TrainingRecipe,
    loaders: dict,
    epochs: int = 20,
    lr: float = 0.1,
    momentum: float = 0.9,
    seed: int = 0,
    log: Callable[[str], None] | None = None,
) -> list[dict]:
    """完整训练:每个epoch训练一次、在val上评估一次,返回逐epoch历史。"""
    set_global_seed(seed)
    # DataLoader的打乱顺序由它自己的generator决定,不受torch.manual_seed影响;
    # 若多次fit共享同一个loader,必须重置它,否则第二次训练的批顺序不同(实测曾导致不可复现)
    train_gen = getattr(loaders["train"], "generator", None)
    if train_gen is not None:
        train_gen.manual_seed(seed)
    model = recipe.build_model(seed=seed)
    optimizer = recipe.build_optimizer(model, lr=lr, momentum=momentum)
    loss_fn = nn.CrossEntropyLoss()
    history = []
    for epoch in range(1, epochs + 1):
        train_loss = recipe.train_one_epoch(model, loaders["train"], loss_fn, optimizer, step_fn=recipe.train_step)
        val = recipe.evaluate(model, loaders["val"], loss_fn)
        row = {"epoch": epoch, "train_loss": round(train_loss, 6), "val_loss": round(val.loss, 6),
               "val_acc": round(val.accuracy, 6)}
        history.append(row)
        if log:
            log(f"[{recipe.name}] epoch={epoch:02d} train_loss={train_loss:.4f} "
                f"val_loss={val.loss:.4f} val_acc={val.accuracy:.4f}")
    test = recipe.evaluate(model, loaders["test"], loss_fn)
    history.append({"epoch": "final_test", "test_loss": round(test.loss, 6), "test_acc": round(test.accuracy, 6)})
    return history
