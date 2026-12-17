"""评估模式与 no_grad 测试:eval() 关闭随机性且不改状态;no_grad 不建图;评估后能切回 train()。"""
from __future__ import annotations

import torch
from torch.utils.data import DataLoader, TensorDataset

from gradloc.gradient_diagnostics import (
    batchnorm_running_stats,
    parameter_changes,
    record_forward_context,
    snapshot_parameters,
    stats_equal,
)


def _trained(recipe, batch, loss_fn, steps=5):
    """训练几步,得到处于 train 模式、BN 统计量非初始值的模型。"""
    model = recipe.build_model(seed=0)
    opt = recipe.build_optimizer(model, lr=0.1, momentum=0.0)
    model.train()
    for i in range(steps):
        torch.manual_seed(i)
        recipe.train_step(model, batch, loss_fn, opt)
    return model, opt


def _loader(batch, bs=32):
    return DataLoader(TensorDataset(*batch), batch_size=bs, shuffle=False, drop_last=True)


def test_evaluate_runs_without_autograd_graph(recipe, fixed_batch, loss_fn):
    model, _ = _trained(recipe, fixed_batch, loss_fn)
    with record_forward_context(model) as records:
        result = recipe.evaluate(model, _loader(fixed_batch), loss_fn)
    assert records, "评估没有执行前向"
    assert not any(r.grad_enabled for r in records), "评估前向时 torch.is_grad_enabled() 为 True"
    assert not result.logits.requires_grad, "评估输出带有 grad_fn,说明构建了计算图"
    assert result.logits.grad_fn is None


def test_evaluate_forward_runs_in_eval_mode(recipe, fixed_batch, loss_fn):
    model, _ = _trained(recipe, fixed_batch, loss_fn)
    with record_forward_context(model) as records:
        recipe.evaluate(model, _loader(fixed_batch), loss_fn)
    assert all(not r.training for r in records), "评估前向时 model.training 为 True"
    assert all(not m.training for m in model.modules()), "评估结束后仍有子模块处于 train 模式"


def test_evaluate_is_deterministic_and_side_effect_free(recipe, fixed_batch, loss_fn):
    model, _ = _trained(recipe, fixed_batch, loss_fn)
    params_before = snapshot_parameters(model)
    bn_before = batchnorm_running_stats(model)
    torch.manual_seed(1)
    r1 = recipe.evaluate(model, _loader(fixed_batch), loss_fn)
    torch.manual_seed(2)  # 不同随机种子:若 Dropout 仍开启,两次输出必然不同
    r2 = recipe.evaluate(model, _loader(fixed_batch), loss_fn)
    assert torch.equal(r1.logits.detach(), r2.logits.detach()), "两次评估输出不同(Dropout 仍在随机置零)"
    assert stats_equal(bn_before, batchnorm_running_stats(model)), "评估改写了 BN running 统计量"
    assert all(d == 0.0 for d in parameter_changes(params_before, model).values()), "评估改变了参数"


def test_training_forward_returns_to_train_mode_after_evaluation(recipe, fixed_batch, loss_fn):
    model, opt = _trained(recipe, fixed_batch, loss_fn, steps=1)
    recipe.evaluate(model, _loader(fixed_batch), loss_fn)  # 评估会把模型切到 eval
    with record_forward_context(model) as records:
        recipe.train_one_epoch(model, _loader(fixed_batch), loss_fn, opt, step_fn=recipe.train_step)
    assert records and all(r.training for r in records), (
        f"评估之后训练前向的 training 标志: {[r.training for r in records]}")
