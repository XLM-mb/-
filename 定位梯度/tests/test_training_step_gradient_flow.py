"""训练步的梯度流测试:清零 → 反向 → 梯度保留 → 更新。"""
from __future__ import annotations

import torch

from gradloc.gradient_diagnostics import (
    count_gradient_accumulations,
    gradient_summary,
    parameter_changes,
    params_missing_from_optimizer,
    snapshot_parameters,
    total_grad_norm,
)


def _fresh(recipe, lr=0.1):
    model = recipe.build_model(seed=0)
    model.train()
    return model, recipe.build_optimizer(model, lr=lr, momentum=0.0)


def _step(recipe, model, batch, loss_fn, opt):
    torch.manual_seed(123)  # 固定 Dropout 掩码
    return recipe.train_step(model, batch, loss_fn, opt)


def test_backward_writes_gradient_into_every_parameter(recipe, fixed_batch, loss_fn):
    """backward 必须恰好向每个可训练参数写入一次梯度(钩子计数 == 1)。"""
    model, opt = _fresh(recipe)
    with count_gradient_accumulations(model) as counter:
        _step(recipe, model, fixed_batch, loss_fn, opt)
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    not_reached = [n for n in names if counter[n] != 1]
    assert not not_reached, f"backward 未写入梯度的参数: {not_reached}"


def test_every_parameter_has_finite_nonzero_grad_after_step(recipe, fixed_batch, loss_fn):
    model, opt = _fresh(recipe)
    _step(recipe, model, fixed_batch, loss_fn, opt)
    bad = {n: info for n, info in gradient_summary(model).items()
           if info.is_none or not info.finite or info.norm == 0.0}
    assert not bad, f"step 结束时梯度缺失/为零/非有限: {sorted(bad)}"


def test_gradients_do_not_accumulate_across_steps(recipe, fixed_batch, loss_fn):
    """lr=0 时参数不动,相同输入连续两步的梯度必须逐元素相同;不清零则第二步变为 2 倍。"""
    model, opt = _fresh(recipe, lr=0.0)
    _step(recipe, model, fixed_batch, loss_fn, opt)
    g1 = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    _step(recipe, model, fixed_batch, loss_fn, opt)
    g2 = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    assert g1.keys() == g2.keys()
    for n in g1:
        assert torch.allclose(g2[n], g1[n], rtol=1e-6, atol=1e-8), (
            f"{n}: ‖g₂‖/‖g₁‖ = {(g2[n].norm() / g1[n].norm().clamp_min(1e-12)).item():.4f}(应为 1)")


def test_every_parameter_changes_after_one_step(recipe, fixed_batch, loss_fn):
    model, opt = _fresh(recipe)
    before = snapshot_parameters(model)
    _step(recipe, model, fixed_batch, loss_fn, opt)
    unchanged = [n for n, d in parameter_changes(before, model).items() if d == 0.0]
    assert not unchanged, f"一次 step 后未改变的参数: {unchanged}"


def test_sgd_update_matches_formula_for_every_parameter(recipe, fixed_batch, loss_fn):
    """公式 θ' = θ − η·∇L(θ) 逐参数核对:∇L 由独立的参考计算(同一输入、同一 Dropout 掩码)得到。"""
    from gradloc.mlp_model import build_mlp

    lr = 0.05
    model, opt = _fresh(recipe, lr=lr)
    # 参考模型永远使用正确结构与同一初始化(即使被测模型含 detach 故障,参考梯度依然完整)
    reference = build_mlp(seed=0)
    reference.train()
    torch.manual_seed(123)
    loss_fn(reference(fixed_batch[0]), fixed_batch[1]).backward()
    expected = {n: p.detach() - lr * p.grad for n, p in reference.named_parameters()}
    # 先让 model 带上一份"陈旧梯度",用于暴露缺少 zero_grad 的累加问题
    torch.manual_seed(999)
    loss_fn(model(fixed_batch[0]), fixed_batch[1]).backward()
    _step(recipe, model, fixed_batch, loss_fn, opt)
    mismatched = [n for n, p in model.named_parameters()
                  if not torch.allclose(p.detach(), expected[n], rtol=1e-5, atol=1e-7)]
    assert not mismatched, f"不满足 θ'=θ−η∇L 的参数: {mismatched}"


def test_optimizer_covers_all_trainable_parameters(recipe):
    model = recipe.build_model(seed=0)
    opt = recipe.build_optimizer(model, lr=0.1, momentum=0.0)
    missing = params_missing_from_optimizer(model, opt)
    assert not missing, f"未注册到优化器的参数: {missing}"


def test_total_grad_norm_is_positive_for_correct_reference(fixed_batch, loss_fn):
    """自检:探针本身在正确实现上能观测到非零梯度(防止探针失效导致假阳性通过)。"""
    from gradloc.training_recipes import CORRECT

    model, opt = _fresh(CORRECT, lr=0.0)
    _step(CORRECT, model, fixed_batch, loss_fn, opt)
    assert total_grad_norm(model) > 0
