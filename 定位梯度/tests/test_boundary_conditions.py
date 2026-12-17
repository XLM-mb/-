"""边界条件:size=1 批、NaN 输入、lr=0、空 DataLoader、梯度累加等价性、可复现性。"""
from __future__ import annotations

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from gradloc import correct_training_loop as loop
from gradloc.gradient_diagnostics import parameter_changes, snapshot_parameters
from gradloc.mlp_model import build_mlp
from gradloc.synthetic_dataset import build_dataloaders, make_two_moons_with_noise, split_and_standardize
from gradloc.training_recipes import CORRECT, fit_recipe


def test_batchnorm_rejects_batch_of_one_in_train_mode(loss_fn):
    model = build_mlp(seed=0).train()
    opt = loop.build_sgd_optimizer(model)
    with pytest.raises(ValueError, match="Expected more than 1 value per channel"):
        loop.train_step(model, (torch.randn(1, 5), torch.tensor([0])), loss_fn, opt)


def test_train_loader_drop_last_prevents_batch_of_one():
    x, y = make_two_moons_with_noise(n_samples=200, seed=0)
    splits = split_and_standardize(x, y)  # train = 140 个样本;bs=139 → 剩余 1 个样本的尾批
    loader = build_dataloaders(splits, batch_size=139)["train"]
    sizes = [len(b[1]) for b in loader]
    assert sizes == [139], f"train 批大小应只有完整批: {sizes}"


def test_evaluate_handles_batch_of_one_in_eval_mode(loss_fn):
    model = build_mlp(seed=0)
    result = loop.evaluate(model, [(torch.randn(1, 5), torch.tensor([1]))], loss_fn)
    assert result.logits.shape == (1, 2)


def test_nonfinite_loss_raises_before_parameters_change(fixed_batch, loss_fn):
    model = build_mlp(seed=0).train()
    opt = loop.build_sgd_optimizer(model)
    x, y = fixed_batch
    x = x.clone()
    x[0, 0] = float("nan")
    before = snapshot_parameters(model)
    with pytest.raises(FloatingPointError):
        loop.train_step(model, (x, y), loss_fn, opt)
    assert all(d == 0.0 for d in parameter_changes(before, model).values())


def test_zero_learning_rate_keeps_parameters_but_still_computes_gradients(fixed_batch, loss_fn):
    model = build_mlp(seed=0).train()
    opt = loop.build_sgd_optimizer(model, lr=0.0, momentum=0.9)
    before = snapshot_parameters(model)
    loop.train_step(model, fixed_batch, loss_fn, opt)
    assert all(d == 0.0 for d in parameter_changes(before, model).values())
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())


def test_empty_loaders_raise(loss_fn):
    model = build_mlp(seed=0)
    opt = loop.build_sgd_optimizer(model)
    empty = DataLoader(TensorDataset(torch.empty(0, 5), torch.empty(0, dtype=torch.long)), batch_size=4)
    with pytest.raises(ValueError):
        loop.train_one_epoch(model, empty, loss_fn, opt)
    with pytest.raises(ValueError):
        loop.evaluate(model, empty, loss_fn)


def test_two_half_batch_accumulation_equals_full_batch_gradient(fixed_batch, loss_fn):
    """(1/2)(∇L_A + ∇L_B) == ∇L_{A∪B}(两半等大、无 BN/Dropout)——梯度累加的正确用法。"""
    x, y = fixed_batch
    full = build_mlp(seed=0, dropout=0.0, use_batchnorm=False)
    loss_fn(full(x), y).backward()
    acc = build_mlp(seed=0, dropout=0.0, use_batchnorm=False)
    for xs, ys in ((x[:32], y[:32]), (x[32:], y[32:])):
        (loss_fn(acc(xs), ys) / 2).backward()  # 不清零,有意累加
    for (n, p_full), (_, p_acc) in zip(full.named_parameters(), acc.named_parameters()):
        assert torch.allclose(p_full.grad, p_acc.grad, atol=1e-6), n


def test_same_seed_reproduces_identical_history(loaders):
    h1 = fit_recipe(CORRECT, loaders, epochs=3, seed=7)
    h2 = fit_recipe(CORRECT, loaders, epochs=3, seed=7)
    assert h1 == h2


def test_different_seed_changes_initialization():
    a, b = build_mlp(seed=1), build_mlp(seed=2)
    assert not torch.equal(a.head.weight, b.head.weight)
