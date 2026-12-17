"""端到端:能过拟合单个固定批;完整训练在验证集上达到目标准确率。"""
from __future__ import annotations

import torch

from gradloc.training_recipes import fit_recipe

TARGET_VAL_ACC = 0.95


def test_overfits_single_fixed_batch(recipe, fixed_batch, loss_fn):
    model = recipe.build_model(seed=0, dropout=0.0)
    opt = recipe.build_optimizer(model, lr=0.1, momentum=0.9)
    model.train()
    losses = []
    for i in range(100):
        torch.manual_seed(i)
        losses.append(recipe.train_step(model, fixed_batch, loss_fn, opt))
    assert losses[-1] < 0.2 * losses[0], f"100 步后 loss {losses[0]:.4f} → {losses[-1]:.4f},未明显下降"


def test_fit_reaches_target_validation_accuracy(recipe, loaders):
    history = fit_recipe(recipe, loaders, epochs=15, lr=0.1, seed=0)
    best_val = max(r["val_acc"] for r in history if r["epoch"] != "final_test")
    assert best_val >= TARGET_VAL_ACC, f"最佳验证准确率 {best_val:.4f} < {TARGET_VAL_ACC}"
