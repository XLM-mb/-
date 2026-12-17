from __future__ import annotations

import torch
from torch import nn

from gradloc.mlp_model import build_mlp


def test_linear_regression_mse_gradient_matches_closed_form():
    """L = (1/N)‖Xw + b − y‖² ⇒ ∂L/∂w = (2/N)Xᵀ(Xw+b−y),∂L/∂b = (2/N)Σ(Xw+b−y)。"""
    g = torch.Generator().manual_seed(0)
    x = torch.randn(50, 4, generator=g, dtype=torch.float64)
    y = torch.randn(50, 1, generator=g, dtype=torch.float64)
    layer = nn.Linear(4, 1).double()
    loss = nn.functional.mse_loss(layer(x), y)
    loss.backward()
    residual = (x @ layer.weight.detach().T + layer.bias.detach() - y)
    grad_w = (2.0 / len(x)) * residual.T @ x
    grad_b = (2.0 / len(x)) * residual.sum(dim=0)
    assert torch.allclose(layer.weight.grad, grad_w, atol=1e-12)
    assert torch.allclose(layer.bias.grad, grad_b, atol=1e-12)


def test_cross_entropy_gradient_wrt_logits_is_softmax_minus_onehot():
    """L = (1/B)Σ −log softmax(z)_y ⇒ ∂L/∂z = (softmax(z) − onehot(y)) / B。"""
    g = torch.Generator().manual_seed(1)
    z = torch.randn(8, 3, generator=g, dtype=torch.float64, requires_grad=True)
    y = torch.tensor([0, 1, 2, 1, 0, 2, 2, 1])
    nn.functional.cross_entropy(z, y).backward()
    expected = (torch.softmax(z.detach(), dim=1) - nn.functional.one_hot(y, 3).double()) / len(y)
    assert torch.allclose(z.grad, expected, atol=1e-12)


def test_mlp_autograd_matches_finite_differences_in_eval_mode():
    """eval 模式下网络是确定性函数,可用中心差分(gradcheck)逐元素核对 autograd。"""
    model = build_mlp(seed=0).double().eval()
    x = torch.randn(6, 5, dtype=torch.float64)
    y = torch.tensor([0, 1, 1, 0, 1, 0])
    params = [p for p in model.parameters()]

    def loss_of(*flat_params):
        named = dict(zip([n for n, _ in model.named_parameters()], flat_params))
        out = torch.func.functional_call(model, named, (x,))
        return nn.functional.cross_entropy(out, y)

    inputs = tuple(p.detach().clone().requires_grad_(True) for p in params)
    assert torch.autograd.gradcheck(loss_of, inputs, eps=1e-6, atol=1e-5)


def test_batchnorm_train_mode_gradient_matches_finite_differences():
    """train 模式 BN(用批统计量)的梯度同样可被差分验证(Dropout 设为 0 以去除随机性)。"""
    model = build_mlp(seed=0, dropout=0.0).double().train()
    x = torch.randn(8, 5, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda inp: model(inp).sum(), (x,), eps=1e-6, atol=1e-5)


def test_sgd_momentum_update_matches_formula():
    """v₁ = g₁, θ₁ = θ₀ − η v₁;  v₂ = μ v₁ + g₂, θ₂ = θ₁ − η v₂。"""
    lr, mu = 0.1, 0.9
    w = torch.tensor([1.0, -2.0], requires_grad=True)
    opt = torch.optim.SGD([w], lr=lr, momentum=mu)
    theta0 = w.detach().clone()
    opt.zero_grad()
    (w ** 2).sum().backward()  # g = 2w
    g1 = 2 * theta0
    opt.step()
    theta1 = theta0 - lr * g1
    assert torch.allclose(w.detach(), theta1)
    opt.zero_grad()
    (w ** 2).sum().backward()
    g2 = 2 * theta1
    opt.step()
    theta2 = theta1 - lr * (mu * g1 + g2)
    assert torch.allclose(w.detach(), theta2)


def test_backward_accumulates_into_grad_by_design():
    """PyTorch 语义:不清零时第二次 backward 把梯度加到 .grad 上(这正是 F1 故障的机理)。"""
    w = torch.tensor([3.0], requires_grad=True)
    (w * w).sum().backward()
    (w * w).sum().backward()
    assert torch.allclose(w.grad, torch.tensor([12.0]))  # 2 × (2w) = 12
