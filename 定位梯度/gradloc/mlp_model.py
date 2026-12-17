"""含BatchNorm1d与Dropout的MLP分类器。
刻意加入这两层:它们在train()/eval()下行为不同——
- Dropout:train随机置零并放大1/(1-p);eval 恒等。
- BatchNorm:train用当前批统计量并更新running_mean/var;eval用running统计量且不更新。
因此"忘记model.eval() / model.train()"会产生可测的差异。
"""
from __future__ import annotations

import torch
from torch import nn


class MLPClassifier(nn.Module):
    def __init__(
        self,
        in_features: int = 5,
        hidden: int = 32,
        n_classes: int = 2,
        dropout: float = 0.3,
        use_batchnorm: bool = True,
    ) -> None:
        super().__init__()
        # BN之前的Linear不需要偏置:BN减去批均值后,偏置b对输出无影响,∂L/∂b ≡ 0
        # (实测保留偏置时backbone.0.bias的梯度只有~1e-9的数值噪声,step后完全不变)
        layers: list[nn.Module] = [nn.Linear(in_features, hidden, bias=not use_batchnorm)]
        if use_batchnorm:
            layers.append(nn.BatchNorm1d(hidden))
        layers += [nn.ReLU(), nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.ReLU()]
        self.backbone = nn.Sequential(*layers)
        self.head = nn.Linear(hidden, n_classes)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.extract_features(x))


def build_mlp(seed: int = 0, **kwargs) -> MLPClassifier:
    """以固定种子初始化,保证同一种子得到完全相同的初始参数。"""
    torch.manual_seed(seed)
    return MLPClassifier(**kwargs)
