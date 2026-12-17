# 故障对完整训练的影响(15 epochs, lr=0.1, momentum=0.9, bs=64, seed=0)

| 编号 | 配方 | 首轮 train_loss | 末轮 train_loss | 最佳 val_acc | 末轮 val_acc | test_acc |
|---|---|---|---|---|---|---|
| - | correct | 0.4757 | 0.1225 | 0.9933 | 0.9900 | 0.9867 |
| F1 | missing_zero_grad | 1.8367 | 365.8854 | 0.8233 | 0.4533 | 0.4900 |
| F2 | missing_backward | 0.7062 | 0.7187 | 0.5700 | 0.5600 | 0.5300 |
| F3 | missing_optimizer_step | 0.7062 | 0.7187 | 0.5700 | 0.5600 | 0.5300 |
| F4 | zero_grad_after_backward | 0.7062 | 0.7187 | 0.5700 | 0.5600 | 0.5300 |
| F5 | evaluate_missing_eval_mode | 0.4757 | 0.1197 | 0.9633 | 0.9533 | 0.9467 |
| F6 | train_missing_train_mode | 0.4757 | 0.0300 | 0.9933 | 0.9900 | 0.9833 |
| F7 | evaluate_missing_no_grad | 0.4757 | 0.1225 | 0.9933 | 0.9900 | 0.9867 |
| F8 | detached_backbone | 0.5934 | 0.4140 | 0.8533 | 0.8267 | 0.8267 |
| F9 | optimizer_missing_params | 0.5934 | 0.4140 | 0.8533 | 0.8267 | 0.8267 |
