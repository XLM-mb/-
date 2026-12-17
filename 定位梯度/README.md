# 工程实践:定位梯度与评估模式错误

一个最小PyTorch训练程序(梯度清零、反向传播、参数更新、train/eval、no_grad),外加9个刻意注入的故障、一个按顺序排查的故障定位器(检查C1–C8),以及一套测试:故障版本上稳定失败,修复后稳定通过。

## 一键复现

powershell
pip install -r requirements.txt
python scripts/collect_environment_info.py        # → logs/environment_info.txt
python scripts/run_baseline_training.py           # → logs/baseline_training_log.txt(基线 + 同种子重跑一致性)
python -m pytest                                  # 矩阵模式:111 passed, 35 xfailed(strict)
python scripts/run_fault_localization_demo.py     # → logs/fault_localization_report.md、fault_training_impact.md
python scripts/run_fault_vs_fixed_tests.py        # → logs/fault_vs_fixed_test_matrix.md(每个配方重复 3 次)

单独看"修复前红 / 修复后绿"(PowerShell):

powershell
$env:GRADLOC_RECIPE="missing_zero_grad"; python -m pytest; Remove-Item Env:GRADLOC_RECIPE
$env:GRADLOC_RECIPE="correct"; python -m pytest; Remove-Item Env:GRADLOC_RECIPE


## 目录

| 路径 | 内容 |
|---|---|
| `gradloc/correct_training_loop.py` | 正确实现:`train_step`(zero_grad→forward→backward→step)、`train_one_epoch`(model.train())、`evaluate`(model.eval()+no_grad) |
| `gradloc/injected_fault_variants.py` | F1–F9 故障版本,每个只改一处,标 `[FAULT-Fx]` |
| `gradloc/training_recipes.py` | 把模型/优化器/训练步/评估打包成"配方",注册正确版与 9 个故障版;`fit_recipe` 完整训练 |
| `gradloc/gradient_diagnostics.py` | 探针:梯度写入计数钩子、梯度摘要、参数差、优化器覆盖、前向时的 training/grad 状态、BN 统计量 |
| `gradloc/fault_localizer.py` | 按 C1→C8 顺序排查并给出证据与结论 |
| `gradloc/mlp_model.py` | 含 BatchNorm + Dropout 的 MLP(让 train/eval 差异可观测) |
| `gradloc/synthetic_dataset.py` | 固定种子的双月牙数据,70/15/15 划分,只用 train 统计量做标准化 |
| `gradloc/reproducibility.py` | 种子、确定性算法、单线程 |
| `tests/test_training_step_gradient_flow.py` | 梯度写入、梯度保留、不跨步累加、参数更新、θ'=θ−η∇L、优化器覆盖 |
| `tests/test_eval_mode_and_no_grad.py` | 评估不建图、eval 模式、无副作用、评估后切回 train |
| `tests/test_gradient_formula_vs_autograd.py` | MSE/CE 解析梯度、gradcheck 有限差分、SGD 动量公式、.grad 累加语义 |
| `tests/test_boundary_conditions.py` | size=1 批、drop_last、NaN 保护、lr=0、空 loader、梯度累加等价、可复现 |
| `tests/test_end_to_end_convergence.py` | 过拟合固定批、验证集准确率 ≥ 0.95 |
| `tests/test_fault_localizer_verdicts.py` | 定位器对每个配方的检查项与结论 |
| `tests/fault_detection_matrix.py` | 设计的"测试 × 故障"检出矩阵(strict xfail 依据) |
| `scripts/*.py` | 环境收集、基线训练、定位演示、故障/修复测试矩阵 |
| `logs/` | 以上命令的真实输出 |