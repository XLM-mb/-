"""gradloc: 最小PyTorch训练程序 + 故障注入 + 梯度/评估模式故障定位工具。

模块:
- reproducibility.py          随机种子与确定性设置
- synthetic_dataset.py        可复现的合成数据与train/val/test划分
- mlp_model.py                含BatchNorm与Dropout的MLP(使train/eval模式差异可观测)
- correct_training_loop.py    正确的zero_grad→forward→backward→step与eval+no_grad
- injected_fault_variants.py  9个刻意注入的故障版本
- training_recipes.py         把"模型/优化器/训练步/评估"打包成可替换的配方,并提供 fit
- gradient_diagnostics.py     梯度、参数、模式、BN 统计量的观测探针
- fault_localizer.py          按顺序执行探针、输出定位证据与结论
"""
