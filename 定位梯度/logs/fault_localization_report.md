# 故障定位报告(FaultLocalizer C1–C8 实测输出)

## - `correct`(改动位置: -)

| 检查 | 问题 | 结果 | 证据 |
|---|---|---|---|
| C1 | 前向得到的loss是否有限? | **PASS** | loss=0.734153 |
| C2 | backward是否把梯度写入了每个可训练参数? | **PASS** | 梯度写入次数: {'backbone.0.weight': 1, 'backbone.1.weight': 1, 'backbone.1.bias': 1, 'backbone.4.weight': 1, 'backbone.4.bias': 1, 'head.weight': 1, 'head.bias': 1} |
| C3 | 写入的梯度是否保留到step之后? | **PASS** | 已写入但step后为空的参数数: 0/7 |
| C4 | 相同输入连续两步,梯度范数是否不变? | **PASS** | ‖g₁‖=0.595977, ‖g₂‖=0.595977, ratio=1.000000;梯度翻倍的参数: [] |
| C5 | 一次step后所有参数都改变了吗? | **PASS** | 未改变参数 0/7;不在优化器中: [] |
| C6 | 评估前向是否关闭了梯度记录? | **PASS** | 评估前向 grad_enabled=[False, False], logits.requires_grad=False |
| C7 | 评估是否在eval模式下进行且无副作用? | **PASS** | 评估前向 training=[False];两次评估结果一致=True;BN 统计量被修改=False |
| C8 | 评估之后训练是否回到train模式? | **PASS** | 评估之后训练前向training=[True, True] |

**定位结论:** 未发现故障
**修复:** 无

## F1 `missing_zero_grad`(改动位置: train_step)

| 检查 | 问题 | 结果 | 证据 |
|---|---|---|---|
| C1 | 前向得到的loss是否有限? | **PASS** | loss=0.734153 |
| C2 | backward是否把梯度写入了每个可训练参数? | **PASS** | 梯度写入次数: {'backbone.0.weight': 1, 'backbone.1.weight': 1, 'backbone.1.bias': 1, 'backbone.4.weight': 1, 'backbone.4.bias': 1, 'head.weight': 1, 'head.bias': 1} |
| C3 | 写入的梯度是否保留到step之后? | **PASS** | 已写入但step后为空的参数数: 0/7 |
| C4 | 相同输入连续两步,梯度范数是否不变? | **FAIL** | ‖g₁‖=0.595977, ‖g₂‖=1.191953, ratio=2.000000;梯度翻倍的参数: ['backbone.0.weight', 'backbone.1.bias', 'backbone.1.weight', 'backbone.4.bias', 'backbone.4.weight', 'head.bias', 'head.weight'] |
| C5 | 一次step后所有参数都改变了吗? | **PASS** | 未改变参数 0/7;不在优化器中: [] |
| C6 | 评估前向是否关闭了梯度记录? | **PASS** | 评估前向 grad_enabled=[False, False], logits.requires_grad=False |
| C7 | 评估是否在eval模式下进行且无副作用? | **PASS** | 评估前向 training=[False];两次评估结果一致=True;BN 统计量被修改=False |
| C8 | 评估之后训练是否回到train模式? | **PASS** | 评估之后训练前向training=[True, True] |

**定位结论:** 所有参数梯度跨步累加(ratio≈2.00)→ 缺少optimizer.zero_grad()
**修复:** 在forward之前调用optimizer.zero_grad(set_to_none=True)

## F2 `missing_backward`(改动位置: train_step)

| 检查 | 问题 | 结果 | 证据 |
|---|---|---|---|
| C1 | 前向得到的loss是否有限? | **PASS** | loss=0.734153 |
| C2 | backward是否把梯度写入了每个可训练参数? | **FAIL** | 梯度写入次数: {'backbone.0.weight': 0, 'backbone.1.weight': 0, 'backbone.1.bias': 0, 'backbone.4.weight': 0, 'backbone.4.bias': 0, 'head.weight': 0, 'head.bias': 0} |
| C3 | 写入的梯度是否保留到step之后? | **N/A** | 本步没有任何梯度写入(见 C2) |
| C4 | 相同输入连续两步,梯度范数是否不变? | **N/A** | 第一步没有梯度(见 C2/C3) |
| C5 | 一次step后所有参数都改变了吗? | **FAIL** | 未改变参数 7/7;不在优化器中: [] |
| C6 | 评估前向是否关闭了梯度记录? | **PASS** | 评估前向 grad_enabled=[False, False], logits.requires_grad=False |
| C7 | 评估是否在eval模式下进行且无副作用? | **PASS** | 评估前向 training=[False];两次评估结果一致=True;BN 统计量被修改=False |
| C8 | 评估之后训练是否回到train模式? | **PASS** | 评估之后训练前向training=[True, True] |

**定位结论:** 所有参数都没有收到梯度 → train_step中没有执行loss.backward();参数未更新(上游已无梯度,根因见C2/C3)
**修复:** 在optimizer.step()之前调用loss.backward()

## F3 `missing_optimizer_step`(改动位置: train_step)

| 检查 | 问题 | 结果 | 证据 |
|---|---|---|---|
| C1 | 前向得到的loss是否有限? | **PASS** | loss=0.734153 |
| C2 | backward是否把梯度写入了每个可训练参数? | **PASS** | 梯度写入次数: {'backbone.0.weight': 1, 'backbone.1.weight': 1, 'backbone.1.bias': 1, 'backbone.4.weight': 1, 'backbone.4.bias': 1, 'head.weight': 1, 'head.bias': 1} |
| C3 | 写入的梯度是否保留到step之后? | **PASS** | 已写入但step后为空的参数数: 0/7 |
| C4 | 相同输入连续两步,梯度范数是否不变? | **PASS** | ‖g₁‖=0.595977, ‖g₂‖=0.595977, ratio=1.000000;梯度翻倍的参数: [] |
| C5 | 一次step后所有参数都改变了吗? | **FAIL** | 未改变参数 7/7;不在优化器中: [];梯度存在 |
| C6 | 评估前向是否关闭了梯度记录? | **PASS** | 评估前向 grad_enabled=[False, False], logits.requires_grad=False |
| C7 | 评估是否在eval模式下进行且无副作用? | **PASS** | 评估前向 training=[False];两次评估结果一致=True;BN 统计量被修改=False |
| C8 | 评估之后训练是否回到train模式? | **PASS** | 评估之后训练前向training=[True, True] |

**定位结论:** 梯度存在但没有任何参数变化 → train_step中没有调用optimizer.step()
**修复:** backward之后调用optimizer.step()

## F4 `zero_grad_after_backward`(改动位置: train_step)

| 检查 | 问题 | 结果 | 证据 |
|---|---|---|---|
| C1 | 前向得到的loss是否有限? | **PASS** | loss=0.734153 |
| C2 | backward是否把梯度写入了每个可训练参数? | **PASS** | 梯度写入次数: {'backbone.0.weight': 1, 'backbone.1.weight': 1, 'backbone.1.bias': 1, 'backbone.4.weight': 1, 'backbone.4.bias': 1, 'head.weight': 1, 'head.bias': 1} |
| C3 | 写入的梯度是否保留到step之后? | **FAIL** | 已写入但step后为空的参数数: 7/7;例如 ['backbone.0.weight', 'backbone.1.weight'] |
| C4 | 相同输入连续两步,梯度范数是否不变? | **N/A** | 第一步没有梯度(见 C2/C3) |
| C5 | 一次step后所有参数都改变了吗? | **FAIL** | 未改变参数 7/7;不在优化器中: [] |
| C6 | 评估前向是否关闭了梯度记录? | **PASS** | 评估前向 grad_enabled=[False, False], logits.requires_grad=False |
| C7 | 评估是否在eval模式下进行且无副作用? | **PASS** | 评估前向 training=[False];两次评估结果一致=True;BN 统计量被修改=False |
| C8 | 评估之后训练是否回到train模式? | **PASS** | 评估之后训练前向training=[True, True] |

**定位结论:** 梯度在backward之后被清掉 → zero_grad位于backward与step之间;参数未更新(上游已无梯度,根因见C2/C3)
**修复:** 把zero_grad移到forward之前(backward与step之间不能有清零)

## F5 `evaluate_missing_eval_mode`(改动位置: evaluate)

| 检查 | 问题 | 结果 | 证据 |
|---|---|---|---|
| C1 | 前向得到的loss是否有限? | **PASS** | loss=0.734153 |
| C2 | backward是否把梯度写入了每个可训练参数? | **PASS** | 梯度写入次数: {'backbone.0.weight': 1, 'backbone.1.weight': 1, 'backbone.1.bias': 1, 'backbone.4.weight': 1, 'backbone.4.bias': 1, 'head.weight': 1, 'head.bias': 1} |
| C3 | 写入的梯度是否保留到step之后? | **PASS** | 已写入但step后为空的参数数: 0/7 |
| C4 | 相同输入连续两步,梯度范数是否不变? | **PASS** | ‖g₁‖=0.595977, ‖g₂‖=0.595977, ratio=1.000000;梯度翻倍的参数: [] |
| C5 | 一次step后所有参数都改变了吗? | **PASS** | 未改变参数 0/7;不在优化器中: [] |
| C6 | 评估前向是否关闭了梯度记录? | **PASS** | 评估前向 grad_enabled=[False, False], logits.requires_grad=False |
| C7 | 评估是否在eval模式下进行且无副作用? | **FAIL** | 评估前向 training=[True];两次评估结果一致=False;BN 统计量被修改=True |
| C8 | 评估之后训练是否回到train模式? | **PASS** | 评估之后训练前向training=[True, True] |

**定位结论:** 评估时Dropout/BN仍处于训练行为 → evaluate缺少model.eval()
**修复:** 评估开始时调用model.eval()

## F6 `train_missing_train_mode`(改动位置: train_one_epoch)

| 检查 | 问题 | 结果 | 证据 |
|---|---|---|---|
| C1 | 前向得到的loss是否有限? | **PASS** | loss=0.734153 |
| C2 | backward是否把梯度写入了每个可训练参数? | **PASS** | 梯度写入次数: {'backbone.0.weight': 1, 'backbone.1.weight': 1, 'backbone.1.bias': 1, 'backbone.4.weight': 1, 'backbone.4.bias': 1, 'head.weight': 1, 'head.bias': 1} |
| C3 | 写入的梯度是否保留到step之后? | **PASS** | 已写入但step后为空的参数数: 0/7 |
| C4 | 相同输入连续两步,梯度范数是否不变? | **PASS** | ‖g₁‖=0.595977, ‖g₂‖=0.595977, ratio=1.000000;梯度翻倍的参数: [] |
| C5 | 一次step后所有参数都改变了吗? | **PASS** | 未改变参数 0/7;不在优化器中: [] |
| C6 | 评估前向是否关闭了梯度记录? | **PASS** | 评估前向 grad_enabled=[False, False], logits.requires_grad=False |
| C7 | 评估是否在eval模式下进行且无副作用? | **PASS** | 评估前向 training=[False];两次评估结果一致=True;BN 统计量被修改=False |
| C8 | 评估之后训练是否回到train模式? | **FAIL** | 评估之后训练前向training=[False, False] |

**定位结论:** 评估后仍以eval模式训练 → train_one_epoch缺少model.train()
**修复:** 每个epoch开始调用model.train()

## F7 `evaluate_missing_no_grad`(改动位置: evaluate)

| 检查 | 问题 | 结果 | 证据 |
|---|---|---|---|
| C1 | 前向得到的loss是否有限? | **PASS** | loss=0.734153 |
| C2 | backward是否把梯度写入了每个可训练参数? | **PASS** | 梯度写入次数: {'backbone.0.weight': 1, 'backbone.1.weight': 1, 'backbone.1.bias': 1, 'backbone.4.weight': 1, 'backbone.4.bias': 1, 'head.weight': 1, 'head.bias': 1} |
| C3 | 写入的梯度是否保留到step之后? | **PASS** | 已写入但step后为空的参数数: 0/7 |
| C4 | 相同输入连续两步,梯度范数是否不变? | **PASS** | ‖g₁‖=0.595977, ‖g₂‖=0.595977, ratio=1.000000;梯度翻倍的参数: [] |
| C5 | 一次step后所有参数都改变了吗? | **PASS** | 未改变参数 0/7;不在优化器中: [] |
| C6 | 评估前向是否关闭了梯度记录? | **FAIL** | 评估前向 grad_enabled=[True, True], logits.requires_grad=True |
| C7 | 评估是否在eval模式下进行且无副作用? | **PASS** | 评估前向 training=[False];两次评估结果一致=True;BN 统计量被修改=False |
| C8 | 评估之后训练是否回到train模式? | **PASS** | 评估之后训练前向training=[True, True] |

**定位结论:** 评估时仍在构建计算图 → evaluate缺少torch.no_grad()
**修复:** 评估循环包在with torch.no_grad(): 中

## F8 `detached_backbone`(改动位置: model.forward)

| 检查 | 问题 | 结果 | 证据 |
|---|---|---|---|
| C1 | 前向得到的loss是否有限? | **PASS** | loss=0.734153 |
| C2 | backward是否把梯度写入了每个可训练参数? | **FAIL** | 梯度写入次数: {'backbone.0.weight': 0, 'backbone.1.weight': 0, 'backbone.1.bias': 0, 'backbone.4.weight': 0, 'backbone.4.bias': 0, 'head.weight': 1, 'head.bias': 1};未收到梯度: ['backbone.0.weight', 'backbone.1.weight', 'backbone.1… |
| C3 | 写入的梯度是否保留到step之后? | **PASS** | 已写入但step后为空的参数数: 0/2 |
| C4 | 相同输入连续两步,梯度范数是否不变? | **PASS** | ‖g₁‖=0.412844, ‖g₂‖=0.412844, ratio=1.000000;梯度翻倍的参数: [] |
| C5 | 一次step后所有参数都改变了吗? | **FAIL** | 未改变参数 5/7;不在优化器中: [] |
| C6 | 评估前向是否关闭了梯度记录? | **PASS** | 评估前向 grad_enabled=[False, False], logits.requires_grad=False |
| C7 | 评估是否在eval模式下进行且无副作用? | **PASS** | 评估前向 training=[False];两次评估结果一致=True;BN 统计量被修改=False |
| C8 | 评估之后训练是否回到train模式? | **PASS** | 评估之后训练前向training=[True, True] |

**定位结论:** ['head'] 收到梯度而 ['backbone.0', 'backbone.1', 'backbone.4'] 没有 → 计算图在后者的输出与前者的输入之间断开(前向中存在.detach() / torch.no_grad() / 非可导操作);参数未更新(上游已无梯度,根因见C2/C3)
**修复:** 删除前向中的.detach()

## F9 `optimizer_missing_params`(改动位置: build_optimizer)

| 检查 | 问题 | 结果 | 证据 |
|---|---|---|---|
| C1 | 前向得到的loss是否有限? | **PASS** | loss=0.734153 |
| C2 | backward是否把梯度写入了每个可训练参数? | **PASS** | 梯度写入次数: {'backbone.0.weight': 1, 'backbone.1.weight': 1, 'backbone.1.bias': 1, 'backbone.4.weight': 1, 'backbone.4.bias': 1, 'head.weight': 1, 'head.bias': 1} |
| C3 | 写入的梯度是否保留到step之后? | **PASS** | 已写入但step后为空的参数数: 0/7 |
| C4 | 相同输入连续两步,梯度范数是否不变? | **FAIL** | ‖g₁‖=0.595977, ‖g₂‖=0.953642, ratio=1.600133;梯度翻倍的参数: ['backbone.0.weight', 'backbone.1.bias', 'backbone.1.weight', 'backbone.4.bias', 'backbone.4.weight'] |
| C5 | 一次step后所有参数都改变了吗? | **FAIL** | 未改变参数 5/7;不在优化器中: ['backbone.0.weight', 'backbone.1.weight', 'backbone.1.bias', 'backbone.4.weight', 'backbone.4.bias'] |
| C6 | 评估前向是否关闭了梯度记录? | **PASS** | 评估前向 grad_enabled=[False, False], logits.requires_grad=False |
| C7 | 评估是否在eval模式下进行且无副作用? | **PASS** | 评估前向 training=[False];两次评估结果一致=True;BN 统计量被修改=False |
| C8 | 评估之后训练是否回到train模式? | **PASS** | 评估之后训练前向training=[True, True] |

**定位结论:** 只有未注册到优化器的参数在累加(optimizer.zero_grad清不到它们)→ 构造优化器时漏掉了这些参数;这些参数有梯度但未注册到优化器 → 构造优化器时漏掉了参数
**修复:** 用model.parameters()构造优化器

