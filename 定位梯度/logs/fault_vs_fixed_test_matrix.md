# 故障版本 vs 修复版本 测试矩阵(实测,每个配方重复 3 次)

列: `-`=correct(修复后), F1–F9=故障版本。✗=测试失败(检出), ✓=通过。

| 测试 \ 配方 | - | F1 | F2 | F3 | F4 | F5 | F6 | F7 | F8 | F9 |
|---|---|---|---|---|---|---|---|---|---|---|
| `test_backward_writes_gradient_into_every_parameter` | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ |
| `test_evaluate_forward_runs_in_eval_mode` | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ |
| `test_evaluate_is_deterministic_and_side_effect_free` | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ |
| `test_evaluate_runs_without_autograd_graph` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ |
| `test_every_parameter_changes_after_one_step` | ✓ | ✓ | ✗ | ✗ | ✗ | ✓ | ✓ | ✓ | ✗ | ✗ |
| `test_every_parameter_has_finite_nonzero_grad_after_step` | ✓ | ✓ | ✗ | ✓ | ✗ | ✓ | ✓ | ✓ | ✗ | ✓ |
| `test_fit_reaches_target_validation_accuracy` | ✓ | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | ✓ | ✗ | ✗ |
| `test_gradients_do_not_accumulate_across_steps` | ✓ | ✗ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ |
| `test_localizer_pinpoints_root_cause` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |
| `test_optimizer_covers_all_trainable_parameters` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ |
| `test_overfits_single_fixed_batch` | ✓ | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | ✓ | ✗ | ✗ |
| `test_sgd_update_matches_formula_for_every_parameter` | ✓ | ✗ | ✗ | ✗ | ✗ | ✓ | ✓ | ✓ | ✗ | ✗ |
| `test_training_forward_returns_to_train_mode_after_evaluation` | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ | ✓ | ✓ | ✓ |

配方编号: -=correct, F1=missing_zero_grad, F2=missing_backward, F3=missing_optimizer_step, F4=zero_grad_after_backward, F5=evaluate_missing_eval_mode, F6=train_missing_train_mode, F7=evaluate_missing_no_grad, F8=detached_backbone, F9=optimizer_missing_params

- 重复运行结果完全一致(稳定性): **True**
- 与设计矩阵 tests/fault_detection_matrix.py 的不一致格数: **0** 
- 修复版本(correct)失败的测试数: **0**
- 每个故障至少被 1 个测试检出: **True**
