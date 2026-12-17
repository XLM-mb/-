EXPECTED_FAILURES: dict[str, set[str]] = {
    # ---- test_training_step_gradient_flow.py ----
    "test_backward_writes_gradient_into_every_parameter": {"missing_backward", "detached_backbone"},
    "test_every_parameter_has_finite_nonzero_grad_after_step": {
        "missing_backward", "zero_grad_after_backward", "detached_backbone"},
    # optimizer_missing_params 也会失败:optimizer.zero_grad() 只清零"注册在优化器里"的参数,
    # 漏注册的 backbone 参数梯度同样跨步累加(实测发现,属于该故障的次生症状)
    "test_gradients_do_not_accumulate_across_steps": {"missing_zero_grad", "optimizer_missing_params"},
    "test_every_parameter_changes_after_one_step": {
        "missing_backward", "missing_optimizer_step", "zero_grad_after_backward",
        "detached_backbone", "optimizer_missing_params"},
    "test_sgd_update_matches_formula_for_every_parameter": {
        "missing_zero_grad", "missing_backward", "missing_optimizer_step", "zero_grad_after_backward",
        "detached_backbone", "optimizer_missing_params"},
    "test_optimizer_covers_all_trainable_parameters": {"optimizer_missing_params"},
    # ---- test_eval_mode_and_no_grad.py ----
    "test_evaluate_runs_without_autograd_graph": {"evaluate_missing_no_grad"},
    "test_evaluate_forward_runs_in_eval_mode": {"evaluate_missing_eval_mode"},
    "test_evaluate_is_deterministic_and_side_effect_free": {"evaluate_missing_eval_mode"},
    "test_training_forward_returns_to_train_mode_after_evaluation": {"train_missing_train_mode"},
    # ---- test_end_to_end_convergence.py ----
    # 端到端测试只能说明"训练坏了",不能说明坏在哪;它们负责兜底,定位靠上面的细粒度测试。
    # missing_zero_grad:梯度累加 + 动量 → 实测发散;detached/optimizer_missing:backbone 冻结在随机初始化。
    "test_overfits_single_fixed_batch": {
        "missing_zero_grad", "missing_backward", "missing_optimizer_step", "zero_grad_after_backward",
        "detached_backbone", "optimizer_missing_params"},
    "test_fit_reaches_target_validation_accuracy": {
        "missing_zero_grad", "missing_backward", "missing_optimizer_step", "zero_grad_after_backward",
        "detached_backbone", "optimizer_missing_params"},
}
