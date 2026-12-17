"""定位器自身的测试:每个配方失败的检查项(C1–C8)必须与预期完全一致,且首条结论指向真实根因。"""
from __future__ import annotations

import pytest

from gradloc.fault_localizer import FaultLocalizer
from gradloc.training_recipes import RECIPES

EXPECTED_FAILED_CHECKS = {
    "correct": ([], "未发现故障"),
    "missing_zero_grad": (["C4"], "缺少 optimizer.zero_grad()"),
    "missing_backward": (["C2", "C5"], "没有执行 loss.backward()"),
    "missing_optimizer_step": (["C5"], "没有调用 optimizer.step()"),
    "zero_grad_after_backward": (["C3", "C5"], "zero_grad 位于 backward 与 step 之间"),
    "evaluate_missing_eval_mode": (["C7"], "缺少 model.eval()"),
    "train_missing_train_mode": (["C8"], "缺少 model.train()"),
    "evaluate_missing_no_grad": (["C6"], "缺少 torch.no_grad()"),
    "detached_backbone": (["C2", "C5"], ".detach()"),
    "optimizer_missing_params": (["C4", "C5"], "构造优化器时漏掉了"),
}


@pytest.mark.parametrize("name", list(RECIPES))
def test_localizer_pinpoints_root_cause(name, fixed_batch):
    report = FaultLocalizer(RECIPES[name], fixed_batch, seed=0).run()
    expected_checks, keyword = EXPECTED_FAILED_CHECKS[name]
    assert [c.check_id for c in report.failed] == expected_checks
    first = report.to_dict()["verdict"][0]
    assert keyword in first, first
