"""故障定位器:按"数据 → 前向 → 反向 → 梯度保留 → 梯度新鲜度 → 参数更新 → 评估 → 模式恢复"
的固定顺序执行探针。每个检查都在新建的模型上独立运行,避免一个故障掩盖另一个。
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .gradient_diagnostics import (
    batchnorm_running_stats,
    count_gradient_accumulations,
    gradient_summary,
    parameter_changes,
    params_missing_from_optimizer,
    record_forward_context,
    snapshot_parameters,
    stats_equal,
    total_grad_norm,
)
from .training_recipes import TrainingRecipe

PASS, FAIL, NA = "PASS", "FAIL", "N/A"


@dataclass
class CheckResult:
    check_id: str
    question: str
    status: str
    evidence: str
    conclusion: str = ""


@dataclass
class LocalizationReport:
    recipe: str
    fault_id: str
    checks: list[CheckResult] = field(default_factory=list)

    @property
    def failed(self) -> list[CheckResult]:
        return [c for c in self.checks if c.status == FAIL]

    def to_dict(self) -> dict:
        return {"recipe": self.recipe, "fault_id": self.fault_id, "checks": [asdict(c) for c in self.checks],
                "verdict": [c.conclusion for c in self.failed] or ["未发现故障"]}


class FaultLocalizer:
    def __init__(self, recipe: TrainingRecipe, batch: tuple[torch.Tensor, torch.Tensor], seed: int = 0):
        self.recipe = recipe
        self.batch = batch
        self.seed = seed
        self.loss_fn = nn.CrossEntropyLoss()

    # ---- helpers ----
    def _fresh(self, lr: float = 0.1):
        model = self.recipe.build_model(seed=self.seed)
        model.train()
        opt = self.recipe.build_optimizer(model, lr=lr, momentum=0.0)
        return model, opt

    def _step(self, model, opt) -> float:
        torch.manual_seed(self.seed)  # 固定Dropout掩码,保证两次step输入完全一致
        return self.recipe.train_step(model, self.batch, self.loss_fn, opt)

    def _loader(self, n_batches: int = 2) -> DataLoader:
        x, y = self.batch
        return DataLoader(TensorDataset(x, y), batch_size=max(2, len(y) // n_batches), shuffle=False, drop_last=True)

    # ---- checks ----
    def check_forward_loss_finite(self) -> CheckResult:
        model, _ = self._fresh()
        with torch.no_grad():
            loss = self.loss_fn(model(self.batch[0]), self.batch[1])
        ok = bool(torch.isfinite(loss))
        return CheckResult("C1", "前向得到的loss是否有限?", PASS if ok else FAIL, f"loss={loss.item():.6f}",
                           "" if ok else "数据或前向计算产生NaN/Inf")

    def check_backward_reaches_all_params(self) -> CheckResult:
        model, opt = self._fresh()
        with count_gradient_accumulations(model) as counter:
            self._step(model, opt)
        names = [n for n, p in model.named_parameters() if p.requires_grad]
        missing = [n for n in names if counter[n] == 0]
        ev = f"梯度写入次数: {dict((n, counter[n]) for n in names)}"
        if not missing:
            return CheckResult("C2", "backward是否把梯度写入了每个可训练参数?", PASS, ev)
        if len(missing) == len(names):
            return CheckResult("C2", "backward是否把梯度写入了每个可训练参数?", FAIL, ev,
                               "所有参数都没有收到梯度 → train_step中没有执行loss.backward()")
        missing_mods = sorted({n.rsplit(".", 1)[0] for n in missing})
        reached_mods = sorted({n.rsplit(".", 1)[0] for n in names if n not in missing})
        return CheckResult("C2", "backward是否把梯度写入了每个可训练参数?", FAIL,
                           ev + f";未收到梯度: {missing}",
                           f"{reached_mods} 收到梯度而 {missing_mods} 没有 → 计算图在后者的输出与前者的输入之间断开"
                           "(前向中存在.detach() / torch.no_grad() / 非可导操作)")

    def check_grads_survive_until_step(self) -> CheckResult:
        model, opt = self._fresh()
        with count_gradient_accumulations(model) as counter:
            self._step(model, opt)
        summary = gradient_summary(model)
        lost = [n for n, info in summary.items() if counter[n] > 0 and (info.is_none or info.norm == 0.0)]
        if not any(counter.values()):
            return CheckResult("C3", "写入的梯度是否保留到step之后?", NA, "本步没有任何梯度写入(见 C2)")
        ev = f"已写入但step后为空的参数数: {len(lost)}/{sum(1 for n in summary if counter[n] > 0)}"
        if lost:
            return CheckResult("C3", "写入的梯度是否保留到step之后?", FAIL, ev + f";例如 {lost[:2]}",
                               "梯度在backward之后被清掉 → zero_grad位于backward与step之间")
        return CheckResult("C3", "写入的梯度是否保留到step之后?", PASS, ev)

    def check_grads_fresh_each_step(self) -> CheckResult:
        model, opt = self._fresh(lr=0.0)  # lr=0:参数不动,两步的"真实梯度"完全相同
        self._step(model, opt)
        g1 = total_grad_norm(model)
        per1 = {n: p.grad.norm().item() for n, p in model.named_parameters() if p.grad is not None}
        self._step(model, opt)
        g2 = total_grad_norm(model)
        per2 = {n: p.grad.norm().item() for n, p in model.named_parameters() if p.grad is not None}
        if g1 == 0.0:
            return CheckResult("C4", "相同输入连续两步,梯度范数是否不变?", NA, "第一步没有梯度(见 C2/C3)")
        ratio = g2 / g1
        accumulating = sorted(n for n in per1 if per1[n] > 0 and abs(per2[n] / per1[n] - 1.0) > 1e-4)
        ev = f"‖g₁‖={g1:.6f}, ‖g₂‖={g2:.6f}, ratio={ratio:.6f};梯度翻倍的参数: {accumulating}"
        if not accumulating:
            return CheckResult("C4", "相同输入连续两步,梯度范数是否不变?", PASS, ev)
        not_in_opt = set(params_missing_from_optimizer(model, opt))
        if set(accumulating) <= not_in_opt:
            # optimizer.zero_grad()只清零注册在优化器里的参数:只有"漏注册"的参数在累加
            return CheckResult("C4", "相同输入连续两步,梯度范数是否不变?", FAIL, ev,
                               "只有未注册到优化器的参数在累加(optimizer.zero_grad清不到它们)"
                               "→ 构造优化器时漏掉了这些参数")
        return CheckResult("C4", "相同输入连续两步,梯度范数是否不变?", FAIL, ev,
                           f"所有参数梯度跨步累加(ratio≈{ratio:.2f})→ 缺少optimizer.zero_grad()")

    def check_all_params_updated(self) -> CheckResult:
        model, opt = self._fresh(lr=0.1)
        before = snapshot_parameters(model)
        self._step(model, opt)
        deltas = parameter_changes(before, model)
        unchanged = [n for n, d in deltas.items() if d == 0.0]
        not_in_opt = params_missing_from_optimizer(model, opt)
        has_grad = [n for n, info in gradient_summary(model).items() if not info.is_none and info.norm > 0]
        ev = f"未改变参数 {len(unchanged)}/{len(deltas)};不在优化器中: {not_in_opt}"
        if not unchanged:
            return CheckResult("C5", "一次step后所有参数都改变了吗?", PASS, ev)
        if any(n in not_in_opt and n in has_grad for n in unchanged):
            return CheckResult("C5", "一次step后所有参数都改变了吗?", FAIL, ev,
                               "这些参数有梯度但未注册到优化器 → 构造优化器时漏掉了参数")
        if len(unchanged) == len(deltas) and has_grad:
            return CheckResult("C5", "一次step后所有参数都改变了吗?", FAIL, ev + ";梯度存在",
                               "梯度存在但没有任何参数变化 → train_step中没有调用optimizer.step()")
        return CheckResult("C5", "一次step后所有参数都改变了吗?", FAIL, ev,
                           "参数未更新(上游已无梯度,根因见C2/C3)")

    def _trained_model(self):
        model, opt = self._fresh()
        for _ in range(3):
            self._step(model, opt)
        return model

    def check_eval_without_grad(self) -> CheckResult:
        model = self._trained_model()
        with record_forward_context(model) as recs:
            result = self.recipe.evaluate(model, self._loader(), self.loss_fn)
        grad_on = any(r.grad_enabled for r in recs)
        ev = f"评估前向 grad_enabled={[r.grad_enabled for r in recs]}, logits.requires_grad={result.logits.requires_grad}"
        if grad_on or result.logits.requires_grad:
            return CheckResult("C6", "评估前向是否关闭了梯度记录?", FAIL, ev,
                               "评估时仍在构建计算图 → evaluate缺少torch.no_grad()")
        return CheckResult("C6", "评估前向是否关闭了梯度记录?", PASS, ev)

    def check_eval_mode_and_side_effects(self) -> CheckResult:
        model = self._trained_model()
        bn_before = batchnorm_running_stats(model)
        with record_forward_context(model) as recs:
            r1 = self.recipe.evaluate(model, self._loader(), self.loss_fn)
            r2 = self.recipe.evaluate(model, self._loader(), self.loss_fn)
        bn_changed = not stats_equal(bn_before, batchnorm_running_stats(model))
        training_flags = sorted({r.training for r in recs})
        same = torch.equal(r1.logits.detach(), r2.logits.detach())
        ev = f"评估前向 training={training_flags};两次评估结果一致={same};BN 统计量被修改={bn_changed}"
        if True in training_flags or bn_changed or not same:
            return CheckResult("C7", "评估是否在eval模式下进行且无副作用?", FAIL, ev,
                               "评估时Dropout/BN仍处于训练行为 → evaluate缺少model.eval()")
        return CheckResult("C7", "评估是否在eval模式下进行且无副作用?", PASS, ev)

    def check_train_mode_after_eval(self) -> CheckResult:
        model, opt = self._fresh()
        self.recipe.evaluate(model, self._loader(), self.loss_fn)
        with record_forward_context(model) as recs:
            self.recipe.train_one_epoch(model, self._loader(), self.loss_fn, opt, step_fn=self.recipe.train_step)
        flags = [r.training for r in recs]
        ev = f"评估之后训练前向training={flags}"
        if not all(flags):
            return CheckResult("C8", "评估之后训练是否回到train模式?", FAIL, ev,
                               "评估后仍以eval模式训练 → train_one_epoch缺少model.train()")
        return CheckResult("C8", "评估之后训练是否回到train模式?", PASS, ev)

    def run(self) -> LocalizationReport:
        report = LocalizationReport(self.recipe.name, self.recipe.fault_id)
        for check in (self.check_forward_loss_finite, self.check_backward_reaches_all_params,
                      self.check_grads_survive_until_step, self.check_grads_fresh_each_step,
                      self.check_all_params_updated, self.check_eval_without_grad,
                      self.check_eval_mode_and_side_effects, self.check_train_mode_after_eval):
            report.checks.append(check())
        return report
