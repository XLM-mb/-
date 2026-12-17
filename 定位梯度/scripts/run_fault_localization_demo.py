from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gradloc.fault_localizer import FaultLocalizer  # noqa: E402
from gradloc.reproducibility import enable_determinism  # noqa: E402
from gradloc.synthetic_dataset import build_dataloaders, make_default_splits  # noqa: E402
from gradloc.training_recipes import RECIPES, fit_recipe  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    args = parser.parse_args()
    enable_determinism(1)
    splits = make_default_splits(seed=0)
    loaders = build_dataloaders(splits, batch_size=64, seed=0)
    x, y = splits.train.tensors
    batch = (x[:64].clone(), y[:64].clone())

    md = ["# 故障定位报告(FaultLocalizer C1–C8 实测输出)", ""]
    reports = []
    for recipe in RECIPES.values():
        rep = FaultLocalizer(recipe, batch, seed=0).run()
        reports.append(rep.to_dict())
        md += [f"## {recipe.fault_id} `{recipe.name}`(改动位置: {recipe.changed_component})", "",
               "| 检查 | 问题 | 结果 | 证据 |", "|---|---|---|---|"]
        for c in rep.checks:
            ev = c.evidence.replace("|", "\\|")
            if len(ev) > 220:
                ev = ev[:220] + "…"
            md.append(f"| {c.check_id} | {c.question} | **{c.status}** | {ev} |")
        verdict = [c.conclusion for c in rep.failed] or ["未发现故障"]
        md += ["", "**定位结论:** " + ";".join(verdict), f"**修复:** {recipe.fix}", ""]
        print(f"[{recipe.fault_id:>2}] {recipe.name:<28} 失败检查: {[c.check_id for c in rep.failed]} → {verdict[0]}")

    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    (logs / "fault_localization_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (logs / "fault_localization_report.json").write_text(json.dumps(reports, ensure_ascii=False, indent=2), encoding="utf-8")

    impact = [f"# 故障对完整训练的影响({args.epochs} epochs, lr=0.1, momentum=0.9, bs=64, seed=0)", "",
              "| 编号 | 配方 | 首轮 train_loss | 末轮 train_loss | 最佳 val_acc | 末轮 val_acc | test_acc |",
              "|---|---|---|---|---|---|---|"]
    impact_json = {}
    for recipe in RECIPES.values():
        h = fit_recipe(recipe, loaders, epochs=args.epochs, lr=0.1, seed=0)
        ep = [r for r in h if r["epoch"] != "final_test"]
        best = max(r["val_acc"] for r in ep)
        impact.append(f"| {recipe.fault_id} | {recipe.name} | {ep[0]['train_loss']:.4f} | {ep[-1]['train_loss']:.4f} | "
                      f"{best:.4f} | {ep[-1]['val_acc']:.4f} | {h[-1]['test_acc']:.4f} |")
        impact_json[recipe.name] = h
        print(f"训练影响 {recipe.name:<28} best_val={best:.4f} test={h[-1]['test_acc']:.4f}")
    (logs / "fault_training_impact.md").write_text("\n".join(impact) + "\n", encoding="utf-8")
    (logs / "fault_training_impact.json").write_text(json.dumps(impact_json, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
