from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from gradloc.reproducibility import enable_determinism  # noqa: E402
from gradloc.synthetic_dataset import build_dataloaders, make_default_splits  # noqa: E402
from gradloc.training_recipes import CORRECT, fit_recipe  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--momentum", type=float, default=0.9)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    enable_determinism(1)
    splits = make_default_splits(seed=args.seed)
    loaders = build_dataloaders(splits, batch_size=args.batch_size, seed=args.seed)
    lines: list[str] = []

    def log(msg: str) -> None:
        print(msg)
        lines.append(msg)

    log(f"配置: {vars(args)}")
    log(f"数据划分: train={len(splits.train)} val={len(splits.val)} test={len(splits.test)} (70/15/15, 种子 {args.seed})")
    history = fit_recipe(CORRECT, loaders, epochs=args.epochs, lr=args.lr, momentum=args.momentum,
                         seed=args.seed, log=log)
    log(f"最终测试集: {history[-1]}")
    rerun = fit_recipe(CORRECT, loaders, epochs=args.epochs, lr=args.lr, momentum=args.momentum, seed=args.seed)
    log(f"同种子重跑逐项完全一致: {rerun == history}")

    logs = ROOT / "logs"
    logs.mkdir(exist_ok=True)
    (logs / "baseline_training_log.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (logs / "baseline_training_history.json").write_text(
        json.dumps({"config": vars(args), "history": history, "rerun_identical": rerun == history},
                   ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
