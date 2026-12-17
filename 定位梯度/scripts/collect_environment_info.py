from __future__ import annotations

import platform
import sys
from datetime import datetime
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402

from gradloc.reproducibility import DEFAULT_SEED, enable_determinism  # noqa: E402
from gradloc.synthetic_dataset import DATASET_VERSION  # noqa: E402


def main() -> None:
    enable_determinism(1)
    lines = [
        f"生成时间: {datetime.now().isoformat(timespec='seconds')}",
        f"操作系统: {platform.platform()}",
        f"CPU: {platform.processor()} (逻辑核数 {__import__('os').cpu_count()})",
        f"Python: {sys.version.split()[0]} ({platform.python_implementation()})",
        f"PyTorch: {torch.__version__}  CUDA 可用: {torch.cuda.is_available()}  (本实验仅用 CPU, float32)",
        f"torch 线程数: {torch.get_num_threads()}  确定性算法: {torch.are_deterministic_algorithms_enabled()}",
    ]
    for pkg in ("numpy", "pytest"):
        try:
            lines.append(f"{pkg}: {metadata.version(pkg)}")
        except metadata.PackageNotFoundError:
            lines.append(f"{pkg}: 未安装")
    lines += [f"数据集版本: {DATASET_VERSION}", f"默认种子: 数据/模型/批顺序 = 0;reproducibility.DEFAULT_SEED = {DEFAULT_SEED}"]
    out = ROOT / "logs" / "environment_info.txt"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
