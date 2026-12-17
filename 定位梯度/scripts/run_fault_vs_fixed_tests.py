from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from fault_detection_matrix import EXPECTED_FAILURES  # noqa: E402
from gradloc.training_recipes import RECIPES  # noqa: E402


def run_pytest(recipe: str) -> tuple[dict[str, str], str]:
    with tempfile.TemporaryDirectory() as tmp:
        xml_path = Path(tmp) / "r.xml"
        env = {**os.environ, "GRADLOC_RECIPE": recipe, "PYTHONIOENCODING": "utf-8"}
        proc = subprocess.run([sys.executable, "-m", "pytest", "-q", f"--junitxml={xml_path}"],
                              cwd=ROOT, env=env, capture_output=True, text=True, encoding="utf-8")
        results = {}
        for case in ET.parse(xml_path).getroot().iter("testcase"):
            if "[" not in case.get("name"):
                continue  # 只统计依赖配方的测试;公式/边界测试与配方无关
            name = re.sub(r"\[.*\]$", "", case.get("name"))
            failed = case.find("failure") is not None or case.find("error") is not None
            results[name] = "FAIL" if failed else "PASS"
    return results, proc.stdout + proc.stderr


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    out_dir = ROOT / "logs" / "pytest_single_recipe"
    out_dir.mkdir(parents=True, exist_ok=True)

    observed: dict[str, dict[str, str]] = {}
    stable = True
    for name in RECIPES:
        runs = []
        for i in range(args.repeats):
            res, text = run_pytest(name)
            runs.append(res)
            if i == 0:
                (out_dir / f"{name}.txt").write_text(text, encoding="utf-8")
        if any(r != runs[0] for r in runs[1:]):
            stable = False
        observed[name] = runs[0]
        print(f"{name:<28} FAIL={sum(v == 'FAIL' for v in runs[0].values())} "
              f"PASS={sum(v == 'PASS' for v in runs[0].values())} 重复{args.repeats}次一致={all(r == runs[0] for r in runs)}")

    tests = sorted({t for r in observed.values() for t in r})
    mismatches = []
    header = "| 测试 \\ 配方 | " + " | ".join(f"{RECIPES[n].fault_id}" for n in RECIPES) + " |"
    md = [f"# 故障版本 vs 修复版本 测试矩阵(实测,每个配方重复 {args.repeats} 次)", "",
          "列: `-`=correct(修复后), F1–F9=故障版本。✗=测试失败(检出), ✓=通过。", "",
          header, "|" + "---|" * (len(RECIPES) + 1)]
    for t in tests:
        cells = []
        for n in RECIPES:
            obs = observed[n].get(t, "PASS")
            exp = "FAIL" if n in EXPECTED_FAILURES.get(t, set()) else "PASS"
            if obs != exp:
                mismatches.append((t, n, exp, obs))
            cells.append("✗" if obs == "FAIL" else "✓")
        md.append(f"| `{t}` | " + " | ".join(cells) + " |")
    md += ["", "配方编号: " + ", ".join(f"{r.fault_id}={n}" for n, r in RECIPES.items()), "",
           f"- 重复运行结果完全一致(稳定性): **{stable}**",
           f"- 与设计矩阵 tests/fault_detection_matrix.py 的不一致格数: **{len(mismatches)}** {mismatches or ''}",
           f"- 修复版本(correct)失败的测试数: **{sum(v == 'FAIL' for v in observed['correct'].values())}**",
           "- 每个故障至少被 1 个测试检出: **"
           + str(all(any(v == 'FAIL' for v in observed[n].values()) for n in RECIPES if n != 'correct')) + "**"]
    (ROOT / "logs" / "fault_vs_fixed_test_matrix.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (ROOT / "logs" / "fault_vs_fixed_test_matrix.json").write_text(
        json.dumps({"observed": observed, "stable": stable, "mismatches": mismatches}, ensure_ascii=False, indent=2),
        encoding="utf-8")
    print("\n".join(md[-4:]))
    if mismatches or not stable:
        sys.exit(1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
