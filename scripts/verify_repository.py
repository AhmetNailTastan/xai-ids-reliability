"""Verify repository structure and included results; not a full experiment replay."""

from __future__ import annotations

import argparse
import ast
import importlib.metadata
import json
import platform
import re
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = ROOT / "verification_reports"


def check_source_structure() -> str:
    source_paths = [
        *ROOT.joinpath("src").rglob("*.py"),
        *ROOT.joinpath("scripts").rglob("*.py"),
        *ROOT.joinpath("notebooks").glob("*.py"),
    ]
    for path in source_paths:
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    notebooks = sorted(ROOT.joinpath("notebooks").glob("*.ipynb"))
    if len(notebooks) != 4:
        raise AssertionError(f"Expected four shared notebooks, found {len(notebooks)}")
    for path in notebooks:
        notebook = json.loads(path.read_text(encoding="utf-8"))
        if notebook.get("nbformat") != 4:
            raise AssertionError(f"Unexpected notebook format: {path.name}")
        for cell in notebook.get("cells", []):
            if cell.get("cell_type") == "code":
                if cell.get("outputs") or cell.get("execution_count") is not None:
                    raise AssertionError(f"Notebook contains saved outputs: {path.name}")
    return f"Parsed {len(source_paths)} Python files and {len(notebooks)} output-free notebooks."


def dependency_versions() -> tuple[str, bool]:
    lines = []
    mismatched = False
    for line in ROOT.joinpath("requirements.txt").read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"([A-Za-z0-9_.-]+)==([A-Za-z0-9_.+-]+)", line.strip())
        if not match:
            continue
        package, expected = match.groups()
        try:
            actual = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            actual = "NOT INSTALLED"
        if actual != expected:
            mismatched = True
        lines.append(f"{package}: expected {expected}, installed {actual}")
    return "\n".join(lines), mismatched


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true", help="Run checks needing only Python's standard library")
    args = parser.parse_args()

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output = OUTPUT_ROOT / stamp
    output.mkdir(parents=True, exist_ok=False)
    report: dict[str, object] = {
        "mode": "quick" if args.quick else "full",
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "repository_root": str(ROOT),
        "checks": [],
    }

    def save_report() -> None:
        checks = report["checks"]
        assert isinstance(checks, list)
        failures = [item["name"] for item in checks if item["status"] == "failed"]
        warnings = [item["name"] for item in checks if item["status"] == "warning"]
        report["overall"] = "failed" if failures else "warning" if warnings else "passed"
        report["finished_at"] = datetime.now().isoformat(timespec="seconds")
        (output / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        summary = [
            f"Mode: {report['mode']}",
            f"Overall: {report['overall']}",
            f"Python: {sys.version.split()[0]}",
            f"Platform: {report['platform']}",
            "",
        ]
        for item in checks:
            summary.append(f"{item['status'].upper()}: {item['name']} ({item['seconds']:.2f}s)")
            summary.append(f"  Log: {item['log']}")
        if failures:
            summary.extend(["", "Failed checks: " + ", ".join(failures)])
        if warnings:
            summary.extend(["", "Warnings: " + ", ".join(warnings)])
        (output / "report.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")

    def record(name: str, status: str, content: str, seconds: float) -> None:
        log_name = f"{len(report['checks']) + 1:02d}_{name}.log"
        (output / log_name).write_text(content, encoding="utf-8")
        report["checks"].append({"name": name, "status": status, "seconds": seconds, "log": log_name})
        save_report()
        print(f"{status.upper()}: {name} ({seconds:.2f}s)", flush=True)

    start = time.perf_counter()
    try:
        structure_message = check_source_structure()
        record("source_structure", "passed", structure_message + "\n", time.perf_counter() - start)
    except Exception as exc:
        record("source_structure", "failed", f"{type(exc).__name__}: {exc}\n", time.perf_counter() - start)

    def run(name: str, arguments: list[str]) -> bool:
        started = time.perf_counter()
        try:
            result = subprocess.run(
                [sys.executable, *arguments], cwd=ROOT, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
                timeout=1800, check=False,
            )
            message = f"Command: {sys.executable} {' '.join(arguments)}\nExit code: {result.returncode}\n\n{result.stdout}"
            success = result.returncode == 0
        except (OSError, subprocess.TimeoutExpired) as exc:
            message = f"Command: {' '.join(arguments)}\n{type(exc).__name__}: {exc}\n"
            success = False
        record(name, "passed" if success else "failed", message, time.perf_counter() - started)
        return success

    run("results", ["scripts/verify_results.py"])

    if not args.quick:
        started = time.perf_counter()
        versions, mismatched = dependency_versions()
        record("dependency_versions", "warning" if mismatched else "passed", versions + "\n", time.perf_counter() - started)
        run("pytest", ["-m", "pytest", "-q"])
        run("synthetic_smoke", ["scripts/smoke_demo.py"])
        figure_dir = output / "figures"
        if run("figure_generation", ["scripts/plot_figures.py", "--out-dir", str(figure_dir)]):
            started = time.perf_counter()
            expected = [figure_dir / f"Fig{index}.{suffix}" for index in range(1, 5) for suffix in ("png", "pdf")]
            missing = [path.name for path in expected if not path.is_file() or path.stat().st_size < 1000]
            message = "Generated files: " + ", ".join(path.name for path in expected) + "\n"
            if missing:
                message += "Missing or too small: " + ", ".join(missing) + "\n"
            record("figure_files", "failed" if missing else "passed", message, time.perf_counter() - started)

    save_report()
    print(f"Report: {output / 'report.txt'}", flush=True)
    return 1 if report["overall"] == "failed" else 2 if report["overall"] == "warning" else 0


if __name__ == "__main__":
    raise SystemExit(main())
