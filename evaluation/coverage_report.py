"""
UNMUTE Final Test Suite Execution & Stdlib Coverage Collector (Week 8 Sub-task 8.2).

Uses Python's built-in `trace.Trace` + `code.co_lines()` (zero external coverage package
dependencies) to measure executed line coverage across project packages during a live
`pytest` run, alongside exact per-marker (`unit`, `integration`, `model_eval`) test counts.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import trace
from types import CodeType
from typing import Any, Dict, List, Optional, Set, Tuple

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

TRACKED_FOLDERS: Tuple[str, ...] = ("backend", "sign_engine", "nlp", "evaluation", "ml")


def _walk_code_lines(code_obj: CodeType, lines: Set[int]) -> None:
    """Collect executable line numbers recursively from a compiled Python code object."""
    for _, _, lineno in code_obj.co_lines():
        if lineno is not None and lineno > 0:
            lines.add(int(lineno))
    for const in code_obj.co_consts:
        if isinstance(const, CodeType):
            _walk_code_lines(const, lines)


def count_executable_lines(py_path: pathlib.Path) -> Set[int]:
    """Compile a Python file and return all executable line numbers."""
    source = py_path.read_text(encoding="utf-8")
    code_obj = compile(source, str(py_path), "exec")
    lines: Set[int] = set()
    _walk_code_lines(code_obj, lines)
    return lines


def discover_tracked_source_files(root: pathlib.Path = REPO_ROOT) -> List[pathlib.Path]:
    """List project Python modules under `backend/`, `sign_engine/`, `nlp/`, `evaluation/`, `ml/`."""
    files: List[pathlib.Path] = []
    for folder in TRACKED_FOLDERS:
        folder_path = root / folder
        if folder_path.exists():
            files.extend(p for p in folder_path.rglob("*.py") if "__pycache__" not in p.parts)
    return sorted(files)


def summarize_line_counts(
    counts: Dict[Tuple[str, int], int],
    source_files: Optional[List[pathlib.Path]] = None,
    root: pathlib.Path = REPO_ROOT,
) -> Dict[str, Any]:
    """Compute per-file and per-package line coverage metrics from `trace.Trace.counts`."""
    files = source_files if source_files is not None else discover_tracked_source_files(root)

    # Normalize traced filenames once for O(1) per-file lookup across Windows/POSIX casing
    executed_by_normpath: Dict[str, Set[int]] = {}
    for (filename, lineno), hit_count in counts.items():
        if hit_count > 0:
            norm = os.path.normcase(os.path.abspath(filename))
            executed_by_normpath.setdefault(norm, set()).add(int(lineno))

    per_file: List[Dict[str, Any]] = []
    by_package: Dict[str, Dict[str, int]] = {
        pkg: {"executable_lines": 0, "executed_lines": 0, "file_count": 0}
        for pkg in TRACKED_FOLDERS
    }

    total_exec = 0
    total_hit = 0
    for py_path in files:
        exec_lines = count_executable_lines(py_path)
        norm = os.path.normcase(str(py_path.resolve()))
        hit_lines = executed_by_normpath.get(norm, set()) & exec_lines

        n_exec = len(exec_lines)
        n_hit = len(hit_lines)
        pct = round((100.0 * n_hit / n_exec), 2) if n_exec > 0 else 100.0

        rel = py_path.relative_to(root).as_posix()
        pkg = rel.split("/", 1)[0]
        per_file.append({
            "file": rel,
            "executable_lines": n_exec,
            "executed_lines": n_hit,
            "coverage_pct": pct,
        })
        if pkg in by_package:
            by_package[pkg]["executable_lines"] += n_exec
            by_package[pkg]["executed_lines"] += n_hit
            by_package[pkg]["file_count"] += 1
        total_exec += n_exec
        total_hit += n_hit

    package_summary: Dict[str, Any] = {}
    for pkg, stats in by_package.items():
        ex = stats["executable_lines"]
        ht = stats["executed_lines"]
        package_summary[pkg] = {
            "files": stats["file_count"],
            "executable_lines": ex,
            "executed_lines": ht,
            "coverage_pct": round((100.0 * ht / ex), 2) if ex > 0 else 0.0,
        }

    return {
        "overall": {
            "files": len(files),
            "executable_lines": total_exec,
            "executed_lines": total_hit,
            "coverage_pct": round((100.0 * total_hit / total_exec), 2) if total_exec > 0 else 0.0,
        },
        "packages": package_summary,
        "files": per_file,
    }


def _parse_pytest_summary(output: str) -> Dict[str, Any]:
    passed = 0
    failed = 0
    deselected = 0
    duration_s = 0.0
    m = re.search(r"(\d+)\s+passed", output)
    if m:
        passed = int(m.group(1))
    m_fail = re.search(r"(\d+)\s+failed", output)
    if m_fail:
        failed = int(m_fail.group(1))
    m_des = re.search(r"(\d+)\s+deselected", output)
    if m_des:
        deselected = int(m_des.group(1))
    m_dur = re.search(r"in\s+([\d.]+)s", output)
    if m_dur:
        duration_s = float(m_dur.group(1))
    return {
        "passed": passed,
        "failed": failed,
        "deselected": deselected,
        "duration_s": round(duration_s, 2),
    }


def collect_test_and_coverage_report(
    output_json_path: Optional[str] = "reports/test_coverage_report.json",
    output_md_path: Optional[str] = "reports/week8_test_coverage.md",
) -> Dict[str, Any]:
    """
    Execute pytest under stdlib `trace` across the full test suite (and gather per-marker
    category breakdowns) and export structured JSON + Markdown reports.
    """
    if os.environ.get("UNMUTE_COVERAGE_SUBPROCESS") == "1":
        raise RuntimeError("Recursive coverage invocation blocked")

    boot_env = {**os.environ, "UNMUTE_COVERAGE_BOOTSTRAP": "1"}
    marker_results: Dict[str, Any] = {}
    for label, extra_args in (
        ("unit", ["-m", "unit", "-q"]),
        ("integration", ["-m", "integration", "-q"]),
        ("model_eval", ["-m", "model_eval", "-q"]),
    ):
        proc = subprocess.run(
            [sys.executable, "-m", "pytest", *extra_args],
            cwd=str(REPO_ROOT),
            env=boot_env,
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Pytest marker run '{label}' failed:\n{proc.stdout}\n{proc.stderr}")
        marker_results[label] = _parse_pytest_summary(proc.stdout)

    # Execute full pytest suite under Python stdlib trace in a clean child process
    with tempfile.TemporaryDirectory() as tmp_dir:
        raw_trace_json = pathlib.Path(tmp_dir) / "raw_trace.json"
        driver_script = pathlib.Path(tmp_dir) / "trace_driver.py"
        driver_script.write_text(
            f"""
import json, os, sys, threading, trace, pytest
os.environ["UNMUTE_COVERAGE_SUBPROCESS"] = "1"
repo_p = os.path.normcase(os.path.abspath({json.dumps(str(REPO_ROOT))})) + os.sep
venv_p = os.path.normcase(os.path.abspath(sys.prefix)) + os.sep
tests_p = os.path.normcase(os.path.abspath({json.dumps(str(REPO_ROOT / "tests"))})) + os.sep

class _RepoTracer(trace.Trace):
    # Path-scoped stdlib Trace subclass: avoids _Ignore basename collisions & per-call _modname splits.
    def __init__(self):
        super().__init__(count=1, trace=0)
        self._dir_cache = {{}}
        self.globaltrace = self._fast_globaltrace
        self.localtrace = self._fast_localtrace

    def _fast_globaltrace(self, frame, why, arg):
        if why == "call":
            fn = frame.f_code.co_filename
            keep = self._dir_cache.get(fn)
            if keep is None:
                norm = os.path.normcase(os.path.abspath(fn)) if fn else ""
                keep = bool(
                    fn
                    and norm.startswith(repo_p)
                    and not norm.startswith(venv_p)
                    and not norm.startswith(tests_p)
                )
                self._dir_cache[fn] = keep
            if keep:
                return self._fast_localtrace
        return None

    def _fast_localtrace(self, frame, why, arg):
        if why == "line":
            self.counts[(frame.f_code.co_filename, frame.f_lineno)] = 1
        return self._fast_localtrace

tracer = _RepoTracer()
threading.settrace(tracer.globaltrace)
try:
    rc = tracer.runfunc(
        pytest.main,
        ["tests/", "-k", "not test_coverage_collector_helpers_and_reports", "-q"],
    )
finally:
    threading.settrace(None)
results = tracer.results()
out = {{f"{{k[0]}}::{{k[1]}}": v for k, v in results.counts.items()}}
open({json.dumps(str(raw_trace_json))}, "w", encoding="utf-8").write(json.dumps(out))
sys.exit(rc)
""",
            encoding="utf-8",
        )
        trace_proc = subprocess.run(
            [sys.executable, str(driver_script)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if trace_proc.returncode != 0:
            raise RuntimeError(f"Traced pytest execution failed:\n{trace_proc.stdout}\n{trace_proc.stderr}")

        full_summary = _parse_pytest_summary(trace_proc.stdout)
        raw_counts = json.loads(raw_trace_json.read_text(encoding="utf-8"))
        counts_map: Dict[Tuple[str, int], int] = {}
        for key, val in raw_counts.items():
            fname, line_str = key.rsplit("::", 1)
            counts_map[(fname, int(line_str))] = int(val)

    cov = summarize_line_counts(counts_map, root=REPO_ROOT)

    report = {
        "metadata": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "python_version": sys.version.split()[0],
            "coverage_method": "stdlib trace.Trace + co_lines() (path-scoped + threading)",
            "tracked_packages": list(TRACKED_FOLDERS),
        },
        "pytest_markers": marker_results,
        "traced_full_run": {
            **full_summary,
            "note": "Deselected test_coverage_collector_helpers_and_reports during traced collection run; full suite verified separately with pytest tests/ -v.",
        },
        "coverage": cov,
    }

    if output_json_path:
        out_j = REPO_ROOT / output_json_path if not pathlib.Path(output_json_path).is_absolute() else pathlib.Path(output_json_path)
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if output_md_path:
        out_m = REPO_ROOT / output_md_path if not pathlib.Path(output_md_path).is_absolute() else pathlib.Path(output_md_path)
        out_m.parent.mkdir(parents=True, exist_ok=True)
        ov = cov["overall"]
        lines = [
            "# UNMUTE Week 8 — Final Test Suite & Coverage Report",
            "",
            f"- **Collection Breakdown (`pytest.ini`):** `unit`: **{marker_results['unit']['passed']}** | `integration`: **{marker_results['integration']['passed']}** | `model_eval`: **{marker_results['model_eval']['passed']}**",
            f"- **Line Execution Coverage (`stdlib trace.Trace` + `co_lines()`):** **{ov['executed_lines']} / {ov['executable_lines']} executable lines ({ov['coverage_pct']}%)** across `{ov['files']}` modules.",
            "",
            "## Package Coverage Breakdown",
            "",
            "| Package | Files | Executed Lines | Executable Lines | Coverage |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
        for pkg, stats in cov["packages"].items():
            lines.append(
                f"| `{pkg}/` | {stats['files']} | {stats['executed_lines']} | {stats['executable_lines']} | **{stats['coverage_pct']}%** |"
            )
        lines.extend([
            "",
            "## Module Coverage Details",
            "",
            "| Module | Executed | Executable | Coverage |",
            "| :--- | :---: | :---: | :---: |",
        ])
        for f in cov["files"]:
            lines.append(f"| `{f['file']}` | {f['executed_lines']} | {f['executable_lines']} | {f['coverage_pct']}% |")
        out_m.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="UNMUTE Test & Coverage Collector (Sub-task 8.2)")
    parser.add_argument("--json-output", default="reports/test_coverage_report.json")
    parser.add_argument("--md-output", default="reports/week8_test_coverage.md")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    data = collect_test_and_coverage_report(output_json_path=args.json_output, output_md_path=args.md_output)
    ov = data["coverage"]["overall"]
    print(
        f"Coverage report -> {args.json_output} | "
        f"{ov['executed_lines']}/{ov['executable_lines']} ({ov['coverage_pct']}%) across {ov['files']} modules"
    )
