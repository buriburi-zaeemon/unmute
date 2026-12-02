"""
Integration Tests for Week 8 Sub-tasks 8.1 & 8.2 — Release Validation & Coverage Collector.
"""

import json
import os
import pathlib
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@pytest.mark.integration
def test_release_validation_port_8505_all_flows(tmp_path):
    from evaluation.release_validation import run_release_validation

    out_path = tmp_path / "release_val.json"
    report = run_release_validation(port=8505, output_path=str(out_path))
    assert out_path.exists()

    parsed = json.loads(out_path.read_text(encoding="utf-8"))
    assert parsed["all_passed"] is True
    for check_key in (
        "launchers_and_port_8505",
        "frontend_assets_and_ui_hooks",
        "status_and_dictionary",
        "rest_inference_and_nlp",
        "websocket_live_stream",
        "video_upload_and_subtitles",
        "custom_gesture_crud",
    ):
        assert parsed["checks"][check_key]["passed"] is True

    checked = REPO_ROOT / "reports" / "release_validation_report.json"
    assert checked.exists()
    checked_data = json.loads(checked.read_text(encoding="utf-8"))
    assert checked_data["all_passed"] is True


@pytest.mark.unit
def test_coverage_collector_helpers_and_reports():
    from evaluation.coverage_report import (
        count_executable_lines,
        discover_tracked_source_files,
        summarize_line_counts,
    )

    files = discover_tracked_source_files(REPO_ROOT)
    assert len(files) >= 20
    norm_lines = count_executable_lines(REPO_ROOT / "nlp" / "token_normalizer.py")
    assert len(norm_lines) >= 15

    # Synthetic count trace verification (no recursive pytest spawn inside test)
    sample_target = REPO_ROOT / "nlp" / "vocabulary.py"
    target_lines = sorted(count_executable_lines(sample_target))
    synthetic_counts = {(str(sample_target), ln): 1 for ln in target_lines}
    summary = summarize_line_counts(synthetic_counts, source_files=[sample_target], root=REPO_ROOT)
    assert summary["overall"]["executed_lines"] == len(target_lines)
    assert summary["overall"]["coverage_pct"] == 100.0

    # Verify generated Sub-task 8.2 artifacts (skipped only during bootstrap generation pass)
    assert os.environ.get("UNMUTE_COVERAGE_SUBPROCESS") != "1"
    if os.environ.get("UNMUTE_COVERAGE_BOOTSTRAP") != "1":
        cov_json = REPO_ROOT / "reports" / "test_coverage_report.json"
        cov_md = REPO_ROOT / "reports" / "week8_test_coverage.md"
        assert cov_json.exists() and cov_md.exists()
        cov_data = json.loads(cov_json.read_text(encoding="utf-8"))
        assert cov_data["coverage"]["overall"]["coverage_pct"] > 50.0
        for marker in ("unit", "integration", "model_eval"):
            assert cov_data["pytest_markers"][marker]["failed"] == 0
            assert cov_data["pytest_markers"][marker]["passed"] > 0


@pytest.mark.unit
def test_week8_final_evaluation_and_runbook_docs():
    final_eval = REPO_ROOT / "reports" / "final_evaluation_report.md"
    runbook = REPO_ROOT / "reports" / "operational_runbook.md"
    readme = REPO_ROOT / "README.md"

    assert final_eval.exists() and runbook.exists() and readme.exists()

    eval_txt = final_eval.read_text(encoding="utf-8")
    for required in ("8505", "Implemented and tested", "Implemented but not fully evaluated", "Planned but incomplete", "system_metrics_report.json", "semantic_fidelity_report.json", "release_validation_report.json"):
        assert required in eval_txt

    runbook_txt = runbook.read_text(encoding="utf-8")
    for required in ("8505", "run.py", "stop.py", "evaluation.release_validation", "evaluation.coverage_report"):
        assert required in runbook_txt

    readme_txt = readme.read_text(encoding="utf-8")
    for required in ("final_evaluation_report.md", "operational_runbook.md", "release_validation.py", "coverage_report.py"):
        assert required in readme_txt
