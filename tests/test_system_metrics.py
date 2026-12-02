"""
Integration Tests for Week 7 Sub-task 7.1 — Automated System Metrics Collector (`evaluation/system_metrics.py`).

Verifies CPU latency profiling, estimated FPS calculations, memory RSS/tracemalloc
telemetry, JSON report serialization, input guards, and fallback behavior when ML
checkpoints are disabled.
"""

import json
import pathlib
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@pytest.mark.integration
def test_system_metrics_collector_cpu_schema_and_budgets(tmp_path):
    from evaluation.system_metrics import SystemMetricsCollector, collect_system_metrics

    out_path = tmp_path / "sys_metrics.json"
    report = collect_system_metrics(
        iterations=6,
        warmup=2,
        budget_ms=25.0,
        device="cpu",
        output_path=str(out_path),
    )
    assert out_path.exists()
    parsed = json.loads(out_path.read_text(encoding="utf-8"))
    assert parsed["metadata"]["target_port"] == 8505
    assert parsed["metadata"]["device"] == "cpu"
    assert parsed["metadata"]["iterations"] == 6

    assert "feature_extraction_asl_109" in parsed["stages"]
    assert "feature_extraction_isl_228" in parsed["stages"]
    assert "boundary_nlp_asl" in parsed["stages"]
    assert "boundary_nlp_isl" in parsed["stages"]

    for key in ("asl_unimanual_e2e", "isl_bimanual_e2e", "isl_single_hand_fallback_e2e"):
        entry = parsed["multimodal_e2e"][key]
        assert entry["mean_ms"] > 0.0
        assert entry["p95_ms"] >= entry["p50_ms"] > 0.0
        assert entry["estimated_max_fps"] > 0
        assert entry["peak_traced_kb"] >= 0.0
        assert isinstance(entry["within_budget"], bool)

    summary = parsed["summary"]
    assert summary["asl_e2e_fps"] > 0
    assert summary["isl_e2e_fps"] > 0
    assert isinstance(summary["all_within_25ms_budget"], bool)
    assert isinstance(summary["all_within_30ms_ws_sla"], bool)

    # Checked baseline artifact generated during Sub-task 7.1 verification
    checked_report = REPO_ROOT / "reports" / "system_metrics_report.json"
    assert checked_report.exists()
    baseline = json.loads(checked_report.read_text(encoding="utf-8"))
    assert baseline["metadata"]["device"] == "cpu"
    assert baseline["summary"]["all_within_25ms_budget"] is True
    assert (REPO_ROOT / "evaluation" / "evaluation_plan.md").exists()

    collector = SystemMetricsCollector(device="cpu")
    with pytest.raises(ValueError, match="iterations"):
        collector.profile_stages(iterations=0)


@pytest.mark.integration
def test_system_metrics_graceful_without_ml_checkpoints():
    from evaluation.system_metrics import SystemMetricsCollector

    class _NoModel:
        def is_loaded(self, _lang: str = "ASL") -> bool:
            return False

    collector = SystemMetricsCollector(
        device="cpu",
        static_predictor=_NoModel(),  # type: ignore[arg-type]
        dynamic_loader=_NoModel(),  # type: ignore[arg-type]
    )
    report = collector.collect(iterations=4, warmup=1)
    assert report["models_loaded"]["asl_static_mlp"] is False
    assert report["models_loaded"]["isl_dynamic_lstm"] is False
    assert "asl_unimanual_e2e" in report["multimodal_e2e"]
    assert "isl_bimanual_e2e" in report["multimodal_e2e"]
    assert report["summary"]["asl_e2e_p95_ms"] > 0.0
