"""
Integration Tests for Week 7 Sub-task 7.2 — Port 8505 WebSocket Latency & Three.js WebGL Lifecycle.
"""

import json
import pathlib
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@pytest.mark.integration
def test_ws_benchmark_live_port_8505_and_webgl_lifecycle(tmp_path):
    from evaluation.ws_benchmark import run_ws_and_3d_benchmark

    out_path = tmp_path / "ws_latency.json"
    report = run_ws_and_3d_benchmark(
        iterations=8,
        warmup=4,
        port=8505,
        sla_ms=30.0,
        output_path=str(out_path),
    )
    assert out_path.exists()
    parsed = json.loads(out_path.read_text(encoding="utf-8"))
    assert parsed["metadata"]["port"] == 8505
    assert parsed["metadata"]["transport"] == "uvicorn+websockets"

    comp = parsed["asl_vs_isl_comparison"]
    assert comp["all_inference_within_30ms_sla"] is True
    assert comp["asl_fps"] >= 30
    assert comp["isl_fps"] >= 30

    for profile_key in ("asl_unimanual_ws", "isl_bimanual_ws", "raw_mediapipe_blank_ws"):
        prof = parsed["websocket_benchmarks"][profile_key]
        assert prof["mean_ms"] > 0.0
        assert prof["p95_ms"] >= prof["p50_ms"] > 0.0
        assert prof["within_30ms_sla"] is True

    webgl = parsed["frontend_webgl_audit"]
    assert webgl["verified"] is True
    assert webgl["leaks_detected"] is False
    assert webgl["active_raf_after_dispose"] == 0

    checked_report = REPO_ROOT / "reports" / "ws_latency_report.json"
    assert checked_report.exists()
    baseline = json.loads(checked_report.read_text(encoding="utf-8"))
    assert baseline["metadata"]["port"] == 8505
    assert baseline["asl_vs_isl_comparison"]["all_within_30ms_sla"] is True


@pytest.mark.integration
def test_ws_benchmark_input_validation():
    from evaluation.ws_benchmark import benchmark_websocket_port_8505

    with pytest.raises(ValueError):
        benchmark_websocket_port_8505(iterations=0)
    with pytest.raises(ValueError):
        benchmark_websocket_port_8505(iterations=5, warmup=-1)
