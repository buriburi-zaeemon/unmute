"""
End-to-End Integration & Benchmark Tests (Week 7 - Contributor 1).
Validates live-vs-training feature parity, CPU latency <= 10ms, diverse hand geometry
invariance, TemporalHysteresisSmoother stability, and FastAPI ASL/ISL dual routing.
"""

import base64
import json
import os
import sys
from unittest.mock import patch

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import backend.main as backend_main
from ml.evaluation.integration_benchmark import (
    _build_pose_for_profile,
    benchmark_inference_latency,
    evaluate_diverse_hand_geometries,
    verify_feature_parity,
)
from ml.inference import StaticSignPredictor, TemporalHysteresisSmoother
from sign_engine.landmark_extractor import HandResult, SingleHandData


def _encode_blank_jpg() -> str:
    blank = np.zeros((160, 200, 3), dtype=np.uint8)
    _, buf = cv2.imencode(".jpg", blank)
    return base64.b64encode(buf).decode("utf-8")


def _single_hand_data(landmarks) -> SingleHandData:
    return SingleHandData(
        landmarks=landmarks,
        world_landmarks=landmarks,
        handedness="Right",
        confidence=0.96,
        bbox=(0.2, 0.2, 0.7, 0.85),
        bbox_pixels=(40, 32, 140, 136),
    )


def test_live_vs_training_feature_parity():
    parity = verify_feature_parity(num_samples=15)
    assert parity["parity_verified"] is True
    assert parity["asl_109_max_abs_diff"] < 1e-6
    assert parity["isl_228_max_abs_diff"] < 1e-6
    assert parity["isl_fallback_max_abs_diff"] < 1e-6


def test_cpu_inference_latency_budget():
    predictor = StaticSignPredictor(device="cpu")
    latency = benchmark_inference_latency(predictor, iterations=100, warmup=20)
    assert latency["asl_end_to_end"]["meets_10ms_target"] is True
    assert latency["isl_dual_end_to_end"]["meets_10ms_target"] is True
    assert latency["isl_fallback_end_to_end"]["meets_10ms_target"] is True


def test_diverse_hand_geometry_invariance_benchmark():
    geo = evaluate_diverse_hand_geometries()
    assert geo["overall_accuracy"] == 1.0
    for prof_stats in geo["profiles"].values():
        assert prof_stats["accuracy"] == 1.0


def test_temporal_hysteresis_smoother_flicker_and_missing_hand_grace():
    smoother = TemporalHysteresisSmoother(
        enter_threshold=0.65,
        exit_threshold=0.50,
        min_consecutive_frames=2,
        missing_grace_frames=2,
    )
    # Single frame does not prematurely lock
    lbl, _, stable = smoother.update("L", 0.90)
    assert lbl == "UNKNOWN" and stable is False

    # Second consecutive frame locks onto 'L'
    lbl, _, stable = smoother.update("L", 0.90)
    assert lbl == "L" and stable is True

    # Single-frame flicker is rejected while 'L' remains locked
    lbl, _, stable = smoother.update("V", 0.72)
    assert lbl == "L" and stable is True

    # Hysteresis retains lock even when confidence dips between exit_threshold and enter_threshold
    lbl, _, stable = smoother.update("L", 0.56)
    assert lbl == "L" and stable is True

    # Brief missing-hand frames within grace window do not wipe active lock
    assert smoother.record_missing_hand() is False
    assert smoother.record_missing_hand() is False
    lbl, _, stable = smoother.update("L", 0.58)
    assert lbl == "L" and stable is True

    # Exceeding grace window resets state cleanly
    assert smoother.record_missing_hand() is False
    assert smoother.record_missing_hand() is False
    assert smoother.record_missing_hand() is True


def test_fastapi_status_and_dual_language_routing():
    client = TestClient(backend_main.app)

    status_res = client.get("/api/status")
    assert status_res.status_code == 200
    status_json = status_res.json()
    assert status_json["supported_languages"] == ["ASL", "ISL"]
    assert status_json["ml_models_loaded"]["asl_mlp"] is True
    assert status_json["ml_models_loaded"]["isl_mlp"] is True

    b64 = _encode_blank_jpg()

    # Invalid language returns 400 Bad Request cleanly
    bad_res = client.post("/api/predict-frame", json={"image_base64": b64, "language": "FR"})
    assert bad_res.status_code == 400

    # Mock hands for deterministic REST ASL/ISL testing
    pose_u = _build_pose_for_profile("U", palm_w=1.0, finger_len=0.30, scale=1.0)
    pose_v = _build_pose_for_profile("V", palm_w=1.0, finger_len=0.30, scale=1.0)

    mock_single = HandResult(hands=[_single_hand_data(pose_u)], has_hands=True, image_shape=(160, 200, 3))
    mock_dual = HandResult(
        hands=[_single_hand_data(pose_u), _single_hand_data(pose_v)],
        has_hands=True,
        image_shape=(160, 200, 3),
    )

    with patch.object(backend_main.extractor, "extract", return_value=mock_single):
        asl_res = client.post(
            "/api/predict-frame",
            json={"image_base64": b64, "language": "ASL", "recognition_mode": "hybrid", "session_id": "test_e2e_asl"},
        )
        assert asl_res.status_code == 200
        asl_data = asl_res.json()
        assert asl_data["has_hands"] is True
        assert asl_data["language"] == "ASL"
        assert asl_data["recognition_mode"] == "hybrid"
        assert asl_data["predicted_sign"] in ("U", "2", "V")
        assert asl_data["ml_prediction"] is not None
        assert asl_data["is_bimanual"] is False

    # ISL single-hand fallback via mocked dual_extractor
    with patch.object(backend_main.dual_extractor, "extract", return_value=mock_single):
        isl_fb_res = client.post(
            "/api/predict-frame",
            json={"image_base64": b64, "language": "ISL", "session_id": "test_e2e_isl"},
        )
        assert isl_fb_res.status_code == 200
        isl_fb = isl_fb_res.json()
        assert isl_fb["language"] == "ISL"
        assert isl_fb["is_bimanual"] is False
        assert isl_fb["is_fallback"] is True
        assert isl_fb["ml_prediction"] is not None

    # ISL full bimanual 2-hand prediction
    with patch.object(backend_main.dual_extractor, "extract", return_value=mock_dual):
        isl_dual_res = client.post(
            "/api/predict-frame",
            json={"image_base64": b64, "language": "ISL", "session_id": "test_e2e_isl"},
        )
        assert isl_dual_res.status_code == 200
        isl_dual = isl_dual_res.json()
        assert isl_dual["language"] == "ISL"
        assert isl_dual["is_bimanual"] is True
        assert isl_dual["is_fallback"] is False
        assert isl_dual["hands_count"] == 2
        assert "secondary_landmarks" in isl_dual


def test_websocket_config_and_benchmark_report_schema():
    client = TestClient(backend_main.app)
    b64 = _encode_blank_jpg()

    with client.websocket_connect("/ws/live-stream") as ws:
        ws.send_text(json.dumps({"type": "config", "language": "ISL", "recognition_mode": "mlp"}))
        ack = ws.receive_json()
        assert ack["type"] == "config_ack"
        assert ack["language"] == "ISL"
        assert ack["recognition_mode"] == "mlp"

        ws.send_text(json.dumps({"image_base64": b64}))
        frame_res = ws.receive_json()
        assert frame_res["has_hands"] is False
        assert frame_res["language"] == "ISL"

    report_path = os.path.join(REPO_ROOT, "reports", "week7_integration_benchmark.json")
    assert os.path.exists(report_path)
    with open(report_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["feature_parity"]["parity_verified"] is True
    assert data["latency_benchmark"]["asl_end_to_end"]["meets_10ms_target"] is True
    assert data["diverse_geometry_invariance"]["overall_accuracy"] == 1.0
