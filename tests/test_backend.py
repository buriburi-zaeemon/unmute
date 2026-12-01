"""
Unit and integration tests for FastAPI backend routes.
"""

import os
import sys
import base64
import numpy as np
import cv2
import pytest
from fastapi.testclient import TestClient

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.main import app

client = TestClient(app)


def test_status_endpoint():
    response = client.get("/api/status")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "online"
    assert "dictionary_size" in data
    assert data["dictionary_size"] > 20


def test_dictionary_endpoint():
    response = client.get("/api/dictionary")
    assert response.status_code == 200
    data = response.json()
    assert data["total"] > 20
    assert any(item["sign"] == "A" for item in data["dictionary"])
    assert any(item["sign"] == "HELLO" for item in data["dictionary"])


def test_predict_frame_blank_image():
    # Create blank black image
    blank = np.zeros((240, 320, 3), dtype=np.uint8)
    _, buffer = cv2.imencode(".jpg", blank)
    b64 = base64.b64encode(buffer).decode("utf-8")

    response = client.post("/api/predict-frame", json={"image_base64": b64})
    assert response.status_code == 200
    data = response.json()
    assert data["has_hands"] is False


def test_custom_gesture_endpoints():
    mock_lms = [[0.5, 0.8, 0.0]] * 21
    payload = {
        "gesture_name": "TEST_GESTURE",
        "landmarks_batch": [mock_lms, mock_lms, mock_lms, mock_lms],
    }
    # Save custom gesture
    save_res = client.post("/api/custom-gesture/save", json=payload)
    assert save_res.status_code == 200
    assert save_res.json()["status"] == "success"

    # List custom gestures
    list_res = client.get("/api/custom-gesture/list")
    assert list_res.status_code == 200
    assert any(g["name"] == "TEST_GESTURE" for g in list_res.json()["gestures"])

    # Delete custom gesture
    del_res = client.delete("/api/custom-gesture/TEST_GESTURE")
    assert del_res.status_code == 200
    assert del_res.json()["status"] == "success"


def test_process_sequence_endpoint_strings_and_to_token_dict():
    from ml.inference.static_predictor import StaticPredictionResult

    # String tokens in ASL (default language)
    asl_res = client.post(
        "/api/process-sequence",
        json={"tokens": ["i", "go", "home", "yesterday"]},
    )
    assert asl_res.status_code == 200
    asl_data = asl_res.json()
    assert asl_data["status"] == "success"
    assert asl_data["language"] == "ASL"
    assert asl_data["token_count"] == 4
    assert asl_data["token_texts"] == ["I", "GO", "HOME", "YESTERDAY"]
    assert asl_data["sentence"] == "I went home yesterday."
    assert asl_data["normalized_tokens"][0]["language"] == "ASL"

    # Mixed Contributor 1 to_token_dict() payloads + string tokens in ISL, including UNKNOWN skip
    c1_hello = StaticPredictionResult(
        predicted_sign="NAMASKAR",
        raw_predicted_sign="NAMASKAR",
        confidence=0.93,
        is_confident=True,
        language="ISL",
        sign_type="static_phrase",
        token_sign_type="phrase",
    ).to_token_dict(timestamp=1700000001.0)
    c1_unknown = StaticPredictionResult(
        predicted_sign="UNKNOWN",
        raw_predicted_sign="A",
        confidence=0.40,
        is_confident=False,
        language="ISL",
        sign_type="unknown",
        token_sign_type="control",
    ).to_token_dict(timestamp=1700000002.0)

    isl_res = client.post(
        "/api/process-sequence",
        json={"tokens": [c1_hello, c1_unknown, "I", "YOU", "HELP"], "language": "isl"},
    )
    assert isl_res.status_code == 200
    isl_data = isl_res.json()
    assert isl_data["language"] == "ISL"
    assert isl_data["token_texts"] == ["NAMASTE", "I", "YOU", "HELP"]
    assert isl_data["normalized_tokens"][0]["sign_type"] == "phrase"
    assert isl_data["normalized_tokens"][0]["confidence"] == pytest.approx(0.93)
    assert isl_data["sentence"] == "Namaste, I will help you."


def test_process_sequence_endpoint_empty_and_validation_errors():
    empty_res = client.post("/api/process-sequence", json={"tokens": ["UNKNOWN", "  "]})
    assert empty_res.status_code == 200
    assert empty_res.json()["normalized_tokens"] == []
    assert empty_res.json()["sentence"] == ""

    bad_lang = client.post("/api/process-sequence", json={"tokens": ["HELLO"], "language": "FR"})
    assert bad_lang.status_code == 400

    bad_type = client.post(
        "/api/process-sequence",
        json={"tokens": [{"text": "HELLO", "sign_type": "invalid_type"}]},
    )
    assert bad_type.status_code == 400


def test_session_sequence_buffer_lifecycle_in_rest_and_websocket(monkeypatch):
    import backend.main as bm
    from sign_engine.asl_classifier import RecognitionResult
    from sign_engine.feature_engineering import HandFeatures
    from sign_engine.landmark_extractor import HandResult, SingleHandData

    blank = np.zeros((100, 100, 3), dtype=np.uint8)
    ok, enc = cv2.imencode(".jpg", blank)
    assert ok
    b64 = base64.b64encode(enc.tobytes()).decode("ascii")

    # Build deterministic non-degenerate hand + features
    lms = [(0.5, 0.8, 0.0)] * 21
    hand = SingleHandData(lms, lms, "Right", 0.96, (0.2, 0.2, 0.8, 0.8), (20, 20, 80, 80))

    class _MockExt:
        def extract(self, _img):
            return HandResult(hands=[hand], has_hands=True, image_shape=(100, 100, 3))

    dummy_feats = HandFeatures(
        normalized_landmarks=np.zeros((21, 3), dtype=np.float32),
        local_landmarks=np.zeros((21, 3), dtype=np.float32),
        joint_angles=[170.0] * 15,
        finger_extensions=[0.9] * 5,
        fingertip_distances={"thumb_index": 0.4},
        thumb_position={},
        palm_orientation={},
        feature_vector=np.zeros(109, dtype=np.float32),
    )

    monkeypatch.setattr(bm, "extractor", _MockExt())
    monkeypatch.setattr(bm, "dual_extractor", _MockExt())
    monkeypatch.setattr(bm.feature_engineer, "extract_features", lambda _lms: dummy_feats)
    monkeypatch.setattr(bm.feature_engineer, "extract_dual_features", lambda p, s=None: None)
    monkeypatch.setattr(bm.gesture_trainer, "predict_custom", lambda _feats: None)

    signs = iter([
        RecognitionResult("I", 0.92, True, sign_type="alphabet"),
        RecognitionResult("SPACE", 0.95, True, sign_type="action"),
        RecognitionResult("UNKNOWN", 0.30, True, sign_type="control"),
        RecognitionResult("GO", 0.90, True, sign_type="phrase"),
        RecognitionResult("HOME", 0.91, True, sign_type="phrase"),
        RecognitionResult("YESTERDAY", 0.93, True, sign_type="phrase"),
    ])

    def _next_clf(*_args, **_kwargs):
        return next(signs)

    monkeypatch.setattr(bm.classifier, "classify_hand", _next_clf)

    sess_id = "subtask_4_2_rest_session"
    client.post("/api/sequence/clear", json={"session_id": sess_id, "language": "ASL"})

    for _ in range(6):
        res = client.post(
            "/api/predict-frame",
            json={"image_base64": b64, "language": "ASL", "recognition_mode": "heuristic", "session_id": sess_id},
        )
        assert res.status_code == 200

    seq_res = client.get(f"/api/sequence/{sess_id}")
    assert seq_res.status_code == 200
    seq_data = seq_res.json()
    assert seq_data["sequence_texts"] == ["I", "GO", "HOME", "YESTERDAY"]
    assert seq_data["processed_sentence"] == "I went home yesterday."

    # Clear via endpoint
    clr = client.post("/api/sequence/clear", json={"session_id": sess_id})
    assert clr.status_code == 200
    assert clr.json()["processed_sentence"] == ""
    assert clr.json()["sequence_texts"] == []

    # WebSocket session sequence accumulation + clear_sequence + config language switch reset
    ws_signs = iter([
        RecognitionResult("HELLO", 0.94, True, sign_type="phrase"),
    ])
    monkeypatch.setattr(bm.ASLClassifier, "classify_hand", lambda self, *a, **kw: next(ws_signs))

    with client.websocket_connect("/ws/live-stream") as ws:
        ws.send_json({"image_base64": b64})
        ws_data = ws.receive_json()
        assert ws_data["sequence_texts"] == ["HELLO"]
        assert ws_data["processed_sentence"] == "Hello."

        ws.send_json({"type": "clear_sequence"})
        clr_ack = ws.receive_json()
        assert clr_ack["type"] == "sequence_cleared"
        assert clr_ack["processed_sentence"] == ""

        ws.send_json({"type": "config", "language": "ISL"})
        cfg_ack = ws.receive_json()
        assert cfg_ack == {"type": "config_ack", "language": "ISL", "recognition_mode": "hybrid"}

        # Accumulate in ASL again then switch to ISL to confirm language switch clears sequence buffer
        ws.send_json({"type": "config", "language": "ASL"})
        assert ws.receive_json()["language"] == "ASL"
        ws_signs_2 = iter([RecognitionResult("HELLO", 0.94, True, sign_type="phrase")])
        monkeypatch.setattr(bm.ASLClassifier, "classify_hand", lambda self, *a, **kw: next(ws_signs_2))
        ws.send_json({"image_base64": b64})
        assert ws.receive_json()["processed_sentence"] == "Hello."

        ws.send_json({"type": "config", "language": "ISL"})
        assert ws.receive_json()["language"] == "ISL"
        monkeypatch.setattr(
            bm,
            "extractor",
            type("_NoHand", (), {"extract": staticmethod(lambda _i: HandResult([], False, (100, 100, 3)))})(),
        )
        monkeypatch.setattr(
            bm,
            "dual_extractor",
            type("_NoHand", (), {"extract": staticmethod(lambda _i: HandResult([], False, (100, 100, 3)))})(),
        )
        ws.send_json({"image_base64": b64})
        empty_frame = ws.receive_json()
        assert empty_frame["sequence_texts"] == []
        assert empty_frame["processed_sentence"] == ""
