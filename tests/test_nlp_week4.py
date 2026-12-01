"""
Automated Backend Integration Test Suite for Week 4 (Contributor 3 - Sub-task 4.4).

Verifies end-to-end sign-token -> SequenceBuffer -> SentenceProcessor -> FastAPI API
responses across both ASL and ISL pipelines:
- POST /api/process-sequence with MockTokenGenerator & StaticSignPredictor.to_token_dict()
- POST /api/predict-frame & ml_prediction coercion compatibility
- REST session SequenceBuffer deduplication, control tokens, language switching, and TTL eviction
- POST /api/sequence/clear & GET /api/sequence/{session_id}
- WS /ws/live-stream streaming, binary frames, clear_sequence, and ASL <-> ISL switching
"""

import base64
import os
import sys
import time
from typing import Dict, List

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import backend.main as bm
from ml.inference import StaticSignPredictor
from nlp import MockTokenGenerator, SentenceProcessor, Token
from sign_engine.asl_classifier import RecognitionResult
from sign_engine.feature_engineering import DualHandFeatures, HandFeatures
from sign_engine.landmark_extractor import HandResult, SingleHandData


def _encode_dummy_jpeg() -> str:
    img = np.zeros((120, 120, 3), dtype=np.uint8)
    ok, enc = cv2.imencode(".jpg", img)
    assert ok
    return base64.b64encode(enc.tobytes()).decode("ascii")


def _dummy_hand_features() -> HandFeatures:
    return HandFeatures(
        normalized_landmarks=np.zeros((21, 3), dtype=np.float32),
        local_landmarks=np.zeros((21, 3), dtype=np.float32),
        joint_angles=[170.0] * 15,
        finger_extensions=[0.9] * 5,
        fingertip_distances={"thumb_index": 0.4},
        thumb_position={},
        palm_orientation={},
        feature_vector=np.zeros(109, dtype=np.float32),
    )


def _dummy_dual_features(primary: HandFeatures, bimanual: bool = True) -> DualHandFeatures:
    return DualHandFeatures(
        primary_hand=primary,
        secondary_hand=primary if bimanual else None,
        is_bimanual=bimanual,
        inter_hand_distances={},
        relative_orientation={},
        feature_vector=np.zeros(228, dtype=np.float32),
    )


def _install_mock_vision(monkeypatch, signs: List[RecognitionResult], bimanual_isl: bool = True):
    lms = [(0.5, 0.8, 0.0)] * 21
    hand = SingleHandData(lms, lms, "Right", 0.96, (0.2, 0.2, 0.8, 0.8), (20, 20, 80, 80))
    hands = [hand, hand] if bimanual_isl else [hand]

    class _ExtSingle:
        def extract(self, _img):
            return HandResult(hands=[hand], has_hands=True, image_shape=(120, 120, 3))

    class _ExtDual:
        def extract(self, _img):
            return HandResult(hands=hands, has_hands=True, image_shape=(120, 120, 3))

    feats = _dummy_hand_features()
    dual = _dummy_dual_features(feats, bimanual=bimanual_isl)
    seq_iter = iter(signs)

    monkeypatch.setattr(bm, "extractor", _ExtSingle())
    monkeypatch.setattr(bm, "dual_extractor", _ExtDual())
    monkeypatch.setattr(bm.feature_engineer, "extract_features", lambda _lms: feats)
    monkeypatch.setattr(bm.feature_engineer, "extract_dual_features", lambda p, s=None: dual)
    monkeypatch.setattr(bm.gesture_trainer, "predict_custom", lambda _feats: None)
    monkeypatch.setattr(bm.classifier, "classify_hand", lambda *a, **kw: next(seq_iter))
    monkeypatch.setattr(bm.ASLClassifier, "classify_hand", lambda self, *a, **kw: next(seq_iter))


# ---------------------------------------------------------------------------
# 1. MockTokenGenerator + Contributor 1 Predictor -> POST /api/process-sequence
# ---------------------------------------------------------------------------

def test_week4_process_sequence_with_all_mock_asl_and_isl_scenarios():
    client = TestClient(bm.app)
    gen = MockTokenGenerator(seed=2026)

    for sc in gen.list_scenarios():
        payload = gen.build_api_payload(language=sc.language, scenario_name=sc.name)
        res = client.post(
            "/api/process-sequence",
            json={"tokens": payload["tokens"], "language": payload["language"]},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "success"
        assert body["language"] == sc.language
        assert body["token_count"] == len(sc.expected_clean_texts)
        assert body["token_texts"] == sc.expected_clean_texts
        assert body["sentence"] == sc.expected_sentence
        assert all(Token.from_dict(tok).language == sc.language for tok in body["normalized_tokens"])


def test_week4_process_sequence_accepts_live_static_predictor_and_ml_prediction_dicts():
    client = TestClient(bm.app)
    predictor = StaticSignPredictor(device="cpu")

    asl_res = predictor.predict(np.zeros(109, dtype=np.float32), mode="ASL")
    isl_res = predictor.predict(np.zeros(109, dtype=np.float32), mode="ISL")
    assert isl_res.is_fallback is True

    # Feed Contributor 1 to_token_dict() + raw to_dict() alongside fluent ASL tokens
    resp_asl = client.post(
        "/api/process-sequence",
        json={
            "language": "ASL",
            "tokens": [
                asl_res.to_token_dict(timestamp=1700000010.0),  # UNKNOWN (if unconfident) or class
                {"predicted_sign": "HELLO", "token_sign_type": "phrase", "confidence": 0.94},
            ],
        },
    )
    assert resp_asl.status_code == 200
    assert resp_asl.json()["language"] == "ASL"
    assert "HELLO" in resp_asl.json()["token_texts"]

    # Feed full raw to_dict() payload returned under /api/predict-frame["ml_prediction"]
    raw_ml_dict = isl_res.to_dict()
    raw_ml_dict["predicted_sign"] = "NAMASTE"
    raw_ml_dict["sign_type"] = "static_phrase"
    resp_isl = client.post(
        "/api/process-sequence",
        json={
            "language": "ISL",
            "tokens": [raw_ml_dict, "I", "YOU", "HELP"],
        },
    )
    assert resp_isl.status_code == 200
    assert resp_isl.json()["token_texts"] == ["NAMASTE", "I", "YOU", "HELP"]
    assert resp_isl.json()["sentence"] == "Namaste, I will help you."


def test_week4_process_sequence_error_guards():
    client = TestClient(bm.app)

    bad_conf = client.post(
        "/api/process-sequence",
        json={"tokens": [{"text": "HELLO", "confidence": "not-a-number"}]},
    )
    assert bad_conf.status_code == 400

    bad_ts = client.post(
        "/api/process-sequence",
        json={"tokens": [{"text": "HELLO", "timestamp": "bad-ts"}]},
    )
    assert bad_ts.status_code == 400

    null_fields = client.post(
        "/api/process-sequence",
        json={"tokens": [{"text": "hi", "confidence": None, "sign_type": None, "timestamp": None}]},
    )
    assert null_fields.status_code == 200
    assert null_fields.json()["sentence"] == "Hello."


# ---------------------------------------------------------------------------
# 2. REST Per-Session SequenceBuffer Integration, Control Tokens, Switching & TTL
# ---------------------------------------------------------------------------

def test_week4_rest_session_buffer_filtering_control_tokens_and_isolation(monkeypatch):
    client = TestClient(bm.app)
    b64 = _encode_dummy_jpeg()

    signs = [
        # Unstable frame -> ignored
        RecognitionResult("A", 0.90, is_stable=False, sign_type="alphabet"),
        # Low-confidence frame (< 0.50) -> ignored by SequenceBuffer
        RecognitionResult("B", 0.35, is_stable=True, sign_type="alphabet"),
        # First stable sign -> accepted
        RecognitionResult("I", 0.92, is_stable=True, sign_type="alphabet"),
        # Rapid duplicate within 1.0s debounce -> suppressed
        RecognitionResult("I", 0.92, is_stable=True, sign_type="alphabet"),
        # Wrong sign -> accepted then undone by BACKSPACE
        RecognitionResult("Z", 0.88, is_stable=True, sign_type="dynamic"),
        RecognitionResult("BACKSPACE", 0.95, is_stable=True, sign_type="action"),
        # Complete ASL future sentence
        RecognitionResult("HELP", 0.91, is_stable=True, sign_type="phrase"),
        RecognitionResult("YOU", 0.90, is_stable=True, sign_type="phrase"),
        RecognitionResult("TOMORROW", 0.93, is_stable=True, sign_type="phrase"),
        # Clear via gesture control token
        RecognitionResult("CLEAR", 0.96, is_stable=True, sign_type="action"),
    ]
    _install_mock_vision(monkeypatch, signs)

    sess_asl = "w4_rest_asl"
    sess_other = "w4_rest_isolated"
    client.post("/api/sequence/clear", json={"session_id": sess_asl, "language": "ASL"})
    client.post("/api/sequence/clear", json={"session_id": sess_other, "language": "ASL"})

    responses = []
    for _ in range(9):
        res = client.post(
            "/api/predict-frame",
            json={"image_base64": b64, "language": "ASL", "recognition_mode": "heuristic", "session_id": sess_asl},
        )
        assert res.status_code == 200
        responses.append(res.json())

    # After 9 frames, full sentence should exclude unstable 'A', low-conf 'B', duplicate 'I', and undone 'Z'
    assert responses[-1]["sequence_texts"] == ["I", "HELP", "YOU", "TOMORROW"]
    assert responses[-1]["processed_sentence"] == "I will help you tomorrow."

    # Separate session remains clean & isolated
    other_state = client.get(f"/api/sequence/{sess_other}").json()
    assert other_state["sequence_texts"] == []
    assert other_state["processed_sentence"] == ""

    # 10th frame emits CLEAR control sign -> wipes sequence buffer
    clr_frame = client.post(
        "/api/predict-frame",
        json={"image_base64": b64, "language": "ASL", "recognition_mode": "heuristic", "session_id": sess_asl},
    ).json()
    assert clr_frame["sequence_texts"] == []
    assert clr_frame["processed_sentence"] == ""


def test_week4_rest_language_switch_and_ttl_eviction(monkeypatch):
    client = TestClient(bm.app)
    b64 = _encode_dummy_jpeg()

    sess_id = "w4_lang_switch"
    client.post("/api/sequence/clear", json={"session_id": sess_id, "language": "ASL"})

    # Seed ASL frame
    _install_mock_vision(monkeypatch, [RecognitionResult("HELLO", 0.95, True, sign_type="phrase")])
    r1 = client.post(
        "/api/predict-frame",
        json={"image_base64": b64, "language": "ASL", "recognition_mode": "heuristic", "session_id": sess_id},
    ).json()
    assert r1["sequence_texts"] == ["HELLO"]

    # Switch to ISL on same session_id -> clears ASL buffer and sets language="ISL"
    # Mock no hands so ISL classification runs without disturbing static MLP smoother state
    class _NoHands:
        def extract(self, _img):
            return HandResult([], False, (120, 120, 3))

    monkeypatch.setattr(bm, "dual_extractor", _NoHands())
    r2 = client.post(
        "/api/predict-frame",
        json={"image_base64": b64, "language": "ISL", "recognition_mode": "heuristic", "session_id": sess_id},
    ).json()
    assert r2["language"] == "ISL"
    assert r2["sequence_texts"] == []
    assert r2["processed_sentence"] == ""

    # TTL eviction removes stale session_sequence_buffers (> 300s)
    bm.session_sequence_buffers["expired_seq_sess"] = (
        bm._create_live_sequence_buffer("ASL"),
        time.time() - 400.0,
    )
    bm.get_session_sequence_buffer("fresh_seq_sess", language="ISL")
    assert "expired_seq_sess" not in bm.session_sequence_buffers


# ---------------------------------------------------------------------------
# 3. WebSocket /ws/live-stream Sequence Integration (ASL + ISL + Binary Frames)
# ---------------------------------------------------------------------------

def test_week4_websocket_end_to_end_asl_and_isl_sequence_flow(monkeypatch):
    client = TestClient(bm.app)
    b64 = _encode_dummy_jpeg()
    raw_jpg_bytes = base64.b64decode(b64)

    ws_signs = [
        RecognitionResult("WHERE", 0.91, True, sign_type="phrase"),
        RecognitionResult("YOU", 0.92, True, sign_type="phrase"),
        RecognitionResult("GO", 0.90, True, sign_type="phrase"),
    ]
    _install_mock_vision(monkeypatch, ws_signs, bimanual_isl=True)

    with client.websocket_connect("/ws/live-stream") as ws:
        for _ in range(3):
            ws.send_bytes(raw_jpg_bytes)
            msg = ws.receive_json()
            assert msg["language"] == "ASL"

        assert msg["sequence_texts"] == ["WHERE", "YOU", "GO"]
        assert msg["processed_sentence"] == "Where you go?"

        # Switch to ISL via WS config -> resets buffer and routes through ISL smoother/MLP cleanly
        ws.send_json({"type": "config", "language": "ISL", "recognition_mode": "heuristic"})
        ack = ws.receive_json()
        assert ack == {"type": "config_ack", "language": "ISL", "recognition_mode": "heuristic"}

        # Clear explicitly via WS command
        ws.send_json({"type": "clear_sequence"})
        cleared = ws.receive_json()
        assert cleared["type"] == "sequence_cleared"
        assert cleared["language"] == "ISL"
        assert cleared["processed_sentence"] == ""
