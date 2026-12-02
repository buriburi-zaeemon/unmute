"""
Runtime Dynamic Inference & Track B Integration Tests (Contributor 3 — Track B).
Verifies RollingFeatureBuffer (109-dim ASL / 228-dim ISL), DynamicModelLoader,
DynamicRecognizer stability/cooldown/motion gating, and TemporalGestureTracker
fallback coexistence.
"""

import pathlib
import sys
import threading

import numpy as np
import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.dynamic.prepare_dynamic_dataset import generate_kinematic_sequence
from ml.dynamic.sequence_preparation import get_dynamic_classes
from nlp.token_schema import Token
from sign_engine.dynamic_recognizer import (
    DynamicModelLoader,
    DynamicPredictionResult,
    DynamicRecognizer,
    RollingFeatureBuffer,
)


def _make_hand_landmarks(cx: float = 0.50, cy: float = 0.65, scale: float = 0.14):
    """Synthesize a clean 21-point open-palm landmark configuration centered at (cx, cy)."""
    pts = [(cx, cy, 0.0)]
    thumb = [
        (cx - 0.30 * scale, cy - 0.15 * scale, 0.0),
        (cx - 0.55 * scale, cy - 0.35 * scale, 0.0),
        (cx - 0.75 * scale, cy - 0.55 * scale, 0.0),
        (cx - 0.90 * scale, cy - 0.72 * scale, 0.0),
    ]
    pts.extend(thumb)
    for idx, x_off in enumerate((-0.45, -0.15, 0.15, 0.45)):
        bx = cx + x_off * scale
        pts.extend([
            (bx, cy - 0.75 * scale, 0.0),
            (bx, cy - 1.15 * scale, 0.0),
            (bx, cy - 1.48 * scale, 0.0),
            (bx, cy - 1.78 * scale, 0.0),
        ])
    return pts


def test_rolling_feature_buffer_validation_switching_and_thread_safety():
    buf = RollingFeatureBuffer(window_size=30, language="ASL")
    assert len(buf) == 0

    for i in range(10):
        count = buf.push(np.full(109, float(i), dtype=np.float32), timestamp=100.0 + i * 0.03)
    assert count == 10 and len(buf) == 10

    # Window auto-resamples to fixed (30, 109) when < 30 frames exist
    win_asl = buf.get_window(pad_or_resample=True)
    assert win_asl.shape == (30, 109) and win_asl.dtype == np.float32

    # Dimension & non-finite guards
    with pytest.raises(ValueError, match="Expected 109-dim"):
        buf.push(np.zeros(228, dtype=np.float32))
    bad = np.zeros(109, dtype=np.float32)
    bad[4] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        buf.push(bad)

    # Switching language clears incompatible 109-dim buffer cleanly
    buf.set_language("ISL")
    assert buf.language == "ISL" and len(buf) == 0
    buf.push(np.ones(228, dtype=np.float32), timestamp=200.0)
    assert buf.get_window().shape == (30, 228)

    # Concurrent push & read never corrupts state
    buf.clear()
    errors = []

    def _worker(offset: int):
        try:
            for k in range(25):
                buf.push(np.full(228, float(offset + k), dtype=np.float32))
                w = buf.get_window()
                assert w.shape == (30, 228)
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(t * 100,)) for t in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors and len(buf) == 30


def test_dynamic_model_loader_startup_and_direct_lstm_window_inference():
    loader = DynamicModelLoader(warmup=True)
    assert loader.is_loaded("ASL") is True
    assert loader.is_loaded("ISL") is True

    recognizer = DynamicRecognizer(model_loader=loader, language="ASL", confidence_threshold=0.65)
    assert recognizer.is_lstm_loaded("ASL") and recognizer.is_lstm_loaded("ISL")

    # Verify Track A kinematic trajectories classify accurately with valid Token dict contract
    asl_hello = generate_kinematic_sequence("HELLO", "ASL", "standard", seed=7)
    res_asl = recognizer.predict_window(asl_hello, language="ASL")
    assert isinstance(res_asl, DynamicPredictionResult)
    assert res_asl.raw_predicted_sign == "HELLO"
    assert res_asl.predicted_sign == "HELLO"
    assert res_asl.is_confident and res_asl.confidence >= 0.65
    assert res_asl.source == "lstm"
    tok_asl = Token.from_dict(res_asl.to_token_dict(timestamp=500.0))
    assert tok_asl.text == "HELLO" and tok_asl.language == "ASL" and tok_asl.sign_type == "dynamic"

    isl_water = generate_kinematic_sequence("WATER", "ISL", "broad_short_fingers", seed=9)
    res_isl = recognizer.predict_window(isl_water, language="ISL")
    assert res_isl.raw_predicted_sign == "WATER"
    assert res_isl.predicted_sign == "WATER"
    assert res_isl.confidence >= 0.65
    tok_isl = Token.from_dict(res_isl.to_token_dict(timestamp=501.0))
    assert tok_isl.text == "WATER" and tok_isl.language == "ISL" and tok_isl.sign_type == "dynamic"

    # Reject wrong feature dimension & NaNs cleanly
    with pytest.raises(ValueError, match="Expected 2D sequence"):
        recognizer.predict_window(np.zeros((30, 109), dtype=np.float32), language="ISL")
    bad_seq = np.zeros((30, 109), dtype=np.float32)
    bad_seq[0, 0] = np.inf
    with pytest.raises(ValueError, match="non-finite"):
        recognizer.predict_window(bad_seq, language="ASL")


def test_dynamic_recognizer_resting_pose_suppression_and_heuristic_fallback():
    # 1. Missing checkpoints -> heuristic fallback (TemporalGestureTracker) operates seamlessly
    missing_loader = DynamicModelLoader(
        asl_checkpoint="nonexistent_asl_dyn.pt",
        isl_checkpoint="nonexistent_isl_dyn.pt",
    )
    assert not missing_loader.is_loaded("ASL") and not missing_loader.is_loaded("ISL")

    fallback_rec = DynamicRecognizer(
        model_loader=missing_loader,
        language="ASL",
        window_size=30,
        min_frames=30,
        cooldown_seconds=0.1,
    )

    fallback_hits = []
    for i in range(18):
        x_pos = 0.50 + 0.08 * np.sin(i * 0.75)
        lms = _make_hand_landmarks(cx=x_pos, cy=0.60, scale=0.13)
        res = fallback_rec.update(lms, language="ASL", timestamp=10.0 + i * 0.05)
        if res.is_stable and res.predicted_sign:
            fallback_hits.append((res.predicted_sign, res.source))

    assert any(label == "HELLO" and src == "heuristic_fallback" for label, src in fallback_hits)

    # 2. Stationary static palm with loaded LSTM never emits spurious dynamic LSTM commits
    loaded_rec = DynamicRecognizer(language="ASL", window_size=30, min_frames=30, require_motion=True)
    static_lms = _make_hand_landmarks(cx=0.50, cy=0.62, scale=0.14)
    for i in range(36):
        res = loaded_rec.update(static_lms, language="ASL", timestamp=50.0 + i * 0.04)
        assert res.predicted_sign is None
        assert res.is_stable is False
        assert res.source in ("warming_up", "resting")

    # 3. ISL dual-hand vs single-hand fallback tracking preserves 228-dim rolling buffer
    loaded_rec.clear()
    primary = _make_hand_landmarks(cx=0.35, cy=0.60, scale=0.12)
    secondary = _make_hand_landmarks(cx=0.68, cy=0.60, scale=0.12)

    res_dual = loaded_rec.update(primary, secondary_landmarks=secondary, language="ISL", timestamp=80.0)
    assert res_dual.language == "ISL" and res_dual.is_bimanual is True and res_dual.is_fallback is False
    assert len(loaded_rec.buffer) == 1 and loaded_rec.buffer.get_window().shape == (30, 228)

    res_single = loaded_rec.update(primary, secondary_landmarks=None, language="ISL", timestamp=80.04)
    assert res_single.language == "ISL" and res_single.is_bimanual is False and res_single.is_fallback is True
    assert len(loaded_rec.buffer) == 2


def test_dynamic_recognizer_stability_and_cooldown_gating():
    loader = DynamicModelLoader(warmup=True)
    classes = get_dynamic_classes("ASL")
    assert "HELLO" in classes

    rec = DynamicRecognizer(
        model_loader=loader,
        language="ASL",
        window_size=30,
        min_frames=30,
        confidence_threshold=0.65,
        stability_frames=2,
        cooldown_seconds=1.0,
        require_motion=False,
        enable_heuristic_fallback=False,
    )

    seq_hello = generate_kinematic_sequence("HELLO", "ASL", "standard", seed=42)
    dummy_lms = _make_hand_landmarks(cx=0.5, cy=0.6, scale=0.13)

    # First 29 frames warm up buffer without premature LSTM commit
    for i in range(29):
        res = rec.update(
            dummy_lms,
            language="ASL",
            timestamp=200.0 + i * 0.03,
            precomputed_feature_vector=seq_hello[i],
        )
        assert res.predicted_sign is None and res.source == "warming_up"

    # Frame 30 (stability 1 of 2): confident raw prediction, not yet committed (is_stable=False)
    res30 = rec.update(
        dummy_lms,
        language="ASL",
        timestamp=200.0 + 29 * 0.03,
        precomputed_feature_vector=seq_hello[29],
    )
    assert res30.raw_predicted_sign == "HELLO"
    assert res30.is_confident is True
    assert res30.is_stable is False
    assert res30.predicted_sign is None

    # Frame 31 (stability 2 of 2): stable commit emits HELLO token
    res31 = rec.update(
        dummy_lms,
        language="ASL",
        timestamp=200.0 + 30 * 0.03,
        precomputed_feature_vector=seq_hello[29],
    )
    assert res31.is_stable is True
    assert res31.predicted_sign == "HELLO"
    assert res31.source == "lstm"
    assert res31.to_token_dict() is not None

    # Frame 32 within 1.0s cooldown: suppressed cleanly to prevent HELLO HELLO spam
    res32 = rec.update(
        dummy_lms,
        language="ASL",
        timestamp=200.0 + 31 * 0.03,
        precomputed_feature_vector=seq_hello[29],
    )
    assert res32.predicted_sign is None and res32.is_stable is False

    # Clear resets all buffers & cooldowns cleanly
    rec.clear()
    assert len(rec.buffer) == 0 and res32.raw_predicted_sign == "HELLO"


# ---------------------------------------------------------------------------
# 1D: BoundarySequenceBuffer & Deterministic Dynamic NLP Rules
# ---------------------------------------------------------------------------
def test_boundary_sequence_buffer_pause_resting_and_arbitration():
    from sign_engine.asl_classifier import RecognitionResult
    from sign_engine.dynamic_recognizer import DynamicPredictionResult
    from sign_engine.sequence_buffer import BoundarySequenceBuffer

    buf = BoundarySequenceBuffer(
        language="ASL",
        confidence_threshold=0.55,
        deduplication_window=1.0,
        pause_boundary_seconds=1.8,
        resting_boundary_seconds=0.75,
        missing_grace_seconds=0.60,
    )

    # Custom gesture overrides dynamic and static candidates
    res1 = buf.ingest_frame(
        has_hands=True,
        timestamp=1.0,
        recognition=RecognitionResult(
            predicted_sign="PEACE",
            confidence=0.92,
            is_stable=True,
            top_predictions=[],
            sign_type="custom",
            handedness="Right",
        ),
        dynamic_result=DynamicPredictionResult(
            predicted_sign="HELLO",
            raw_predicted_sign="HELLO",
            confidence=0.95,
            is_confident=True,
            is_stable=True,
            language="ASL",
            source="lstm",
            buffer_length=30,
        ),
    )
    assert res1["token_committed"] is True
    assert res1["sequence_texts"] == ["PEACE"]

    # Dynamic stable sign overrides overlapping static recognition
    buf.clear()
    res2 = buf.ingest_frame(
        has_hands=True,
        timestamp=2.0,
        recognition=RecognitionResult(
            predicted_sign="B",
            confidence=0.89,
            is_stable=True,
            top_predictions=[],
            sign_type="alphabet",
            handedness="Right",
        ),
        dynamic_result=DynamicPredictionResult(
            predicted_sign="HELLO",
            raw_predicted_sign="HELLO",
            confidence=0.91,
            is_confident=True,
            is_stable=True,
            language="ASL",
            source="lstm",
            buffer_length=30,
        ),
    )
    assert res2["token_committed"] is True
    assert res2["sequence_texts"] == ["HELLO"]
    assert res2["token_sequence"][0]["sign_type"] == "dynamic"

    # Resting pose sustained >= resting_boundary_seconds flags resting_boundary & sentence_ready
    r_wait = buf.ingest_frame(has_hands=True, is_resting=True, timestamp=2.5)
    assert r_wait["sentence_ready"] is False
    r_rest = buf.ingest_frame(has_hands=True, is_resting=True, timestamp=3.35)
    assert r_rest["boundary_state"] == "resting_boundary"
    assert r_rest["sentence_ready"] is True
    assert r_rest["processed_sentence"] == "Hello."

    # Inter-sign pause >= pause_boundary_seconds flags pause_boundary with sentence_ready
    buf.clear()
    buf.ingest_frame(
        has_hands=True,
        timestamp=10.0,
        recognition=RecognitionResult("PLEASE", 0.90, True, [], "phrase", "Right"),
    )
    r_pause = buf.ingest_frame(has_hands=False, timestamp=12.0)
    assert r_pause["boundary_state"] == "pause_boundary"
    assert r_pause["sentence_ready"] is True
    assert r_pause["processed_sentence"] == "Please."

    # Hand disappearance < pause_boundary_seconds but >= missing_grace_seconds flags hand_disappeared
    buf.clear()
    buf.ingest_frame(
        has_hands=True,
        timestamp=20.0,
        dynamic_result=DynamicPredictionResult(
            predicted_sign="WATER",
            raw_predicted_sign="WATER",
            confidence=0.90,
            is_confident=True,
            is_stable=True,
            language="ASL",
            source="lstm",
            buffer_length=30,
        ),
    )
    assert buf.ingest_frame(has_hands=False, timestamp=20.2)["sentence_ready"] is False
    r_miss = buf.ingest_frame(has_hands=False, timestamp=20.85)
    assert r_miss["boundary_state"] == "hand_disappeared"
    assert r_miss["sentence_ready"] is True
    assert r_miss["processed_sentence"] == "Water."

    buf.set_language("ISL")
    assert buf.language == "ISL"


def test_dynamic_nlp_token_normalization_and_grammar_rules():
    from nlp.sentence_processor import SentenceProcessor
    from nlp.token_normalizer import ASL_LEXICON, ISL_LEXICON, TokenNormalizer
    from nlp.token_schema import Token

    norm = TokenNormalizer()
    assert "WATER" in ASL_LEXICON
    assert "WATER" in ISL_LEXICON
    assert norm.normalize_text("THANKYOU") == "THANK YOU"

    dyn_tok = norm.normalize_token(Token(text="WATER", confidence=0.92, language="ASL", sign_type="dynamic"))
    assert dyn_tok.sign_type == "dynamic"
    assert dyn_tok.text == "WATER"

    sp = SentenceProcessor()
    assert sp.process_tokens(["HELLO", "THANK YOU"], language="ASL") == "Hello, thank you."
    assert sp.process_tokens(["I", "WATER", "WANT"], language="ISL") == "I want water."
    assert sp.process_tokens(["NAMASTE", "I", "WATER", "NEED"], language="ISL") == "Namaste, I will need water."


# ---------------------------------------------------------------------------
# 1E: Backend /api/status, REST/WS Dynamic Inference, OPT-01 & VideoProcessor
# ---------------------------------------------------------------------------
def test_backend_dynamic_status_rest_ws_and_clear_integration(monkeypatch):
    import base64
    import json
    import cv2
    from fastapi.testclient import TestClient
    import backend.main as bm
    from sign_engine.dynamic_recognizer import DynamicRecognizer
    from sign_engine.landmark_extractor import HandResult, SingleHandData

    client = TestClient(bm.app)
    status = client.get("/api/status")
    assert status.status_code == 200
    ml_loaded = status.json()["ml_models_loaded"]
    assert ml_loaded["asl_dynamic_lstm"] is True
    assert ml_loaded["isl_dynamic_lstm"] is True

    # Build a synthetic sequence with landmarks and mock SingleHandData across frames
    blank = np.zeros((100, 100, 3), dtype=np.uint8)
    ok, enc = cv2.imencode(".jpg", blank)
    assert ok
    img_b64 = base64.b64encode(enc.tobytes()).decode("ascii")

    lm = _make_hand_landmarks(0.45, 0.55)
    hand = SingleHandData(lm, lm, "Right", 0.97, (0.2, 0.2, 0.7, 0.7), (20, 20, 70, 70))

    class _MockExt:
        def extract(self, _img):
            return HandResult(hands=[hand], has_hands=True, image_shape=(100, 100, 3))

    monkeypatch.setattr(bm, "extractor", _MockExt())

    # OPT-01: extract_features must execute strictly once per ASL frame even with DynamicRecognizer wired
    call_count = {"n": 0}
    orig_fe = bm.feature_engineer.extract_features

    def _counting_fe(*args, **kwargs):
        call_count["n"] += 1
        return orig_fe(*args, **kwargs)

    monkeypatch.setattr(bm.feature_engineer, "extract_features", _counting_fe)
    dyn_rec = DynamicRecognizer(
        model_loader=bm.dynamic_model_loader,
        language="ASL",
        feature_engineer=bm.feature_engineer,
    )
    _ = bm._infer_frame_sign(
        img=blank,
        temporal_tracker=dyn_rec.temporal_tracker,
        frame_classifier=bm.classifier,
        language="ASL",
        recognition_mode="hybrid",
        dynamic_recognizer=dyn_rec,
    )
    assert call_count["n"] == 1

    # REST dynamic flow + clear: mock predict_window on session dynamic recognizer
    sess_id = "test_dyn_rest_session"
    client.post("/api/sequence/clear", json={"session_id": sess_id, "language": "ASL"})
    sess_dyn = bm.get_session_dynamic_recognizer(sess_id, language="ASL")
    assert sess_dyn is not None

    from sign_engine.dynamic_recognizer import DynamicPredictionResult

    def _fake_predict_window(window, language="ASL", top_k=3):
        return DynamicPredictionResult(
            predicted_sign="HELLO",
            raw_predicted_sign="HELLO",
            confidence=0.94,
            is_confident=True,
            is_stable=False,
            language=language,
            source="lstm",
            buffer_length=int(window.shape[0]),
            top_predictions=[{"label": "HELLO", "confidence": 0.94}],
            inference_ms=1.2,
        )

    monkeypatch.setattr(sess_dyn, "predict_window", _fake_predict_window)

    # Sweep palm smoothly across 31 frames so rolling buffer reaches 30 frames & stability=2 fires cleanly
    responses = []
    for step in range(31):
        shifted = _make_hand_landmarks(0.20 + step * 0.015, 0.55)
        shifted_hand = SingleHandData(shifted, shifted, "Right", 0.97, (0.2, 0.2, 0.7, 0.7), (20, 20, 70, 70))

        class _ShiftedExt:
            def __init__(self, h):
                self._h = h
            def extract(self, _img):
                return HandResult(hands=[self._h], has_hands=True, image_shape=(100, 100, 3))

        monkeypatch.setattr(bm, "extractor", _ShiftedExt(shifted_hand))
        r = client.post(
            "/api/predict-frame",
            json={
                "image_base64": img_b64,
                "language": "ASL",
                "recognition_mode": "hybrid",
                "session_id": sess_id,
            },
        )
        assert r.status_code == 200
        responses.append(r.json())

    res_json = responses[-1]
    hello_events = [item for item in responses if item["predicted_sign"] == "HELLO"]
    assert res_json is not None
    assert "dynamic_prediction" in res_json and res_json["dynamic_prediction"] is not None
    assert "sequence_tokens" in res_json
    assert len(hello_events) >= 1
    assert hello_events[0]["sign_type"] == "dynamic"
    assert hello_events[0]["is_stable"] is True
    assert "HELLO" in res_json["sequence_texts"]
    assert "hello" in res_json["processed_sentence"].lower()

    clr = client.post("/api/sequence/clear", json={"session_id": sess_id})
    assert clr.status_code == 200
    assert clr.json()["sequence_tokens"] == []
    assert len(sess_dyn.buffer) == 0

    # WebSocket clear_sequence includes sequence_tokens
    with client.websocket_connect("/ws/live-stream") as ws:
        ws.send_text(json.dumps({"type": "clear_sequence"}))
        cleared = ws.receive_json()
        assert cleared["type"] == "sequence_cleared"
        assert cleared["sequence_tokens"] == []

    # Invalid language query on /api/upload-video returns 400
    bad_up = client.post(
        "/api/upload-video?language=FR",
        files={"file": ("clip.mp4", b"dummy", "video/mp4")},
    )
    assert bad_up.status_code == 400


def test_bilingual_video_processor_isl_and_frontend_dynamic_js(tmp_path):
    import shutil
    import subprocess
    import cv2
    from sign_engine.asl_classifier import ASLClassifier
    from sign_engine.dynamic_recognizer import DynamicModelLoader
    from sign_engine.gesture_trainer import GestureTrainer
    from sign_engine.landmark_extractor import HandResult, SingleHandData
    from sign_engine.video_processor import VideoProcessor

    vid_path = tmp_path / "sample_isl.avi"
    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (120, 120))
    for _ in range(12):
        writer.write(np.zeros((120, 120, 3), dtype=np.uint8))
    writer.release()

    lm1 = _make_hand_landmarks(0.42, 0.55)
    lm2 = _make_hand_landmarks(0.60, 0.55)
    h1 = SingleHandData(lm1, lm1, "Right", 0.95, (0.2, 0.2, 0.5, 0.7), (20, 20, 60, 80))
    h2 = SingleHandData(lm2, lm2, "Left", 0.94, (0.5, 0.2, 0.8, 0.7), (60, 20, 95, 80))

    class _DualMockExt:
        def extract(self, _img):
            return HandResult(hands=[h1, h2], has_hands=True, image_shape=(120, 120, 3))

    vp = VideoProcessor(
        landmark_extractor=_DualMockExt(),
        dual_extractor=_DualMockExt(),
        classifier=ASLClassifier(stability_threshold=1),
        gesture_trainer=GestureTrainer(),
        dynamic_model_loader=DynamicModelLoader(),
    )
    res = vp.process_video(str(vid_path), language="ISL")
    assert res.total_frames >= 10
    assert isinstance(res.srt_content, str) and isinstance(res.vtt_content, str)

    # Verify frontend JS 5-finger trail state & DYNAMIC_COMPOUND_GUIDES under Node
    node_bin = shutil.which("node")
    if node_bin:
        app_js_src = (REPO_ROOT / "static" / "app.js").read_text(encoding="utf-8")
        probe = """
global.document = {
  addEventListener() {},
  getElementById() { return null; },
  querySelectorAll() { return []; },
  createElement() { return { style: {}, appendChild() {}, innerHTML: '' }; },
};
global.window = global;
global.performance = global.performance || { now: () => 0 };
""" + app_js_src + """
;
if (typeof DYNAMIC_COMPOUND_GUIDES !== 'object' || !DYNAMIC_COMPOUND_GUIDES.WATER || !DYNAMIC_COMPOUND_GUIDES.HELP) {
  throw new Error('Missing DYNAMIC_COMPOUND_GUIDES entries');
}
const ctxCalls = [];
const mockCtx = {
  save(){}, restore(){}, setLineDash(){}, beginPath(){}, moveTo(){}, lineTo(){}, stroke(){ ctxCalls.push('stroke'); },
  arc(){}, fill(){}, clearRect(){}, fillStyle: '', strokeStyle: '', lineWidth: 1, globalAlpha: 1, shadowBlur: 0, shadowColor: '', lineCap: 'butt'
};
const inst = Object.create(UnmuteApp.prototype);
inst.ctx = mockCtx;
inst.canvas = { width: 640, height: 480 };
inst.toggleSkeleton = { checked: true };
inst.fingerTrailHistory = [];
inst.secondaryLandmarks = null;
inst.hudHand = {}; inst.floatingBadge = { style: {} }; inst.badgeSign = {}; inst.badgeConf = {};
inst.badgeConfFill = { style: {} }; inst.badgeType = {}; inst.activeLetterBadge = {}; inst.activeLetterConf = {};
inst.confidenceList = { querySelectorAll: () => [] };
inst.activeConfidenceThreshold = 0.5;
inst.accumulateSign = () => {};
const lmFrame1 = Array.from({ length: 21 }, (_, i) => [0.2 + i * 0.01, 0.4, 0.0]);
const lmFrame2 = Array.from({ length: 21 }, (_, i) => [0.25 + i * 0.01, 0.42, 0.0]);
inst.handlePredictionResult({ has_hands: true, predicted_sign: 'HELLO', confidence: 0.92, is_stable: false, sign_type: 'dynamic', landmarks: lmFrame1 });
inst.handlePredictionResult({ has_hands: true, predicted_sign: 'HELLO', confidence: 0.93, is_stable: false, sign_type: 'dynamic', landmarks: lmFrame2 });
if (inst.fingerTrailHistory.length !== 2) throw new Error('Expected 2 trail history frames');
inst.drawLandmarks();
if (ctxCalls.length < 10) throw new Error('Expected trail + skeleton strokes');
inst.handlePredictionResult({ has_hands: false });
if (inst.fingerTrailHistory.length !== 0) throw new Error('Expected trail reset on hand loss');

inst.inspectorModal = { style: {} };
inst.dictionaryData = [];
inst.modalSignTitle = {}; inst.modalSignCategory = {}; inst.modalSignDesc = {}; inst.modalSignTips = {};
inst.openInspectorModal('WATER');
if (inst.activeInspectedSign !== 'W') throw new Error('WATER should render canonical W rig');
inst.openInspectorModal('HELLO THANK YOU');
if (inst.activeInspectedSign !== 'HELLO') throw new Error('Compound gloss should fall back to lead canonical rig HELLO');
"""
        probe_path = tmp_path / "frontend_dynamic_probe.js"
        probe_path.write_text(probe, encoding="utf-8")
        proc = subprocess.run([node_bin, str(probe_path)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"Node frontend probe failed: {proc.stderr}"
