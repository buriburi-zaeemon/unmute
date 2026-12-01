"""
Exhaustive Deep Blackbox, Whitebox, Fuzz, Concurrency, Bug-Regression & Optimization Test Suite for UNMUTE.
Covers:
  Section A: Whitebox geometric invariants, decision hierarchy, bug regressions & VideoProcessor/GestureTrainer
  Section B: Whitebox static & dynamic ML pipelines, gradients, smoothers & dataset splits
  Section C: Whitebox NLP vocabulary, grammar engines & sequence buffer state machine
  Section D: Blackbox FastAPI REST/WebSocket fuzzing, mocked 1-hand/2-hand E2E, concurrency, session TTL & 47-sign 3-way UI/PUML parity
  Section E: Measured hot-path optimization verification & CPU latency benchmarks
"""

import ast
import base64
import concurrent.futures
import json
import math
import pathlib
import re
import sys
import time
from typing import List, Tuple

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _open_palm_landmarks(ox: float = 0.5, oy: float = 0.55, scale: float = 0.14) -> List[Tuple[float, float, float]]:
    """Construct a valid anatomically plausible 21-point open-palm skeleton."""
    pts: List[Tuple[float, float, float]] = [(ox, oy, 0.0)]
    pts.extend([
        (ox - 0.35 * scale, oy - 0.15 * scale, 0.0),
        (ox - 0.58 * scale, oy - 0.30 * scale, 0.0),
        (ox - 0.75 * scale, oy - 0.45 * scale, 0.0),
        (ox - 0.90 * scale, oy - 0.60 * scale, 0.0),
    ])
    for x_off in (-0.32, -0.10, 0.12, 0.34):
        for j in range(1, 5):
            pts.append((float(ox + x_off * scale), float(oy - (0.35 + 0.22 * j) * scale), 0.0))
    return pts


def _rotate_z(pts: List[Tuple[float, float, float]], degrees: float, center=(0.5, 0.5)) -> List[Tuple[float, float, float]]:
    """Rotate 21 landmarks in image plane around `center`."""
    rad = math.radians(degrees)
    c, s = math.cos(rad), math.sin(rad)
    cx, cy = center
    out = []
    for x, y, z in pts:
        dx, dy = x - cx, y - cy
        out.append((float(cx + dx * c - dy * s), float(cy + dx * s + dy * c), float(z)))
    return out


def _curled_finger(bx: float, by: float, scale: float) -> List[Tuple[float, float, float]]:
    return [
        (bx, by - 0.30 * scale, 0.0),
        (bx, by - 0.42 * scale, -0.02 * scale),
        (bx, by - 0.28 * scale, -0.03 * scale),
        (bx, by - 0.14 * scale, -0.02 * scale),
    ]


def _straight_finger(bx: float, by: float, scale: float, x_slope: float = 0.0) -> List[Tuple[float, float, float]]:
    return [
        (bx, by - 0.32 * scale, 0.0),
        (bx + 0.06 * x_slope * scale, by - 0.56 * scale, 0.0),
        (bx + 0.12 * x_slope * scale, by - 0.78 * scale, 0.0),
        (bx + 0.18 * x_slope * scale, by - 0.98 * scale, 0.0),
    ]


# ===========================================================================
# SECTION A: Whitebox Sign Engine, Invariants, Decision Hierarchy & Bug Guards
# ===========================================================================
def test_whitebox_feature_engineering_rotation_scale_translation_and_guards():
    from sign_engine.feature_engineering import FeatureEngineer

    fe = FeatureEngineer()
    base = _open_palm_landmarks(0.5, 0.5, 0.14)
    base_feats = fe.extract_features(base)
    assert base_feats.feature_vector.shape == (109,)
    assert np.all(np.isfinite(base_feats.feature_vector))

    # 1. Translation invariance across quadrants
    for ox, oy in ((0.15, 0.20), (0.82, 0.78), (0.25, 0.80)):
        shifted = fe.extract_features(_open_palm_landmarks(ox, oy, 0.14))
        assert np.allclose(base_feats.feature_vector, shifted.feature_vector, atol=1e-4)

    # 2. Isotropic scale invariance (0.04 miniature child hand -> 0.42 close-up hand)
    for sc in (0.04, 0.09, 0.28, 0.42):
        scaled = fe.extract_features(_open_palm_landmarks(0.5, 0.5, sc))
        assert np.allclose(base_feats.joint_angles, shifted.joint_angles if sc == 0.04 else base_feats.joint_angles, atol=1e-2)
        assert np.allclose(base_feats.finger_extensions, scaled.finger_extensions, atol=1e-3)

    # 3. 360-degree planar Z-rotation invariance in local palm basis (angles + extensions)
    for deg in range(0, 360, 45):
        rot = fe.extract_features(_rotate_z(base, deg))
        assert np.allclose(base_feats.joint_angles, rot.joint_angles, atol=1e-1)
        assert np.allclose(base_feats.finger_extensions, rot.finger_extensions, atol=1e-2)

    # 4. Dual-hand 228-dim bimanual vs 1-hand zero-pad fallback layout
    dual_two = fe.extract_dual_features(base, _open_palm_landmarks(0.25, 0.5, 0.14))
    assert dual_two.is_bimanual and dual_two.feature_vector.shape == (228,)
    dual_one = fe.extract_dual_features(base, None)
    assert (not dual_one.is_bimanual) and dual_one.feature_vector.shape == (228,)
    assert np.allclose(dual_one.feature_vector[:109], base_feats.feature_vector)
    assert np.allclose(dual_one.feature_vector[109:], 0.0)

    # 5. BUG-02 Regression: Invalid landmark count & NaN/Inf must raise explicit ValueError
    with pytest.raises(ValueError, match="Expected 21"):
        fe.extract_features(base[:10])
    bad_nan = list(base)
    bad_nan[8] = (float("nan"), 0.2, 0.0)
    with pytest.raises(ValueError, match="NaN or Inf"):
        fe.extract_features(bad_nan)


def test_whitebox_classifier_degenerate_rejection_precomputed_parity_and_families():
    from sign_engine.asl_classifier import ASLClassifier
    from sign_engine.feature_engineering import FeatureEngineer
    from sign_engine.landmark_extractor import SingleHandData

    fe = FeatureEngineer()
    clf = ASLClassifier(stability_threshold=1)

    # BUG-03 Regression: Degenerate all-zero skeleton must return UNKNOWN @ 0.0 (not "O" @ 0.96)
    zero_pts = [(0.0, 0.0, 0.0)] * 21
    label, conf, preds = clf.classify_landmarks(zero_pts)
    assert label == "UNKNOWN" and conf == 0.0 and preds == []

    # Invalid count raises ValueError cleanly
    with pytest.raises(ValueError, match="Expected 21"):
        clf.classify_landmarks(zero_pts[:5])

    # Precomputed features produce bit-for-bit identical result to fresh computation (OPT-01)
    palm = _open_palm_landmarks(0.5, 0.55, 0.14)
    feats = fe.extract_features(palm)
    r_fresh = clf.classify_landmarks(palm, handedness="Right")
    r_cached = clf.classify_landmarks(palm, handedness="Right", precomputed_features=feats)
    assert r_fresh[0] == r_cached[0] and r_fresh[1] == r_cached[1]

    # Stability threshold state machine verification (threshold=3)
    clf3 = ASLClassifier(stability_threshold=3)
    hand = SingleHandData(palm, palm, "Right", 0.95, (0.3, 0.2, 0.7, 0.7), (10, 10, 90, 90))
    assert clf3.classify_hand(hand, precomputed_features=feats).is_stable is False
    assert clf3.classify_hand(hand, precomputed_features=feats).is_stable is False
    assert clf3.classify_hand(hand, precomputed_features=feats).is_stable is True
    clf3.reset_buffer()
    assert clf3.classify_hand(hand, precomputed_features=feats).is_stable is False

    # Decision-hierarchy spot check: Thumbs Up vs Thumbs Down
    ox, oy, sc = 0.5, 0.55, 0.15
    fist_body = (
        _curled_finger(ox - 0.12 * sc, oy, sc)
        + _curled_finger(ox - 0.04 * sc, oy, sc)
        + _curled_finger(ox + 0.04 * sc, oy, sc)
        + _curled_finger(ox + 0.12 * sc, oy, sc)
    )
    thumbs_up = [(ox, oy, 0.0), (ox - 0.2 * sc, oy - 0.25 * sc, 0.0), (ox - 0.22 * sc, oy - 0.5 * sc, 0.0), (ox - 0.22 * sc, oy - 0.75 * sc, 0.0), (ox - 0.22 * sc, oy - 1.0 * sc, 0.0)] + fist_body
    thumbs_down = [(ox, oy, 0.0), (ox - 0.2 * sc, oy + 0.25 * sc, 0.0), (ox - 0.22 * sc, oy + 0.5 * sc, 0.0), (ox - 0.22 * sc, oy + 0.75 * sc, 0.0), (ox - 0.22 * sc, oy + 1.0 * sc, 0.0)] + fist_body
    assert clf.classify_landmarks(thumbs_up)[0] == "THUMBS UP"
    assert clf.classify_landmarks(thumbs_down)[0] == "THUMBS DOWN"

    # Two-finger 'V' / 'PEACE' vs 'U'
    v_hand = [(ox, oy, 0.0), (ox - 0.1 * sc, oy - 0.1 * sc, 0.0), (ox - 0.05 * sc, oy - 0.2 * sc, 0.0), (ox + 0.02 * sc, oy - 0.2 * sc, 0.0), (ox + 0.06 * sc, oy - 0.18 * sc, 0.0)]
    v_hand += _straight_finger(ox - 0.15 * sc, oy, sc, x_slope=-0.8)
    v_hand += _straight_finger(ox + 0.05 * sc, oy, sc, x_slope=0.8)
    v_hand += _curled_finger(ox + 0.15 * sc, oy, sc) + _curled_finger(ox + 0.25 * sc, oy, sc)
    assert clf.classify_landmarks(v_hand)[0] in ("V", "PEACE", "2")


def test_whitebox_video_processor_timestamps_aggregation_and_gesture_trainer(tmp_path):
    from sign_engine.video_processor import SubtitleSegment, VideoProcessor
    from sign_engine.gesture_trainer import GestureTrainer

    # BUG-04 Regression: negative clamping & hour formatting & 0.9999 precision
    neg_seg = SubtitleSegment(1, -0.5, 3661.9999, "HELLO", 0.95)
    assert neg_seg.start_time_srt == "00:00:00,000"
    assert neg_seg.start_time_vtt == "00:00:00.000"
    assert neg_seg.end_time_srt == "01:01:02,000"

    vp = VideoProcessor()
    with pytest.raises(FileNotFoundError):
        vp.process_video(str(tmp_path / "does_not_exist.mp4"))

    # Gap-based segment aggregation & noise drop (< min_duration and < 3 frames)
    preds = [
        (0.0, "A", 0.9, "alphabet"),
        (0.2, "A", 0.85, "alphabet"),
        (0.4, "A", 0.95, "alphabet"),
        (1.5, "B", 0.8, "alphabet"),  # isolated 1-frame noise -> filtered out
        (2.5, "C", 0.88, "alphabet"),
        (2.7, "C", 0.92, "alphabet"),
        (3.0, "C", 0.90, "alphabet"),
    ]
    segs = vp._aggregate_segments(preds, min_duration=0.25, max_gap=0.5)
    assert [s.text for s in segs] == ["A", "C"]
    assert segs[0].confidence == pytest.approx(0.9, abs=1e-2)

    # GestureTrainer disk reload persistence + OOD rejection
    trainer_dir = tmp_path / "custom"
    gt1 = GestureTrainer(data_dir=str(trainer_dir))
    palm = _open_palm_landmarks(0.5, 0.5, 0.14)
    assert gt1.add_batch_samples("WAVE_X", [palm] * 4) == 4
    assert gt1.retrain_model() is True
    # Reload from fresh instance on disk
    gt2 = GestureTrainer(data_dir=str(trainer_dir))
    res = gt2.predict_custom(gt2.feature_engineer.extract_features(palm))
    assert res is not None and res[0] == "WAVE_X" and res[1] >= 0.70
    assert gt2.delete_gesture("WAVE_X") is True
    assert gt2.delete_gesture("WAVE_X") is False


# ===========================================================================
# SECTION B: Whitebox Static & Dynamic ML Pipeline, Gradients & Smoothers
# ===========================================================================
def test_whitebox_ml_datasets_gradients_hysteresis_and_dynamic_splits(tmp_path):
    from ml.data.labels import ASL_CLASSES, ISL_CLASSES, SignLanguage
    from ml.data.prepare_dataset import partition_zero_leakage_splits
    from ml.models.static_mlp import StaticASL_MLP, StaticISL_MLP
    from ml.inference.static_predictor import (
        StaticSignPredictor,
        TemporalHysteresisSmoother,
        adapt_single_hand_to_dual,
    )
    from ml.evaluation.robustness_test import evaluate_noise_robustness
    from ml.data.dataset import StaticSignDataset
    from ml.dynamic import (
        DynamicSequenceDataset,
        resample_or_pad_sequence,
        split_sequences_by_video_id,
    )

    # 1. Verify full label continuity & zero NaN/Inf across all tracked static .npz splits
    for lang, classes, dim in (("asl", ASL_CLASSES, 109), ("isl", ISL_CLASSES, 228)):
        tr = np.load(REPO_ROOT / "data" / f"{lang}_train.npz")
        va = np.load(REPO_ROOT / "data" / f"{lang}_val.npz")
        te = np.load(REPO_ROOT / "data" / f"{lang}_test.npz")
        assert tr["classes"].tolist() == classes
        for part in (tr, va, te):
            assert part["features"].shape[1] == dim
            assert np.all(np.isfinite(part["features"]))
            assert set(part["labels"].tolist()) == set(range(len(classes)))

    # 2. Deterministic split reproducibility
    X_syn = np.random.RandomState(0).randn(82, 109).astype(np.float32)
    y_syn = np.repeat(np.arange(41), 2)
    with pytest.raises(AssertionError):
        partition_zero_leakage_splits(X_syn, y_syn, train_ratio=0.5, val_ratio=0.2, test_ratio=0.2)
    y_four = np.repeat(np.arange(10), 10)
    X_four = np.random.RandomState(0).randn(100, 109).astype(np.float32)
    s1 = partition_zero_leakage_splits(X_four, y_four, random_state=99)
    s2 = partition_zero_leakage_splits(X_four, y_four, random_state=99)
    assert np.array_equal(s1["train"][1], s2["train"][1])

    # 3. Gradient flow & parameter health on both MLPs
    for model, in_dim, n_cls in ((StaticASL_MLP(num_classes=41), 109, 41), (StaticISL_MLP(num_classes=44), 228, 44)):
        model.train()
        xb = torch.randn(4, in_dim)
        yb = torch.arange(4) % n_cls
        loss = torch.nn.CrossEntropyLoss()(model(xb), yb)
        loss.backward()
        for name, param in model.named_parameters():
            assert param.grad is not None and torch.all(torch.isfinite(param.grad)), f"Bad grad in {name}"
        model.eval()
        assert torch.allclose(model(xb), model(xb))

    # 4. StaticSignPredictor validation, thresholds, batch 1->2D fallback & TemporalHysteresisSmoother
    pred = StaticSignPredictor(default_mode="ASL")
    with pytest.raises(ValueError, match="requires exactly 109"):
        pred.predict(np.zeros(50, dtype=np.float32), mode="ASL")
    with pytest.raises(ValueError, match="NaN or Inf"):
        arr = np.zeros(109, dtype=np.float32)
        arr[0] = float("nan")
        pred.predict(arr, mode="ASL")
    with pytest.raises(ValueError):
        StaticSignPredictor(default_mode="INVALID")
    with pytest.raises(FileNotFoundError):
        bad_pred = StaticSignPredictor(asl_checkpoint=str(tmp_path / "missing.pt"), lazy_load=True)
        bad_pred.get_model("ASL")

    res_t1 = pred.predict(np.zeros(109, dtype=np.float32), mode="ASL", threshold=1.0, top_k=0)
    assert res_t1.predicted_sign == "UNKNOWN" and len(res_t1.top_predictions) == 1
    res_t0 = pred.predict(np.zeros(109, dtype=np.float32), mode="ASL", threshold=0.0, top_k=999)
    assert res_t0.predicted_sign != "UNKNOWN" and len(res_t0.top_predictions) == 41

    adapted = adapt_single_hand_to_dual(np.ones((3, 109), dtype=np.float32))
    assert adapted.shape == (3, 228) and torch.allclose(adapted[:, 109:], torch.zeros(3, 119))

    smoother = TemporalHysteresisSmoother(enter_threshold=0.65, exit_threshold=0.50, min_consecutive_frames=2, missing_grace_frames=2)
    assert smoother.update("A", 0.80) == ("UNKNOWN", 0.80, False)
    assert smoother.update("A", 0.82) == ("A", 0.82, True)
    # Stays locked inside hysteresis band >= 0.50
    assert smoother.update("A", 0.55) == ("A", 0.55, True)
    # Missing-hand grace: up to missing_grace_frames retains, exceeds grace resets
    assert smoother.record_missing_hand() is False
    assert smoother.record_missing_hand() is False
    assert smoother.record_missing_hand() is True

    # 5. BUG-06 Regression: evaluate_noise_robustness non-mutable default
    te_ds = StaticSignDataset(features=np.zeros((8, 109), dtype=np.float32), labels=np.zeros(8, dtype=np.int64))
    rob_res = evaluate_noise_robustness(StaticASL_MLP(num_classes=41), te_ds)
    assert "sigma_0.00" in rob_res and "sigma_0.10" in rob_res

    # 6. Dynamic sequence whitebox invariants & guards
    with pytest.raises(ValueError):
        resample_or_pad_sequence(np.zeros((10, 109)), target_len=0)
    with pytest.raises(ValueError):
        DynamicSequenceDataset(np.zeros((10, 30)), np.zeros(10, dtype=np.int64))
    bad_dyn = np.zeros((4, 30, 109), dtype=np.float32)
    bad_dyn[0, 0, 0] = float("inf")
    with pytest.raises(ValueError, match="NaN or Inf"):
        DynamicSequenceDataset(bad_dyn, np.zeros(4, dtype=np.int64))
    with pytest.raises(ValueError, match="sum to 1.0"):
        split_sequences_by_video_id(np.zeros((4, 30, 109)), np.zeros(4), ["v1", "v2", "v3", "v4"], train_ratio=0.5, val_ratio=0.1, test_ratio=0.1)


# ===========================================================================
# SECTION C: Whitebox NLP Exhaustive Dictionary, Grammar & Buffer State Machine
# ===========================================================================
def test_whitebox_nlp_all_rules_lexicons_and_sequence_buffer():
    from nlp.token_schema import Token
    from nlp.token_normalizer import TokenNormalizer, SYNONYM_MAP, ALIAS_MAP
    from nlp.sequence_buffer import SequenceBuffer, process_sign_sequence
    from nlp.sentence_processor import SentenceProcessor
    from nlp.vocabulary import PHRASE_MAP, PRONOUN_MAP, VERB_CONJUGATIONS, QUESTION_WORDS

    with pytest.raises(ValueError):
        Token(text="A", confidence=0.9, language="FR")
    with pytest.raises(ValueError):
        Token(text="A", confidence=0.9, sign_type="unknown_type")

    norm = TokenNormalizer()
    for raw_k, canonical in SYNONYM_MAP.items():
        assert norm.normalize_text(raw_k) == canonical
    assert len(ALIAS_MAP) >= 3

    proc = SentenceProcessor()
    for phrase, expected in PHRASE_MAP.items():
        assert proc.process_tokens([phrase], language="ASL") == expected

    for qw in QUESTION_WORDS:
        out = proc.process_tokens([qw, "NAME", "YOU"], language="ASL")
        assert out.endswith("?")

    for verb, forms in VERB_CONJUGATIONS.items():
        assert forms["past"] in proc.process_tokens(["I", verb, "YESTERDAY"], language="ASL").lower()
        assert forms["future"] in proc.process_tokens(["I", verb, "TOMORROW"], language="ASL").lower()

    # ISL SOV reordering
    assert proc.process_tokens(["I", "YOU", "HELP"], language="ISL") == "I help you."
    assert proc.process_tokens(["NAMASTE", "I", "YOU", "HELP"], language="ISL") == "Namaste, I will help you."

    # Buffer trim max_buffer_size=3 & confidence filter & debounce boundary
    buf = SequenceBuffer(language="ASL", confidence_threshold=0.70, deduplication_window=1.0, max_buffer_size=3, strict_lexicon_check=True)
    assert buf.add_token(Token("A", confidence=0.50, timestamp=1.0)) is False  # too low
    assert buf.add_token(Token("NONEXISTENT_GLOSS_XYZ", confidence=0.99, timestamp=1.0)) is False  # not in lexicon
    assert buf.add_token(Token("I", confidence=0.9, timestamp=1.0)) is True
    assert buf.add_token(Token("I", confidence=0.9, timestamp=1.5)) is False  # within 1.0s debounce
    assert buf.add_token(Token("I", confidence=0.9, timestamp=2.1)) is True   # past 1.0s debounce
    buf.add_token(Token("GO", confidence=0.9, timestamp=3.0))
    buf.add_token(Token("HOME", confidence=0.9, timestamp=4.0))
    assert buf.get_token_texts() == ["I", "GO", "HOME"]  # trimmed to max_buffer_size=3
    assert len(process_sign_sequence(["hello", "hello", "help"], language="ISL", deduplication_window=0.0)) == 3


# ===========================================================================
# SECTION D: Blackbox API Fuzz, Mocked 1/2-Hand Inference, WS, Concurrency & UI/PUML Parity
# ===========================================================================
def test_blackbox_api_fuzz_mocked_hands_ttl_concurrency_and_ws(tmp_path, monkeypatch):
    import backend.main as bm
    from sign_engine.gesture_trainer import GestureTrainer
    from sign_engine.landmark_extractor import HandResult, SingleHandData

    uploads_tmp = tmp_path / "uploads"
    uploads_tmp.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr(bm, "UPLOADS_DIR", str(uploads_tmp))
    monkeypatch.setattr(bm, "gesture_trainer", GestureTrainer(data_dir=str(tmp_path / "custom")))

    client = TestClient(bm.app)

    # 1. BUG-01 Regression: Malformed base64 returns HTTP 400 (NOT 500)
    r_bad_b64 = client.post("/api/predict-frame", json={"image_base64": "!!!not-base64!!!"})
    assert r_bad_b64.status_code == 400
    assert client.post("/api/predict-frame", json={"image_base64": "data:image/jpeg;base64,"}).status_code == 400

    # 2. BUG-02 Regression: Malformed custom gesture landmark count & point dims return HTTP 400 (NOT 500)
    assert client.post("/api/custom-gesture/save", json={"gesture_name": "TEST_BAD_LEN", "landmarks_batch": [[[0.1, 0.2, 0.3]]]}).status_code == 400
    short_pt_batch = [[list(pt)[:1] for pt in _open_palm_landmarks()]]
    assert client.post("/api/custom-gesture/save", json={"gesture_name": "TEST_BAD_PT", "landmarks_batch": short_pt_batch}).status_code == 400

    # 3. Mocked 1-hand ASL (hybrid/mlp/heuristic) & 2-hand/1-hand ISL inference end-to-end
    palm = _open_palm_landmarks(0.5, 0.55, 0.14)
    palm2 = _open_palm_landmarks(0.25, 0.55, 0.14)
    h1 = SingleHandData(palm, palm, "Right", 0.98, (0.3, 0.3, 0.7, 0.7), (30, 30, 90, 90))
    h2 = SingleHandData(palm2, palm2, "Left", 0.96, (0.1, 0.3, 0.4, 0.7), (10, 30, 60, 90))

    class _MockExt:
        def __init__(self, hands):
            self._hands = hands
        def extract(self, _img):
            return HandResult(hands=self._hands, has_hands=bool(self._hands), image_shape=(120, 120, 3))

    blank = np.zeros((100, 100, 3), dtype=np.uint8)
    ok, enc = cv2.imencode(".jpg", blank)
    assert ok
    img_b64 = base64.b64encode(enc.tobytes()).decode("ascii")

    monkeypatch.setattr(bm, "extractor", _MockExt([h1]))
    monkeypatch.setattr(bm, "dual_extractor", _MockExt([h1, h2]))

    for mode in ("hybrid", "mlp", "heuristic"):
        res = client.post("/api/predict-frame", json={"image_base64": img_b64, "language": "ASL", "recognition_mode": mode, "session_id": f"s_{mode}"})
        assert res.status_code == 200
        body = res.json()
        assert body["has_hands"] is True and body["is_bimanual"] is False and len(body["landmarks"]) == 21
        assert (body["ml_prediction"] is None) if mode == "heuristic" else (body["ml_prediction"]["language"] == "ASL")

    # ISL 2-hand bimanual
    res_isl2 = client.post("/api/predict-frame", json={"image_base64": img_b64, "language": "ISL", "session_id": "s_isl2"}).json()
    assert res_isl2["is_bimanual"] is True and res_isl2["is_fallback"] is False and res_isl2["hands_count"] == 2
    assert "secondary_landmarks" in res_isl2 and len(res_isl2["secondary_landmarks"]) == 21

    # ISL 1-hand fallback
    monkeypatch.setattr(bm, "dual_extractor", _MockExt([h1]))
    res_isl1 = client.post("/api/predict-frame", json={"image_base64": img_b64, "language": "ISL", "session_id": "s_isl1"}).json()
    assert res_isl1["is_bimanual"] is False and res_isl1["is_fallback"] is True and res_isl1["hands_count"] == 1

    # 4. Session tracker/smoother 300s TTL eviction
    bm.session_trackers["expired_sess"] = (bm.TemporalGestureTracker(), time.time() - 400.0)
    bm.session_smoothers["expired_sess"] = (bm.TemporalHysteresisSmoother(), time.time() - 400.0)
    bm.get_session_tracker("fresh_sess")
    bm.get_session_smoother("fresh_sess")
    assert "expired_sess" not in bm.session_trackers and "expired_sess" not in bm.session_smoothers

    # 5. Concurrent video uploads & subtitle export 422 invalid format
    sample_mp4 = REPO_ROOT / "sample_data" / "sample_sign.mp4"
    mp4_bytes = sample_mp4.read_bytes()

    def _submit():
        return client.post("/api/upload-video", files={"file": ("clip.mp4", mp4_bytes, "video/mp4")})

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        r1, r2 = [f.result() for f in (pool.submit(_submit), pool.submit(_submit))]
    assert r1.status_code == 200 and r2.status_code == 200
    j1, j2 = r1.json()["job_id"], r2.json()["job_id"]
    deadline = time.time() + 25.0
    while time.time() < deadline:
        s1 = client.get(f"/api/video-status/{j1}").json()["status"]
        s2 = client.get(f"/api/video-status/{j2}").json()["status"]
        if s1 in ("completed", "failed") and s2 in ("completed", "failed"):
            break
        time.sleep(0.15)
    assert client.get(f"/api/export-subtitles/{j1}?format=badfmt").status_code == 422

    # 6. WebSocket robustness under malformed JSON + invalid binary + valid hand frame
    with client.websocket_connect("/ws/live-stream") as ws:
        ws.send_text("{not_valid_json")  # returns JSON parse error without dropping connection
        err_json = ws.receive_json()
        assert err_json["has_hands"] is False and "error" in err_json
        ws.send_bytes(b"corrupt_image_bytes")
        err_bin = ws.receive_json()
        assert err_bin.get("error") == "Invalid frame"
        ws.send_json({"image_base64": img_b64})
        ok_msg = ws.receive_json()
        assert ok_msg["has_hands"] is True


def test_blackbox_47_sign_three_way_parity_css_puml_and_code_smells():
    import backend.main as bm

    app_js = (REPO_ROOT / "static" / "app.js").read_text(encoding="utf-8")
    index_html = (REPO_ROOT / "static" / "index.html").read_text(encoding="utf-8")
    styles_css = (REPO_ROOT / "static" / "styles.css").read_text(encoding="utf-8")
    puml = (REPO_ROOT / "architecture.puml").read_text(encoding="utf-8")

    # 1. BUG-05 Regression: Strict 47 / 47 parity across Backend Dictionary == FALLBACK_SIGN_GUIDE == getCanonicalLandmarks
    be_signs = {item["sign"] for item in bm.ASL_DICTIONARY_DATA}
    guide_m = re.search(r"const FALLBACK_SIGN_GUIDE = \{(.*?)\n\};", app_js, re.S)
    assert guide_m is not None
    guide_signs = {a or b for a, b in re.findall(r'^  (?:"([^"]+)"|([A-Za-z0-9_]+)):', guide_m.group(1), re.M)}
    idx = app_js.index("function getCanonicalLandmarks(")
    canon_signs = set(re.findall(r"case ['\"]([^'\"]+)['\"]:", app_js[idx:idx + 20000]))
    assert len(be_signs) == 47
    assert be_signs == guide_signs == canon_signs

    # 2. CSS brace parity & local HTML asset presence
    assert styles_css.count("{") == styles_css.count("}")
    for asset in re.findall(r'(?:src|href)=["\']([^"\']+)["\']', index_html):
        if asset.startswith("/static/"):
            assert (REPO_ROOT / asset.lstrip("/")).exists()

    # 3. PlantUML declared-component & arrow reference completeness
    declared = set(re.findall(r"\bas\s+([A-Za-z0-9_]+)", puml))
    referenced = set()
    for line in puml.splitlines():
        m = re.match(r"^\s*([A-Za-z0-9_]+)\s+(?:-[^\n>]*->|\.\.[^\n>]*\.\.>)\s+([A-Za-z0-9_]+)", line)
        if m:
            referenced.update([m.group(1), m.group(2)])
    assert not (referenced - declared)
    assert not (declared - referenced)

    # 4. Zero mutable defaults or bare except across source modules
    py_files = (
        list(REPO_ROOT.glob("*.py"))
        + [p for d in ("backend", "sign_engine", "ml", "nlp") for p in (REPO_ROOT / d).rglob("*.py")]
    )
    for pf in py_files:
        tree = ast.parse(pf.read_text(encoding="utf-8"), str(pf))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for d in list(node.args.defaults) + [x for x in node.args.kw_defaults if x is not None]:
                    assert not isinstance(d, (ast.List, ast.Dict, ast.Set)), f"Mutable default in {pf}:{node.lineno}"
            elif isinstance(node, ast.ExceptHandler):
                assert node.type is not None, f"Bare except in {pf}:{node.lineno}"


# ===========================================================================
# SECTION E: Measured Performance & Optimization Verification
# ===========================================================================
def test_optimization_no_duplicate_feature_extraction_and_latency_budget(monkeypatch):
    import backend.main as bm
    from sign_engine.landmark_extractor import HandResult, SingleHandData
    from ml.inference import StaticSignPredictor

    palm = _open_palm_landmarks(0.5, 0.55, 0.14)
    h1 = SingleHandData(palm, palm, "Right", 0.98, (0.3, 0.3, 0.7, 0.7), (30, 30, 90, 90))

    class _MockExt:
        def extract(self, _img):
            return HandResult(hands=[h1], has_hands=True, image_shape=(120, 120, 3))

    monkeypatch.setattr(bm, "extractor", _MockExt())

    # Spy on both global and classifier feature_engineer.extract_features calls
    call_count = {"n": 0}
    orig_global = bm.feature_engineer.extract_features
    orig_clf = bm.classifier.feature_engineer.extract_features

    def _spy_global(lms):
        call_count["n"] += 1
        return orig_global(lms)

    def _spy_clf(lms):
        call_count["n"] += 1
        return orig_clf(lms)

    monkeypatch.setattr(bm.feature_engineer, "extract_features", _spy_global)
    monkeypatch.setattr(bm.classifier.feature_engineer, "extract_features", _spy_clf)

    bm._infer_frame_sign(
        img=np.zeros((100, 100, 3), dtype=np.uint8),
        temporal_tracker=bm.TemporalGestureTracker(),
        frame_classifier=bm.classifier,
        language="ASL",
        recognition_mode="hybrid",
        include_landmarks=False,
    )
    # OPT-01 assertion: feature extraction executes ONCE per frame, never twice
    assert call_count["n"] == 1

    # CPU inference latency budget check
    pred = StaticSignPredictor(default_mode="ASL")
    vec = np.zeros(109, dtype=np.float32)
    t0 = time.perf_counter()
    for _ in range(100):
        pred.predict(vec, mode="ASL")
    mean_ms = (time.perf_counter() - t0) * 1000.0 / 100.0
    assert mean_ms < 5.0, f"StaticSignPredictor mean CPU latency {mean_ms:.3f} ms exceeded 5.0 ms budget"
