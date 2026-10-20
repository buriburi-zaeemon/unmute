"""
Unit tests for UNMUTE Unified Static Sign Inference Pipeline (Week 6).
Covers factory loading, device selection, strict 109/228 feature validation,
ISL single-hand fallback, confidence thresholding, and Token integration.
"""

import os
import sys
import numpy as np
import pytest
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from ml.data.labels import SignLanguage, SignType, get_classes
from ml.inference import (
    ASL_FEATURE_DIM,
    DEFAULT_CONFIDENCE_THRESHOLD,
    ISL_FEATURE_DIM,
    UNKNOWN_TOKEN,
    StaticSignPredictor,
    adapt_single_hand_to_dual,
    create_predictor,
    map_sign_type_for_token,
)
from ml.models.static_mlp import StaticASL_MLP, StaticISL_MLP
from nlp.token_schema import Token


def _make_sample_hand(offset_x: float = 0.0):
    pts = [(0.50 + offset_x, 0.82, 0.0)]
    for finger_idx in range(5):
        bx = 0.40 + offset_x + finger_idx * 0.05
        pts.extend([
            (bx, 0.65, 0.0),
            (bx, 0.50, 0.0),
            (bx, 0.35, 0.0),
            (bx, 0.20, 0.0),
        ])
    return pts


@pytest.fixture
def temp_predictor(tmp_path):
    """Build deterministic ASL and ISL checkpoints inside a temporary workspace."""
    asl_ckpt = str(tmp_path / "asl_test.pt")
    isl_ckpt = str(tmp_path / "isl_test.pt")

    asl_model = StaticASL_MLP(use_residual=True)
    isl_model = StaticISL_MLP(use_residual=True)
    asl_model.save_checkpoint(asl_ckpt, metadata={"epoch": 1})
    isl_model.save_checkpoint(isl_ckpt, metadata={"epoch": 1})

    return StaticSignPredictor(
        asl_checkpoint=asl_ckpt,
        isl_checkpoint=isl_ckpt,
        confidence_threshold=DEFAULT_CONFIDENCE_THRESHOLD,
        device="cpu",
    )


def test_factory_loading_and_device_selection(temp_predictor):
    assert temp_predictor.device == torch.device("cpu")
    assert temp_predictor.is_loaded("ASL")
    assert temp_predictor.is_loaded("ISL")

    predictor_factory = create_predictor(lazy_load=True, device="cpu")
    assert isinstance(predictor_factory, StaticSignPredictor)
    assert not predictor_factory.is_loaded("ASL")


def test_missing_checkpoint_raises_clear_error(tmp_path):
    predictor = StaticSignPredictor(
        asl_checkpoint=str(tmp_path / "missing_asl.pt"),
        isl_checkpoint=str(tmp_path / "missing_isl.pt"),
        lazy_load=True,
    )
    with pytest.raises(FileNotFoundError):
        predictor.predict(np.zeros(ASL_FEATURE_DIM, dtype=np.float32), mode="ASL")


def test_asl_and_isl_predict_proba_distribution(temp_predictor):
    asl_probs = temp_predictor.predict_proba(np.random.randn(ASL_FEATURE_DIM), mode="ASL")
    assert len(asl_probs) == len(get_classes(SignLanguage.ASL))
    assert np.isclose(sum(asl_probs.values()), 1.0, atol=1e-4)

    isl_probs = temp_predictor.predict_proba(np.random.randn(ISL_FEATURE_DIM), mode="ISL")
    assert len(isl_probs) == len(get_classes(SignLanguage.ISL))
    assert np.isclose(sum(isl_probs.values()), 1.0, atol=1e-4)


def test_strict_feature_validation_rejects_bad_inputs(temp_predictor):
    with pytest.raises(ValueError, match="109"):
        temp_predictor.predict(np.zeros(80, dtype=np.float32), mode="ASL")

    with pytest.raises(ValueError, match="228"):
        temp_predictor.predict(np.zeros(ASL_FEATURE_DIM, dtype=np.float32), mode="ISL", allow_single_hand_fallback=False)

    nan_vec = np.zeros(ASL_FEATURE_DIM, dtype=np.float32)
    nan_vec[5] = np.nan
    with pytest.raises(ValueError, match="NaN or Inf"):
        temp_predictor.predict(nan_vec, mode="ASL")

    with pytest.raises(ValueError, match="Unsupported sign language mode"):
        temp_predictor.set_mode("BSL")


def test_isl_single_hand_fallback_adapter(temp_predictor):
    primary = np.random.randn(ASL_FEATURE_DIM).astype(np.float32)
    adapted = adapt_single_hand_to_dual(primary)
    assert adapted.shape == (1, ISL_FEATURE_DIM)
    assert torch.allclose(adapted[0, ASL_FEATURE_DIM:], torch.zeros(ASL_FEATURE_DIM + 10))

    res = temp_predictor.predict(primary, mode="ISL", allow_single_hand_fallback=True)
    assert res.language == "ISL"
    assert res.is_fallback is True

    res_dual = temp_predictor.predict(np.random.randn(ISL_FEATURE_DIM), mode="ISL")
    assert res_dual.is_fallback is False


def test_confidence_thresholding_and_unknown_rejection(temp_predictor):
    feat = np.random.randn(ASL_FEATURE_DIM).astype(np.float32)

    rejected = temp_predictor.predict(feat, mode="ASL", threshold=0.9999, top_k=3)
    assert rejected.predicted_sign == UNKNOWN_TOKEN
    assert rejected.is_confident is False
    assert rejected.raw_predicted_sign in get_classes(SignLanguage.ASL)
    assert len(rejected.top_predictions) == 3

    accepted = temp_predictor.predict(feat, mode="ASL", threshold=0.0, top_k=3)
    assert accepted.predicted_sign == accepted.raw_predicted_sign
    assert accepted.is_confident is True


def test_predict_from_landmarks_and_nlp_token_adapter(temp_predictor):
    assert map_sign_type_for_token(SignType.STATIC_PHRASE) == "phrase"
    assert map_sign_type_for_token(SignType.LETTER) == "letter"
    assert map_sign_type_for_token(SignType.UNKNOWN) == "control"

    p_hand = _make_sample_hand(0.0)
    s_hand = _make_sample_hand(-0.2)

    res_asl = temp_predictor.predict_from_landmarks(p_hand, mode="ASL", threshold=0.0)
    assert res_asl.is_fallback is False
    token_asl = Token.from_dict(res_asl.to_token_dict())
    assert token_asl.language == "ASL"

    res_isl_single = temp_predictor.predict_from_landmarks(p_hand, secondary_landmarks=None, mode="ISL", threshold=0.0)
    assert res_isl_single.is_fallback is True

    res_isl_dual = temp_predictor.predict_from_landmarks(p_hand, secondary_landmarks=s_hand, mode="ISL", threshold=0.0)
    assert res_isl_dual.is_fallback is False
    token_isl = Token.from_dict(res_isl_dual.to_token_dict())
    assert token_isl.language == "ISL"
