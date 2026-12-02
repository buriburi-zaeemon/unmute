"""
Week 6 Sub-task 6.4 — Software Correctness vs Model Accuracy Separation Tests.

Verifies:
1. All test modules under `tests/` map cleanly into mutually exclusive
   (`unit`, `integration`, `model_eval`) categories enforced via `pytest.ini`
   (`--strict-markers`) and `tests/conftest.py`.
2. NLP, SequenceBuffer, BoundarySequenceBuffer, and FastAPI software pipeline
   correctness remain 100% functional and deterministic when ML checkpoints
   (`static_predictor`, `dynamic_model_loader`) are absent, unloaded, or emit
   low-confidence / `"UNKNOWN"` chatter.
3. Held-out ML accuracy metrics stay owned by `ml/` evaluation modules/reports,
   never conflated with software correctness assertions.
"""

import base64
import json
import pathlib
import sys

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@pytest.mark.unit
def test_every_test_module_classified_and_separated():
    from tests.conftest import (
        CATEGORY_MARKERS,
        MODULE_DEFAULT_CATEGORY,
        classify_test_nodeid,
    )

    pytest_ini = (REPO_ROOT / "pytest.ini").read_text(encoding="utf-8")
    assert "--strict-markers" in pytest_ini
    for marker_name in CATEGORY_MARKERS:
        assert f"{marker_name}:" in pytest_ini

    test_files = sorted(p.name for p in (REPO_ROOT / "tests").glob("test_*.py"))
    unmapped = [name for name in test_files if name not in MODULE_DEFAULT_CATEGORY]
    assert not unmapped, f"Unclassified test modules missing from conftest mapping: {unmapped}"

    # Verify strict ownership separation between software/NLP suites and ML evaluation suites
    ml_eval_modules = {
        "test_ml_data.py",
        "test_static_mlp.py",
        "test_evaluation.py",
        "test_robustness.py",
        "test_dynamic_ml.py",
    }
    software_modules = {
        "test_nlp_week2.py",
        "test_nlp_week3.py",
        "test_nlp_week4.py",
        "test_mock_generator.py",
        "test_speech_alignment.py",
        "test_backend.py",
    }
    for name in ml_eval_modules:
        assert MODULE_DEFAULT_CATEGORY[name] == "model_eval"
    for name in software_modules:
        assert MODULE_DEFAULT_CATEGORY[name] in ("unit", "integration")

    # Verify mixed-file overrides route ML accuracy checks away from unit/integration runs
    assert classify_test_nodeid("tests/test_dynamic_integration.py::test_boundary_sequence_buffer_x") == "unit"
    assert classify_test_nodeid("tests/test_dynamic_integration.py::test_dynamic_model_loader_x") == "model_eval"
    assert classify_test_nodeid("tests/test_dynamic_integration.py::test_backend_dynamic_x") == "integration"


@pytest.mark.unit
def test_nlp_software_pipeline_decoupled_from_model_accuracy():
    from nlp.sentence_processor import SentenceProcessor
    from nlp.sequence_buffer import SequenceBuffer
    from nlp.token_schema import Token
    from sign_engine.sequence_buffer import BoundarySequenceBuffer

    processor = SentenceProcessor()

    # ASL stream polluted by low-confidence (0.22), UNKNOWN, and duplicate chatter
    asl_buf = SequenceBuffer(language="ASL", confidence_threshold=0.55, deduplication_window=1.0)
    noisy_asl = [
        Token("UNKNOWN", confidence=0.95, language="ASL", sign_type="control", timestamp=1.0),
        Token("BAD_NOISE", confidence=0.22, language="ASL", sign_type="letter", timestamp=1.1),
        Token("I", confidence=0.90, language="ASL", sign_type="letter", timestamp=1.2),
        Token("I", confidence=0.91, language="ASL", sign_type="letter", timestamp=1.4),  # duplicate <1.0s
        Token("GO", confidence=0.88, language="ASL", sign_type="phrase", timestamp=2.5),
        Token("HOME", confidence=0.92, language="ASL", sign_type="phrase", timestamp=3.7),
        Token("YESTERDAY", confidence=0.90, language="ASL", sign_type="phrase", timestamp=4.9),
    ]
    for tok in noisy_asl:
        asl_buf.add_token(tok)
    assert processor.process_buffer(asl_buf) == "I went home yesterday."

    # ISL stream with noun object & cultural greeting
    isl_buf = BoundarySequenceBuffer(language="ISL", confidence_threshold=0.55, deduplication_window=1.0)
    for idx, word in enumerate(("NAMASTE", "I", "WATER", "NEED")):
        isl_buf.add_token(
            Token(word, confidence=0.89, language="ISL", sign_type="dynamic" if word == "WATER" else "phrase", timestamp=10.0 + idx * 1.2)
        )
    assert isl_buf.get_sentence() == "Namaste, I will need water."


@pytest.mark.integration
def test_backend_pipeline_integrity_independent_of_ml_weights(monkeypatch):
    import backend.main as bm

    class _UnloadedDynamicLoader:
        def is_loaded(self, _language: str = "ASL") -> bool:
            return False

        def get_model(self, _language: str = "ASL"):
            return None

    monkeypatch.setattr(bm, "static_predictor", None)
    monkeypatch.setattr(bm, "dynamic_model_loader", _UnloadedDynamicLoader())

    client = TestClient(bm.app)
    status_res = client.get("/api/status")
    assert status_res.status_code == 200
    ml_flags = status_res.json()["ml_models_loaded"]
    assert ml_flags["asl_mlp"] is False
    assert ml_flags["isl_mlp"] is False
    assert ml_flags["asl_dynamic_lstm"] is False
    assert ml_flags["isl_dynamic_lstm"] is False

    # Sequence NLP endpoint operates purely on structured software contracts without ML models
    seq_res = client.post(
        "/api/process-sequence",
        json={"tokens": ["NAMASTE", "I", "YOU", "HELP"], "language": "ISL"},
    )
    assert seq_res.status_code == 200
    assert seq_res.json()["sentence"] == "Namaste, I will help you."

    # Frame endpoint handles blank images & invalid language validation cleanly without ML weights
    blank = np.zeros((64, 64, 3), dtype=np.uint8)
    ok, enc = cv2.imencode(".jpg", blank)
    assert ok
    b64 = base64.b64encode(enc.tobytes()).decode("ascii")

    frame_res = client.post(
        "/api/predict-frame",
        json={"image_base64": b64, "language": "ASL", "recognition_mode": "hybrid", "session_id": "sep_test_s1"},
    )
    assert frame_res.status_code == 200
    assert frame_res.json()["has_hands"] is False

    bad_lang = client.post("/api/predict-frame", json={"image_base64": b64, "language": "ES"})
    assert bad_lang.status_code == 400


@pytest.mark.integration
def test_model_eval_reports_remain_separate_from_software_contracts():
    report_files = [
        REPO_ROOT / "reports" / "asl_evaluation_report.json",
        REPO_ROOT / "reports" / "isl_evaluation_report.json",
        REPO_ROOT / "reports" / "asl_dynamic_evaluation_report.json",
        REPO_ROOT / "reports" / "isl_dynamic_evaluation_report.json",
    ]
    for rpt_path in report_files:
        assert rpt_path.exists(), f"Missing ML evaluation report: {rpt_path}"
        data = json.loads(rpt_path.read_text(encoding="utf-8"))
        # ML evaluation artifacts capture classifier accuracy/F1 metrics (distinct from software contracts)
        assert any(k in data for k in ("overall_accuracy", "accuracy", "test_accuracy"))
