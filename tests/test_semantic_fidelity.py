"""
Integration Tests for Week 7 Sub-task 7.4 — Sentence-Level Semantic Fidelity (`evaluation/semantic_fidelity.py`).
"""

import json
import pathlib
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@pytest.mark.integration
def test_semantic_fidelity_evaluation_and_report(tmp_path):
    from evaluation.semantic_fidelity import evaluate_sentence_semantic_fidelity
    from nlp.sequence_buffer import SequenceBuffer
    from nlp.token_schema import Token

    out_path = tmp_path / "semantic_fidelity.json"
    report = evaluate_sentence_semantic_fidelity(seed=42, output_path=str(out_path))
    assert out_path.exists()

    parsed = json.loads(out_path.read_text(encoding="utf-8"))
    summary = parsed["summary"]
    assert summary["overall"]["exact_match_rate"] == 1.0
    assert summary["overall"]["noise_invariance_rate"] == 1.0
    assert summary["overall"]["concept_preservation_rate"] == 1.0
    assert summary["overall"]["hallucination_rate"] == 0.0
    assert summary["ASL"]["exact_match_rate"] == 1.0
    assert summary["ISL"]["exact_match_rate"] == 1.0
    assert summary["noisy_generator_smoke_passed"] is True
    assert summary["out_of_scope_hallucination_detected"] is False

    # Strict lexicon accepts shared question & grammar words while still rejecting unknown noise
    strict_asl = SequenceBuffer(language="ASL", strict_lexicon_check=True)
    assert strict_asl.add_token(Token("WHERE", 0.9, "ASL", "phrase", timestamp=1.0)) is True
    assert strict_asl.add_token(Token("WANT", 0.9, "ASL", "phrase", timestamp=2.5)) is True
    assert strict_asl.add_token(Token("XYZ_UNKNOWN", 0.9, "ASL", "phrase", timestamp=4.0)) is False

    strict_isl = SequenceBuffer(language="ISL", strict_lexicon_check=True)
    assert strict_isl.add_token(Token("WHO", 0.9, "ISL", "phrase", timestamp=1.0)) is True
    assert strict_isl.add_token(Token("NEED", 0.9, "ISL", "phrase", timestamp=2.5)) is True
    assert strict_isl.add_token(Token("WATER", 0.9, "ISL", "dynamic", timestamp=4.0)) is True

    checked_report = REPO_ROOT / "reports" / "semantic_fidelity_report.json"
    assert checked_report.exists()
    checked = json.loads(checked_report.read_text(encoding="utf-8"))
    assert checked["summary"]["overall"]["noise_invariance_rate"] == 1.0
