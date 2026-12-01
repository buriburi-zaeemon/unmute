"""
Unit Tests for MockTokenGenerator Harness (Week 4 - Sub-task 4.3).
Validates deterministic ASL and ISL mock sequence generation, noise injection
(UNKNOWN control tokens, duplicate chatter, low-confidence frames), and
compatibility with SequenceBuffer, SentenceProcessor, and /api/process-sequence.
"""

import os
import sys

import pytest
from fastapi.testclient import TestClient

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from backend.main import app
from nlp import (
    ASL_MOCK_SCENARIOS,
    ISL_MOCK_SCENARIOS,
    MockTokenGenerator,
    SentenceProcessor,
    SequenceBuffer,
    Token,
)


def test_mock_generator_scenario_catalog_and_validation():
    gen = MockTokenGenerator(seed=123)
    assert gen.is_mock is True

    asl_scenarios = gen.list_scenarios("ASL")
    isl_scenarios = gen.list_scenarios("ISL")
    assert len(asl_scenarios) == len(ASL_MOCK_SCENARIOS) >= 4
    assert len(isl_scenarios) == len(ISL_MOCK_SCENARIOS) >= 3
    assert all(sc.is_mock is True for sc in gen.list_scenarios())

    with pytest.raises(ValueError, match="Unsupported language"):
        gen.get_scenario(language="FR")

    with pytest.raises(ValueError, match="Unknown ASL mock scenario"):
        gen.get_scenario(language="ASL", scenario_name="nonexistent")


def test_mock_generator_noisy_streams_filter_cleanly_through_sequence_buffer():
    gen = MockTokenGenerator(seed=7)
    proc = SentenceProcessor()

    for sc in gen.list_scenarios():
        noisy_stream = gen.generate_sequence(
            language=sc.language,
            scenario_name=sc.name,
            include_noise=True,
            step_seconds=1.5,
        )
        assert len(noisy_stream) > len(sc.expected_clean_texts)
        assert any(t.text == "UNKNOWN" and t.sign_type == "control" for t in noisy_stream)

        buf = SequenceBuffer(
            language=sc.language,
            confidence_threshold=0.55,
            deduplication_window=1.0,
            strict_lexicon_check=False,
        )
        for tok in noisy_stream:
            buf.add_token(tok)

        assert buf.get_token_texts() == sc.expected_clean_texts
        assert proc.process_buffer(buf) == sc.expected_sentence


def test_mock_generator_token_dicts_and_stream_compatibility():
    gen = MockTokenGenerator(seed=99)
    client = TestClient(app)

    for sc in gen.list_scenarios():
        payload = gen.build_api_payload(language=sc.language, scenario_name=sc.name)
        assert payload["is_mock"] is True
        # Ensure dicts roundtrip through Token.from_dict() cleanly
        roundtripped = [Token.from_dict(d) for d in payload["tokens"]]
        assert len(roundtripped) == len(payload["tokens"])

        res = client.post(
            "/api/process-sequence",
            json={"tokens": payload["tokens"], "language": payload["language"]},
        )
        assert res.status_code == 200
        data = res.json()
        assert data["token_texts"] == sc.expected_clean_texts
        assert data["sentence"] == sc.expected_sentence

    streamed = list(gen.stream_tokens(language="ISL", scenario_name="namaste_sov_help", include_noise=False))
    assert len(streamed) == 4
    assert streamed[0].language == "ISL"
