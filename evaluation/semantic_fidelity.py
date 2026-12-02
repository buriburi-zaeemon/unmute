"""
UNMUTE Sentence-Level Semantic Fidelity Evaluation (Week 7 Sub-task 7.4).

Evaluates whether converted English sentences preserve source ASL/ISL token intent
without hallucinations across:
1. Clean deterministic token streams (`MockTokenGenerator` + Track B dynamic/compound cases)
2. Noisy streams containing UNKNOWN control tokens, duplicate chatter, and low-confidence flicker
3. FastAPI `/api/process-sequence` HTTP contract alignment

Strictly reports controlled-vocabulary rule fidelity without claiming unrestricted open-domain
sign-language translation.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import os
import pathlib
import re
import sys
from typing import Any, Dict, List, Optional, Set, Tuple

from fastapi.testclient import TestClient

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from nlp.mock_generator import (
    ASL_MOCK_SCENARIOS,
    ISL_MOCK_SCENARIOS,
    MockScenario,
    MockTokenGenerator,
)
from nlp.sentence_processor import SentenceProcessor
from nlp.sequence_buffer import SequenceBuffer
from nlp.token_schema import Token
from sign_engine.sequence_buffer import BoundarySequenceBuffer


@dataclass(frozen=True)
class FidelityScenarioResult:
    name: str
    language: str
    category: str
    expected_sentence: str
    clean_output: str
    noisy_output: str
    api_output: str
    exact_match: bool
    noise_invariant: bool
    concept_preserved: bool
    hallucination_free: bool

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# Track B dynamic & compound scenarios supplementing Week 4 MockScenarios
_EXTRA_SCENARIOS: List[MockScenario] = [
    MockScenario(
        name="asl_dynamic_compound_greeting",
        language="ASL",
        tokens=[
            {"text": "HELLO", "confidence": 0.94, "sign_type": "dynamic"},
            {"text": "THANK YOU", "confidence": 0.91, "sign_type": "dynamic"},
        ],
        expected_clean_texts=["HELLO", "THANK YOU"],
        expected_sentence="Hello, thank you.",
        description="ASL dynamic compound greeting comma formatting.",
    ),
    MockScenario(
        name="asl_dynamic_please_help",
        language="ASL",
        tokens=[
            {"text": "PLEASE", "confidence": 0.90, "sign_type": "dynamic"},
            {"text": "HELP", "confidence": 0.93, "sign_type": "dynamic"},
        ],
        expected_clean_texts=["PLEASE", "HELP"],
        expected_sentence="Please help.",
        description="ASL dynamic polite request.",
    ),
    MockScenario(
        name="asl_dynamic_water_want",
        language="ASL",
        tokens=[
            {"text": "I", "confidence": 0.95, "sign_type": "letter"},
            {"text": "WANT", "confidence": 0.90, "sign_type": "phrase"},
            {"text": "WATER", "confidence": 0.92, "sign_type": "dynamic"},
        ],
        expected_clean_texts=["I", "WANT", "WATER"],
        expected_sentence="I want water.",
        description="ASL dynamic noun object WATER preservation.",
    ),
    MockScenario(
        name="isl_sov_water_want",
        language="ISL",
        tokens=[
            {"text": "I", "confidence": 0.93, "sign_type": "letter"},
            {"text": "WATER", "confidence": 0.91, "sign_type": "dynamic"},
            {"text": "WANT", "confidence": 0.92, "sign_type": "phrase"},
        ],
        expected_clean_texts=["I", "WATER", "WANT"],
        expected_sentence="I want water.",
        description="ISL SOV noun-object reordering (I WATER WANT -> I want water.).",
    ),
    MockScenario(
        name="isl_greeting_sov_water_need",
        language="ISL",
        tokens=[
            {"text": "NAMASTE", "confidence": 0.95, "sign_type": "dynamic"},
            {"text": "I", "confidence": 0.91, "sign_type": "letter"},
            {"text": "WATER", "confidence": 0.90, "sign_type": "dynamic"},
            {"text": "NEED", "confidence": 0.93, "sign_type": "phrase"},
        ],
        expected_clean_texts=["NAMASTE", "I", "WATER", "NEED"],
        expected_sentence="Namaste, I will need water.",
        description="ISL greeting + SOV noun-object modal inflection.",
    ),
]


def _word_set(text: str) -> Set[str]:
    return {w.lower() for w in re.findall(r"[A-Za-z]+", text)}


def _is_hallucination_free(actual: str, expected: str) -> bool:
    """
    True when every lexical word in `actual` matches the reference `expected` words
    (ensures deterministic grammar rules inject zero invented concepts).
    """
    actual_words = _word_set(actual)
    expected_words = _word_set(expected)
    return actual_words.issubset(expected_words)


def _evaluate_scenario(
    scenario: MockScenario,
    processor: SentenceProcessor,
    client: TestClient,
    seed: int = 42,
) -> FidelityScenarioResult:
    # 1. Clean buffer pass
    clean_buf = BoundarySequenceBuffer(
        language=scenario.language,
        confidence_threshold=0.55,
        deduplication_window=1.0,
    )
    for idx, item in enumerate(scenario.tokens):
        clean_buf.add_token(
            Token(
                text=str(item["text"]),
                confidence=float(item.get("confidence", 0.92)),
                language=scenario.language,
                sign_type=str(item.get("sign_type", "phrase")),
                timestamp=100.0 + idx * 1.2,
            )
        )
    clean_out = clean_buf.get_sentence()

    # 2. Noise-injected stream: inject UNKNOWN, sub-threshold flicker (<0.55), and duplicate <1.0s
    noisy_buf = SequenceBuffer(
        language=scenario.language,
        confidence_threshold=0.55,
        deduplication_window=1.0,
    )
    ts = 500.0
    noisy_buf.add_token(Token("UNKNOWN", 0.99, scenario.language, "control", timestamp=ts))
    ts += 0.2
    for item in scenario.tokens:
        noisy_buf.add_token(Token("FLICKER_NOISE", 0.25, scenario.language, "letter", timestamp=ts))
        ts += 0.1
        tok_txt = str(item["text"])
        tok_conf = float(item.get("confidence", 0.92))
        tok_type = str(item.get("sign_type", "phrase"))
        noisy_buf.add_token(Token(tok_txt, tok_conf, scenario.language, tok_type, timestamp=ts))
        # Immediate duplicate within 0.2s (< deduplication_window=1.0) should be suppressed
        noisy_buf.add_token(Token(tok_txt, tok_conf, scenario.language, tok_type, timestamp=ts + 0.2))
        ts += 1.2
    noisy_out = processor.process_buffer(noisy_buf)

    # 3. Live FastAPI `/api/process-sequence` HTTP contract check
    resp = client.post(
        "/api/process-sequence",
        json={"tokens": list(scenario.tokens), "language": scenario.language},
    )
    if resp.status_code != 200:
        raise RuntimeError(f"/api/process-sequence failed for {scenario.name}: {resp.text}")
    api_out = str(resp.json()["sentence"])

    # Verify core non-time-marker concepts survive transformation
    expected_concepts = _word_set(scenario.expected_sentence)
    clean_concepts = _word_set(clean_out)
    concept_preserved = bool(expected_concepts) and expected_concepts.issubset(clean_concepts)

    category = "mock_scenario"
    if scenario.name.startswith(("asl_dynamic", "isl_sov", "isl_greeting")):
        category = "dynamic_compound_extension"

    return FidelityScenarioResult(
        name=scenario.name,
        language=scenario.language,
        category=category,
        expected_sentence=scenario.expected_sentence,
        clean_output=clean_out,
        noisy_output=noisy_out,
        api_output=api_out,
        exact_match=(clean_out == scenario.expected_sentence and api_out == scenario.expected_sentence),
        noise_invariant=(noisy_out == scenario.expected_sentence),
        concept_preserved=concept_preserved,
        hallucination_free=_is_hallucination_free(clean_out, scenario.expected_sentence)
        and _is_hallucination_free(noisy_out, scenario.expected_sentence),
    )


def evaluate_out_of_scope_boundaries(processor: SentenceProcessor) -> Dict[str, Any]:
    """
    Document behavior on patterns outside controlled grammar rules (no hallucinations / no crashes),
    verifying literal fallback ordering limits.
    """
    cases = [
        ("ASL", ["YESTERDAY", "CAT", "SLEEP"], "Unknown lexicon tokens pass through deterministically without hallucination."),
        ("ISL", ["WHAT", "HOME", "WATER"], "Multi-noun ISL sequence preserves words without crash."),
    ]
    results = []
    for lang, words, note in cases:
        out = processor.process_tokens(words, language=lang)
        expected_vocab = {w.lower() for w in words}
        out_words = _word_set(out)
        results.append({
            "language": lang,
            "input_tokens": words,
            "output_sentence": out,
            "all_output_words_from_source": out_words.issubset(expected_vocab),
            "note": note,
        })
    return {"cases": results, "hallucination_detected": any(not c["all_output_words_from_source"] for c in results)}


def _aggregate_language_metrics(items: List[FidelityScenarioResult]) -> Dict[str, Any]:
    total = len(items)
    if total == 0:
        return {"count": 0}
    return {
        "count": total,
        "exact_match_rate": round(sum(1 for r in items if r.exact_match) / total, 4),
        "noise_invariance_rate": round(sum(1 for r in items if r.noise_invariant) / total, 4),
        "concept_preservation_rate": round(sum(1 for r in items if r.concept_preserved) / total, 4),
        "hallucination_rate": round(sum(0 if r.hallucination_free else 1 for r in items) / total, 4),
    }


def evaluate_sentence_semantic_fidelity(
    seed: int = 42,
    output_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute complete ASL and ISL sentence-level semantic fidelity evaluation."""
    import backend.main as bm

    processor = SentenceProcessor()
    client = TestClient(bm.app)
    scenarios: List[MockScenario] = (
        list(ASL_MOCK_SCENARIOS.values())
        + list(ISL_MOCK_SCENARIOS.values())
        + list(_EXTRA_SCENARIOS)
    )

    scenario_results = [_evaluate_scenario(sc, processor, client, seed=seed) for sc in scenarios]

    # Also verify MockTokenGenerator random noisy stream across ASL & ISL scenarios
    gen = MockTokenGenerator(seed=seed)
    gen_asl_tokens = gen.generate_sequence(language="ASL", scenario_name="past_tense_commute", include_noise=True)
    gen_isl_tokens = gen.generate_sequence(language="ISL", scenario_name="namaste_sov_help", include_noise=True)
    asl_buf = SequenceBuffer(language="ASL", confidence_threshold=0.55, deduplication_window=1.0)
    isl_buf = SequenceBuffer(language="ISL", confidence_threshold=0.55, deduplication_window=1.0)
    for t in gen_asl_tokens:
        asl_buf.add_token(t)
    for t in gen_isl_tokens:
        isl_buf.add_token(t)
    noisy_stream_smoke = {
        "asl_stream_sentence": processor.process_buffer(asl_buf),
        "isl_stream_sentence": processor.process_buffer(isl_buf),
        "asl_matches": processor.process_buffer(asl_buf) == "I went home yesterday.",
        "isl_matches": processor.process_buffer(isl_buf) == "Namaste, I will help you.",
    }

    asl_items = [r for r in scenario_results if r.language == "ASL"]
    isl_items = [r for r in scenario_results if r.language == "ISL"]
    boundary_checks = evaluate_out_of_scope_boundaries(processor)

    report = {
        "metadata": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seed": seed,
            "total_scenarios": len(scenario_results),
            "controlled_vocabulary_scope": True,
        },
        "provenance_and_limits": (
            "Evaluates deterministic NLP rule transformation fidelity across curated ASL Topic-Comment "
            "and ISL SOV controlled-vocabulary token sequences (clean, noisy, and REST API). "
            "Does not claim open-ended unconstrained sign-language machine translation."
        ),
        "summary": {
            "overall": _aggregate_language_metrics(scenario_results),
            "ASL": _aggregate_language_metrics(asl_items),
            "ISL": _aggregate_language_metrics(isl_items),
            "noisy_generator_smoke_passed": bool(
                noisy_stream_smoke["asl_matches"] and noisy_stream_smoke["isl_matches"]
            ),
            "out_of_scope_hallucination_detected": boundary_checks["hallucination_detected"],
        },
        "noisy_generator_smoke": noisy_stream_smoke,
        "out_of_scope_boundary_checks": boundary_checks,
        "scenarios": [r.to_dict() for r in scenario_results],
    }

    if output_path:
        out = pathlib.Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="UNMUTE Sentence-Level Semantic Fidelity Evaluation (Sub-task 7.4)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default="reports/semantic_fidelity_report.json")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    data = evaluate_sentence_semantic_fidelity(seed=args.seed, output_path=args.output)
    ov = data["summary"]["overall"]
    print(
        f"Semantic fidelity -> {args.output} | Scenarios={ov['count']} | "
        f"Exact={ov['exact_match_rate']} | NoiseInv={ov['noise_invariance_rate']} | "
        f"ConceptPreserved={ov['concept_preservation_rate']} | Hallucination={ov['hallucination_rate']}"
    )
