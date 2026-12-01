"""
Mock Sign-Token Generator Harness for UNMUTE (Week 4 - Sub-task 4.3).

Generates clearly labelled synthetic/mock ASL and ISL token streams—including
realistic duplicate chatter, low-confidence noise, UNKNOWN control tokens, and
synonym variants—so SequenceBuffer, SentenceProcessor, and FastAPI endpoints
can be tested independently of live webcam ML models.

IMPORTANT: Outputs are synthetic mock streams strictly for software pipeline
testing. They never represent real AI/ML recognition accuracy metrics.
"""

from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional
import random
import time

from nlp.token_schema import Token


@dataclass(frozen=True)
class MockScenario:
    """Definition of a deterministic mock sign-language sequence scenario."""

    name: str
    language: str
    tokens: List[Dict[str, Any]]
    expected_clean_texts: List[str]
    expected_sentence: str
    description: str
    is_mock: bool = True


ASL_MOCK_SCENARIOS: Dict[str, MockScenario] = {
    "past_tense_commute": MockScenario(
        name="past_tense_commute",
        language="ASL",
        tokens=[
            {"text": "I", "confidence": 0.94, "sign_type": "letter"},
            {"text": "GO", "confidence": 0.91, "sign_type": "phrase"},
            {"text": "HOME", "confidence": 0.89, "sign_type": "phrase"},
            {"text": "YESTERDAY", "confidence": 0.93, "sign_type": "phrase"},
        ],
        expected_clean_texts=["I", "GO", "HOME", "YESTERDAY"],
        expected_sentence="I went home yesterday.",
        description="ASL past-tense topic-time sequence converting GO -> went.",
    ),
    "future_tense_help": MockScenario(
        name="future_tense_help",
        language="ASL",
        tokens=[
            {"text": "I", "confidence": 0.95, "sign_type": "letter"},
            {"text": "HELP", "confidence": 0.90, "sign_type": "phrase"},
            {"text": "YOU", "confidence": 0.92, "sign_type": "phrase"},
            {"text": "TOMORROW", "confidence": 0.91, "sign_type": "phrase"},
        ],
        expected_clean_texts=["I", "HELP", "YOU", "TOMORROW"],
        expected_sentence="I will help you tomorrow.",
        description="ASL future-tense sequence converting HELP -> will help.",
    ),
    "question_location": MockScenario(
        name="question_location",
        language="ASL",
        tokens=[
            {"text": "WHERE", "confidence": 0.88, "sign_type": "phrase"},
            {"text": "YOU", "confidence": 0.92, "sign_type": "phrase"},
            {"text": "GO", "confidence": 0.90, "sign_type": "phrase"},
        ],
        expected_clean_texts=["WHERE", "YOU", "GO"],
        expected_sentence="Where you go?",
        description="ASL interrogative sequence ending with question punctuation.",
    ),
    "greeting_and_affection": MockScenario(
        name="greeting_and_affection",
        language="ASL",
        tokens=[
            {"text": "hi", "confidence": 0.92, "sign_type": "dynamic"},
        ],
        expected_clean_texts=["HELLO"],
        expected_sentence="Hello.",
        description="ASL synonym normalization from 'hi' to canonical 'HELLO'.",
    ),
    "static_phrase_ily": MockScenario(
        name="static_phrase_ily",
        language="ASL",
        tokens=[
            {"text": "ily", "confidence": 0.96, "sign_type": "phrase"},
        ],
        expected_clean_texts=["I LOVE YOU"],
        expected_sentence="I love you.",
        description="ASL static phrase synonym mapping ('ily' -> 'I LOVE YOU').",
    ),
}

ISL_MOCK_SCENARIOS: Dict[str, MockScenario] = {
    "namaste_sov_help": MockScenario(
        name="namaste_sov_help",
        language="ISL",
        tokens=[
            {"text": "namaskar", "confidence": 0.93, "sign_type": "phrase"},
            {"text": "I", "confidence": 0.91, "sign_type": "letter"},
            {"text": "YOU", "confidence": 0.89, "sign_type": "phrase"},
            {"text": "HELP", "confidence": 0.94, "sign_type": "dynamic"},
        ],
        expected_clean_texts=["NAMASTE", "I", "YOU", "HELP"],
        expected_sentence="Namaste, I will help you.",
        description="ISL cultural greeting with Subject-Object-Verb reordering.",
    ),
    "sov_direct_help": MockScenario(
        name="sov_direct_help",
        language="ISL",
        tokens=[
            {"text": "I", "confidence": 0.92, "sign_type": "letter"},
            {"text": "YOU", "confidence": 0.90, "sign_type": "phrase"},
            {"text": "HELP", "confidence": 0.95, "sign_type": "dynamic"},
        ],
        expected_clean_texts=["I", "YOU", "HELP"],
        expected_sentence="I help you.",
        description="ISL bimanual SOV sequence reordered to SVO.",
    ),
    "isl_thank_you": MockScenario(
        name="isl_thank_you",
        language="ISL",
        tokens=[
            {"text": "thanks", "confidence": 0.94, "sign_type": "dynamic"},
        ],
        expected_clean_texts=["THANK YOU"],
        expected_sentence="Thank you.",
        description="ISL greeting synonym mapping ('thanks' -> 'THANK YOU').",
    ),
    "isl_question_who": MockScenario(
        name="isl_question_who",
        language="ISL",
        tokens=[
            {"text": "WHO", "confidence": 0.89, "sign_type": "phrase"},
            {"text": "YOU", "confidence": 0.91, "sign_type": "phrase"},
        ],
        expected_clean_texts=["WHO", "YOU"],
        expected_sentence="Who you?",
        description="ISL interrogative sequence ending with '?'.",
    ),
}


class MockTokenGenerator:
    """
    Deterministic mock sign-token generator for ASL and ISL integration testing.

    Generates sequences of `nlp.token_schema.Token` objects or dictionaries matching
    `StaticPredictionResult.to_token_dict()`, with optional realistic recognition noise
    (duplicate frames within debounce window, sub-threshold flicker, UNKNOWN tokens).
    """

    def __init__(self, seed: int = 42, base_timestamp: float = 1700000000.0):
        self.seed = seed
        self.base_timestamp = float(base_timestamp)
        self._rng = random.Random(seed)
        self.is_mock: bool = True

    @staticmethod
    def _validate_language(language: str) -> str:
        lang = str(language or "ASL").strip().upper()
        if lang not in ("ASL", "ISL"):
            raise ValueError(f"Unsupported language '{language}'. Expected 'ASL' or 'ISL'.")
        return lang

    @classmethod
    def list_scenarios(cls, language: Optional[str] = None) -> List[MockScenario]:
        """List available mock test scenarios for ASL, ISL, or both."""
        if language is None:
            return list(ASL_MOCK_SCENARIOS.values()) + list(ISL_MOCK_SCENARIOS.values())
        lang = cls._validate_language(language)
        catalog = ASL_MOCK_SCENARIOS if lang == "ASL" else ISL_MOCK_SCENARIOS
        return list(catalog.values())

    @classmethod
    def get_scenario(cls, language: str = "ASL", scenario_name: Optional[str] = None) -> MockScenario:
        """Retrieve a specific mock scenario or the default scenario for the language."""
        lang = cls._validate_language(language)
        catalog = ASL_MOCK_SCENARIOS if lang == "ASL" else ISL_MOCK_SCENARIOS
        if scenario_name is None:
            return next(iter(catalog.values()))
        if scenario_name not in catalog:
            available = ", ".join(sorted(catalog.keys()))
            raise ValueError(f"Unknown {lang} mock scenario '{scenario_name}'. Available: {available}")
        return catalog[scenario_name]

    def generate_sequence(
        self,
        language: str = "ASL",
        scenario_name: Optional[str] = None,
        include_noise: bool = False,
        step_seconds: float = 1.5,
        start_timestamp: Optional[float] = None,
    ) -> List[Token]:
        """
        Generate a deterministic sequence of `Token` objects for a language scenario.

        Args:
            language: "ASL" or "ISL".
            scenario_name: Scenario key from `list_scenarios()`; defaults to first scenario.
            include_noise: When True, injects realistic recognition noise:
                - UNKNOWN control frame (`confidence<=0.42`, `sign_type="control"`)
                - Low-confidence transient flicker (`confidence=0.32`)
                - Consecutive duplicate chatter frame (`+0.20s` inside 1.0s debounce window)
            step_seconds: Elapsed seconds between distinct genuine signs (default `1.5s` > 1.0s debounce).
            start_timestamp: Optional epoch start time (defaults to `base_timestamp`).
        """
        scenario = self.get_scenario(language=language, scenario_name=scenario_name)
        lang = scenario.language
        t_cursor = float(start_timestamp if start_timestamp is not None else self.base_timestamp)

        stream: List[Token] = []
        for idx, spec in enumerate(scenario.tokens):
            if include_noise and idx == 0:
                stream.append(
                    Token(
                        text="UNKNOWN",
                        confidence=round(self._rng.uniform(0.25, 0.42), 4),
                        language=lang,
                        sign_type="control",
                        timestamp=t_cursor,
                    )
                )
                t_cursor += 0.25

            primary_tok = Token(
                text=spec["text"],
                confidence=float(spec["confidence"]),
                language=lang,
                sign_type=spec.get("sign_type", "letter"),
                timestamp=t_cursor,
            )
            stream.append(primary_tok)

            if include_noise:
                stream.append(
                    Token(
                        text=spec["text"],
                        confidence=float(spec["confidence"]),
                        language=lang,
                        sign_type=spec.get("sign_type", "letter"),
                        timestamp=t_cursor + 0.20,
                    )
                )
                if idx == 0 and len(scenario.tokens) > 1:
                    stream.append(
                        Token(
                            text="H",
                            confidence=0.32,
                            language=lang,
                            sign_type="letter",
                            timestamp=t_cursor + 0.45,
                        )
                    )

            t_cursor += max(0.05, float(step_seconds))

        return stream

    def generate_token_dicts(
        self,
        language: str = "ASL",
        scenario_name: Optional[str] = None,
        include_noise: bool = False,
        step_seconds: float = 1.5,
        start_timestamp: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """
        Generate serialized token dictionaries matching Contributor 1's `to_token_dict()`
        contract (`text`, `confidence`, `language`, `sign_type`, `timestamp`).
        """
        tokens = self.generate_sequence(
            language=language,
            scenario_name=scenario_name,
            include_noise=include_noise,
            step_seconds=step_seconds,
            start_timestamp=start_timestamp,
        )
        return [tok.to_dict() for tok in tokens]

    def build_api_payload(
        self,
        language: str = "ASL",
        scenario_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Build a labelled clean mock request payload for `POST /api/process-sequence`."""
        scenario = self.get_scenario(language=language, scenario_name=scenario_name)
        return {
            "is_mock": True,
            "scenario": scenario.name,
            "language": scenario.language,
            "expected_sentence": scenario.expected_sentence,
            "tokens": self.generate_token_dicts(
                language=scenario.language,
                scenario_name=scenario.name,
                include_noise=False,
            ),
        }

    def stream_tokens(
        self,
        language: str = "ASL",
        scenario_name: Optional[str] = None,
        include_noise: bool = False,
        step_seconds: float = 1.5,
        realtime_sleep: bool = False,
    ) -> Iterator[Token]:
        """Yield mock tokens sequentially to simulate live recognition frame arrivals."""
        tokens = self.generate_sequence(
            language=language,
            scenario_name=scenario_name,
            include_noise=include_noise,
            step_seconds=step_seconds,
        )
        prev_ts: Optional[float] = None
        for tok in tokens:
            if realtime_sleep and prev_ts is not None:
                delta = max(0.0, tok.timestamp - prev_ts)
                if delta > 0:
                    time.sleep(min(delta, 0.25))
            prev_ts = tok.timestamp
            yield tok
