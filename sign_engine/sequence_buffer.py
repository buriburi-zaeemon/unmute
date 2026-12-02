"""
UNMUTE — Sign Boundary & Kinetic Sequence Buffer (Contributor 3 — Track B)
Bridges kinetic tracking telemetry (wrist resting states, hand disappearance,
pause intervals) and DynamicSignRecognizer / Static classifier commits into
nlp.sequence_buffer.SequenceBuffer for sentence formation.
"""

from dataclasses import asdict, dataclass
import threading
import time
from typing import Any, Dict, List, Optional

from nlp.sentence_processor import SentenceProcessor
from nlp.sequence_buffer import SequenceBuffer
from nlp.token_schema import Token

_SIGN_TYPE_ALIASES: Dict[str, str] = {
    "alphabet": "letter",
    "static_phrase": "phrase",
    "custom": "phrase",
    "unknown": "control",
}


@dataclass
class BoundaryEvent:
    """Represents a segmentation or token boundary event observed in live streams."""

    event_type: str  # "active" | "commit" | "resting_boundary" | "hand_disappeared" | "pause_boundary" | "clear"
    timestamp: float
    token_text: Optional[str] = None
    wrist_speed: float = 0.0
    sentence_ready: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class BoundarySequenceBuffer:
    """
    Wraps nlp.sequence_buffer.SequenceBuffer with kinetic pause, resting-pose,
    hand-disappearance segmentation, and static/dynamic arbitration.
    """

    def __init__(
        self,
        language: str = "ASL",
        confidence_threshold: float = 0.55,
        deduplication_window: float = 1.0,
        pause_boundary_seconds: float = 1.8,
        resting_boundary_seconds: float = 0.75,
        missing_grace_seconds: float = 0.60,
        strict_lexicon_check: bool = False,
        nlp_buffer: Optional[SequenceBuffer] = None,
        sentence_processor: Optional[SentenceProcessor] = None,
    ):
        self.language = str(language or "ASL").strip().upper()
        self.pause_boundary_seconds = max(0.1, float(pause_boundary_seconds))
        self.resting_boundary_seconds = max(0.1, float(resting_boundary_seconds))
        self.missing_grace_seconds = max(0.05, float(missing_grace_seconds))

        self.nlp_buffer = nlp_buffer or SequenceBuffer(
            language=self.language,
            confidence_threshold=confidence_threshold,
            deduplication_window=deduplication_window,
            strict_lexicon_check=bool(strict_lexicon_check),
        )
        if self.nlp_buffer.language != self.language:
            self.nlp_buffer.set_language(self.language)
        self.sentence_processor = sentence_processor or SentenceProcessor()

        self._lock = threading.Lock()
        self._last_commit_time: Optional[float] = None
        self._missing_since: Optional[float] = None
        self._resting_since: Optional[float] = None
        self._boundary_state: str = "active"
        self._last_event: Optional[BoundaryEvent] = None

    def set_language(self, language: str) -> None:
        new_lang = str(language or "ASL").strip().upper()
        with self._lock:
            if new_lang != self.language:
                self.language = new_lang
                self.nlp_buffer.set_language(new_lang)
                self._reset_timing_locked()

    def _reset_timing_locked(self) -> None:
        self._last_commit_time = None
        self._missing_since = None
        self._resting_since = None
        self._boundary_state = "active"
        self._last_event = None

    def clear(self) -> None:
        """Reset both underlying NLP token buffer and boundary segmentation timers."""
        with self._lock:
            self.nlp_buffer.clear()
            self._reset_timing_locked()
            self._boundary_state = "clear"

    def pop_last(self) -> Optional[Token]:
        with self._lock:
            return self.nlp_buffer.pop_last()

    def add_token(self, token: Token) -> bool:
        with self._lock:
            return self.nlp_buffer.add_token(token)

    def get_tokens(self) -> List[Token]:
        with self._lock:
            return self.nlp_buffer.get_tokens()

    def get_token_texts(self) -> List[str]:
        with self._lock:
            return self.nlp_buffer.get_token_texts()

    def get_sentence(self) -> str:
        with self._lock:
            return self.sentence_processor.process_buffer(self.nlp_buffer)

    @staticmethod
    def _extract_candidate(
        recognition: Optional[Any],
        dynamic_result: Optional[Any],
        language: str,
        timestamp: float,
    ) -> Optional[Token]:
        """Arbitrate stable custom, dynamic LSTM, or static token candidates cleanly."""
        if recognition is not None and getattr(recognition, "is_stable", False):
            raw_type = str(getattr(recognition, "sign_type", "letter") or "letter").strip().lower()
            if raw_type == "custom":
                sign = str(getattr(recognition, "predicted_sign", "") or "").strip().upper()
                if sign and sign not in ("UNKNOWN", "SPACE"):
                    return Token(
                        text=sign,
                        confidence=float(getattr(recognition, "confidence", 1.0)),
                        language=language,
                        sign_type="phrase",
                        timestamp=timestamp,
                    )

        # Prefer verified stable DynamicRecognizer prediction over overlapping static holds
        if dynamic_result is not None and getattr(dynamic_result, "is_stable", False):
            dyn_sign = str(getattr(dynamic_result, "predicted_sign", "") or "").strip().upper()
            if dyn_sign and dyn_sign != "UNKNOWN":
                return Token(
                    text=dyn_sign,
                    confidence=float(getattr(dynamic_result, "confidence", 0.85)),
                    language=language,
                    sign_type="dynamic",
                    timestamp=timestamp,
                )

        if recognition is not None and getattr(recognition, "is_stable", False):
            sign = str(getattr(recognition, "predicted_sign", "") or "").strip().upper()
            if sign and sign != "UNKNOWN":
                raw_type = str(getattr(recognition, "sign_type", "letter") or "letter").strip().lower()
                mapped_type = _SIGN_TYPE_ALIASES.get(raw_type, raw_type)
                return Token(
                    text=sign,
                    confidence=float(getattr(recognition, "confidence", 1.0)),
                    language=language,
                    sign_type=mapped_type,
                    timestamp=timestamp,
                )

        return None

    def ingest_frame(
        self,
        has_hands: bool,
        recognition: Optional[Any] = None,
        dynamic_result: Optional[Any] = None,
        wrist_speed: float = 0.0,
        is_resting: bool = False,
        timestamp: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Process per-frame recognition + kinetic state into boundary events and
        the structured NLP SequenceBuffer.
        """
        now = float(timestamp) if timestamp is not None else time.time()

        with self._lock:
            sentence_ready = False
            committed = False
            committed_tok: Optional[Token] = None

            if not has_hands:
                self._resting_since = None
                if self._missing_since is None:
                    self._missing_since = now
                missing_dur = now - self._missing_since
                if self._last_commit_time is not None and (now - self._last_commit_time) >= self.pause_boundary_seconds and len(self.nlp_buffer) > 0:
                    self._boundary_state = "pause_boundary"
                    sentence_ready = True
                elif missing_dur >= self.missing_grace_seconds:
                    self._boundary_state = "hand_disappeared"
                    sentence_ready = len(self.nlp_buffer) > 0
                else:
                    self._boundary_state = "active"
            else:
                self._missing_since = None
                if is_resting:
                    if self._resting_since is None:
                        self._resting_since = now
                    if (now - self._resting_since) >= self.resting_boundary_seconds:
                        self._boundary_state = "resting_boundary"
                        sentence_ready = len(self.nlp_buffer) > 0
                    else:
                        self._boundary_state = "active"
                else:
                    self._resting_since = None
                    self._boundary_state = "active"

                candidate = self._extract_candidate(recognition, dynamic_result, self.language, now)
                if candidate is not None:
                    if candidate.text == "CLEAR":
                        self.nlp_buffer.clear()
                        self._reset_timing_locked()
                        self._boundary_state = "clear"
                    elif candidate.text == "BACKSPACE":
                        self.nlp_buffer.pop_last()
                    elif candidate.text != "SPACE":
                        if self.nlp_buffer.add_token(candidate):
                            committed = True
                            committed_tok = self.nlp_buffer.get_tokens()[-1]
                            self._last_commit_time = now
                            self._boundary_state = "commit"

            self._last_event = BoundaryEvent(
                event_type=self._boundary_state,
                timestamp=now,
                token_text=committed_tok.text if committed_tok else None,
                wrist_speed=float(wrist_speed),
                sentence_ready=sentence_ready,
            )

            return {
                "token_committed": committed,
                "committed_token": committed_tok.to_dict() if committed_tok else None,
                "boundary_state": self._boundary_state,
                "sentence_ready": sentence_ready,
                "language": self.language,
                "token_sequence": [t.to_dict() for t in self.nlp_buffer.get_tokens()],
                "sequence_texts": self.nlp_buffer.get_token_texts(),
                "processed_sentence": self.sentence_processor.process_buffer(self.nlp_buffer),
            }
