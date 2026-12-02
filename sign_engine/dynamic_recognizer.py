"""
UNMUTE — Real-Time Dynamic Sign Recognition Runtime (Contributor 3 — Track B)
Coordinates Track A's trained bidirectional DynamicSignLSTM checkpoints
(109-dim unimanual ASL / 228-dim bimanual ISL) with a thread-safe rolling
T=30 feature buffer, motion-activity gating, stability filtering, and
TemporalGestureTracker heuristic fallback coexistence.
"""

from collections import deque
from dataclasses import asdict, dataclass, field
import os
import threading
import time
from typing import TYPE_CHECKING, Any, Deque, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from sign_engine.feature_engineering import FeatureEngineer, HandFeatures
from sign_engine.temporal_tracker import TemporalGestureTracker

if TYPE_CHECKING:  # pragma: no cover
    from ml.dynamic.dynamic_lstm import DynamicSignLSTM

DEFAULT_SEQUENCE_LENGTH = 30
DEFAULT_ASL_DYNAMIC_CHECKPOINT = os.path.join("models", "asl_dynamic_lstm.pt")
DEFAULT_ISL_DYNAMIC_CHECKPOINT = os.path.join("models", "isl_dynamic_lstm.pt")
DEFAULT_DYNAMIC_THRESHOLD = 0.65
UNKNOWN_DYNAMIC_TOKEN = "UNKNOWN"


def _dyn_deps():
    """Lazy loader for Track A & ML inference helpers (breaks ml.data <-> sign_engine import cycle)."""
    from ml.dynamic.dynamic_lstm import DynamicSignLSTM
    from ml.dynamic.sequence_preparation import (
        get_dynamic_classes,
        get_feature_dim,
        normalize_dynamic_language,
        resample_or_pad_sequence,
    )
    from ml.inference.static_predictor import adapt_single_hand_to_dual, resolve_device

    return {
        "DynamicSignLSTM": DynamicSignLSTM,
        "get_dynamic_classes": get_dynamic_classes,
        "get_feature_dim": get_feature_dim,
        "normalize_dynamic_language": normalize_dynamic_language,
        "resample_or_pad_sequence": resample_or_pad_sequence,
        "adapt_single_hand_to_dual": adapt_single_hand_to_dual,
        "resolve_device": resolve_device,
    }


@dataclass
class DynamicPredictionResult:
    """Standardized runtime result returned by DynamicRecognizer."""

    predicted_sign: Optional[str]
    raw_predicted_sign: str
    confidence: float
    is_confident: bool
    is_stable: bool
    language: str
    source: str  # "lstm" | "heuristic_fallback" | "resting" | "warming_up" | "unknown"
    buffer_length: int
    window_size: int = DEFAULT_SEQUENCE_LENGTH
    is_bimanual: bool = False
    is_fallback: bool = False
    inference_ms: float = 0.0
    threshold: float = DEFAULT_DYNAMIC_THRESHOLD
    top_predictions: List[Dict[str, Any]] = field(default_factory=list)
    token_sign_type: str = "dynamic"

    def to_dict(self) -> Dict[str, Any]:
        """Serialize prediction telemetry into a JSON-compatible dictionary."""
        return asdict(self)

    def to_token_dict(self, timestamp: Optional[float] = None) -> Optional[Dict[str, Any]]:
        """
        Convert a committed prediction into an nlp.token_schema.Token dictionary,
        returning None when no dynamic sign was committed.
        """
        if not self.predicted_sign or self.predicted_sign == UNKNOWN_DYNAMIC_TOKEN:
            return None
        return {
            "text": self.predicted_sign,
            "confidence": float(self.confidence),
            "language": self.language,
            "sign_type": self.token_sign_type,
            "timestamp": float(timestamp) if timestamp is not None else time.time(),
        }


class DynamicModelLoader:
    """
    Loads Track A DynamicSignLSTM checkpoints once at startup with CUDA/CPU
    device selection and optional dummy forward warmup. Can be shared across
    all per-session DynamicRecognizer instances without duplicating model weights.
    """

    def __init__(
        self,
        asl_checkpoint: str = DEFAULT_ASL_DYNAMIC_CHECKPOINT,
        isl_checkpoint: str = DEFAULT_ISL_DYNAMIC_CHECKPOINT,
        device: Optional[Union[str, torch.device]] = None,
        lazy_load: bool = False,
        warmup: bool = True,
    ):
        deps = _dyn_deps()
        self.device = deps["resolve_device"](device)
        self.checkpoint_paths: Dict[str, str] = {
            "ASL": asl_checkpoint,
            "ISL": isl_checkpoint,
        }
        self._models: Dict[str, "DynamicSignLSTM"] = {}
        self._classes: Dict[str, List[str]] = {
            "ASL": deps["get_dynamic_classes"]("ASL"),
            "ISL": deps["get_dynamic_classes"]("ISL"),
        }
        self._lock = threading.Lock()

        if not lazy_load:
            for lang in ("ASL", "ISL"):
                ckpt_path = self.checkpoint_paths[lang]
                if ckpt_path and os.path.exists(ckpt_path):
                    self.load_model(lang, warmup=warmup)

    def load_model(self, language: str, checkpoint_path: Optional[str] = None, warmup: bool = True) -> bool:
        """Load and optionally warm up DynamicSignLSTM for the given language."""
        deps = _dyn_deps()
        lang = deps["normalize_dynamic_language"](language)
        path = checkpoint_path or self.checkpoint_paths[lang]
        if not path or not os.path.exists(path):
            return False

        with self._lock:
            model = deps["DynamicSignLSTM"].load_checkpoint(path, map_location=self.device)
            model.eval()
            if warmup:
                self._warmup_model(model, lang)
            self._models[lang] = model
            self.checkpoint_paths[lang] = path
        return True

    @torch.inference_mode()
    def _warmup_model(self, model: "DynamicSignLSTM", language: str) -> None:
        dim = _dyn_deps()["get_feature_dim"](language)
        dummy = torch.zeros((1, DEFAULT_SEQUENCE_LENGTH, dim), dtype=torch.float32, device=self.device)
        _ = model.predict_proba(dummy)

    def is_loaded(self, language: str) -> bool:
        lang = _dyn_deps()["normalize_dynamic_language"](language)
        return lang in self._models

    def get_model(self, language: str) -> Optional["DynamicSignLSTM"]:
        lang = _dyn_deps()["normalize_dynamic_language"](language)
        return self._models.get(lang)

    def get_classes(self, language: str) -> List[str]:
        lang = _dyn_deps()["normalize_dynamic_language"](language)
        return list(self._classes[lang])


class RollingFeatureBuffer:
    """
    Thread-safe sliding feature window (default T=30 frames) accommodating
    109-dim unimanual ASL vectors and 228-dim bimanual ISL vectors.
    """

    def __init__(self, window_size: int = DEFAULT_SEQUENCE_LENGTH, language: str = "ASL"):
        self.window_size = max(1, int(window_size))
        self.language = _dyn_deps()["normalize_dynamic_language"](language)
        self._frames: Deque[np.ndarray] = deque(maxlen=self.window_size)
        self._timestamps: Deque[float] = deque(maxlen=self.window_size)
        self._lock = threading.Lock()

    def set_language(self, language: str) -> None:
        """Switch buffer mode ('ASL' or 'ISL'), clearing incompatible feature widths."""
        new_lang = _dyn_deps()["normalize_dynamic_language"](language)
        with self._lock:
            if new_lang != self.language:
                self.language = new_lang
                self._frames.clear()
                self._timestamps.clear()

    def push(
        self,
        features: Union[np.ndarray, Sequence[float]],
        language: Optional[str] = None,
        timestamp: Optional[float] = None,
    ) -> int:
        """Validate and append one feature frame; returns current buffered frame count."""
        deps = _dyn_deps()
        with self._lock:
            if language is not None:
                target_lang = deps["normalize_dynamic_language"](language)
                if target_lang != self.language:
                    self.language = target_lang
                    self._frames.clear()
                    self._timestamps.clear()

            vec = np.asarray(features, dtype=np.float32).reshape(-1)
            expected_dim = deps["get_feature_dim"](self.language)
            if vec.shape[0] != expected_dim:
                raise ValueError(
                    f"Expected {expected_dim}-dim feature vector for {self.language}, got {vec.shape[0]}."
                )
            if not np.all(np.isfinite(vec)):
                raise ValueError("Feature vector contains non-finite values (NaN or Inf).")

            self._frames.append(vec.copy())
            self._timestamps.append(float(timestamp) if timestamp is not None else time.time())
            return len(self._frames)

    def get_window(self, pad_or_resample: bool = True) -> np.ndarray:
        """Return buffered frames as float32 `(T, D)` array (resampled/padded to window_size if requested)."""
        deps = _dyn_deps()
        with self._lock:
            expected_dim = deps["get_feature_dim"](self.language)
            if not self._frames:
                return np.zeros((self.window_size, expected_dim), dtype=np.float32)
            raw = np.stack(list(self._frames), axis=0).astype(np.float32)
        if pad_or_resample and raw.shape[0] != self.window_size:
            return deps["resample_or_pad_sequence"](raw, target_len=self.window_size, expected_dim=expected_dim)
        return raw

    def clear(self) -> None:
        with self._lock:
            self._frames.clear()
            self._timestamps.clear()

    def __len__(self) -> int:
        with self._lock:
            return len(self._frames)


class DynamicRecognizer:
    """
    Real-time dynamic gesture dispatcher combining rolling T=30 LSTM inference,
    softmax thresholding, stability & cooldown guards, and TemporalGestureTracker
    heuristic coexistence fallback.
    """

    def __init__(
        self,
        model_loader: Optional[DynamicModelLoader] = None,
        language: str = "ASL",
        window_size: int = DEFAULT_SEQUENCE_LENGTH,
        min_frames: int = DEFAULT_SEQUENCE_LENGTH,
        confidence_threshold: float = DEFAULT_DYNAMIC_THRESHOLD,
        stability_frames: int = 2,
        cooldown_seconds: float = 0.9,
        require_motion: bool = True,
        temporal_tracker: Optional[TemporalGestureTracker] = None,
        feature_engineer: Optional[FeatureEngineer] = None,
        enable_heuristic_fallback: bool = True,
    ):
        self.language = _dyn_deps()["normalize_dynamic_language"](language)
        self.window_size = max(1, int(window_size))
        self.min_frames = max(1, min(self.window_size, int(min_frames)))
        self.confidence_threshold = max(0.0, min(1.0, float(confidence_threshold)))
        self.stability_frames = max(1, int(stability_frames))
        self.cooldown_seconds = max(0.0, float(cooldown_seconds))
        self.require_motion = bool(require_motion)
        self.enable_heuristic_fallback = bool(enable_heuristic_fallback)

        self.model_loader = model_loader or DynamicModelLoader()
        self.buffer = RollingFeatureBuffer(window_size=self.window_size, language=self.language)
        self.temporal_tracker = temporal_tracker or TemporalGestureTracker(
            window_size=max(36, self.window_size),
            cooldown_seconds=self.cooldown_seconds if self.cooldown_seconds > 0.0 else 0.9,
        )
        self.feature_engineer = feature_engineer or FeatureEngineer()

        self._lock = threading.Lock()
        self._consecutive_label: Optional[str] = None
        self._consecutive_count: int = 0
        self._last_emitted_time: Dict[str, float] = {}

    def set_language(self, language: str) -> str:
        """Switch active language ('ASL' or 'ISL') and reset sequence/stability buffers."""
        new_lang = _dyn_deps()["normalize_dynamic_language"](language)
        with self._lock:
            if new_lang != self.language:
                self.language = new_lang
                self.buffer.set_language(new_lang)
                self._reset_stability_locked()
        return new_lang

    def _reset_stability_locked(self) -> None:
        self._consecutive_label = None
        self._consecutive_count = 0

    def clear(self) -> None:
        """Reset rolling buffer, fallback tracker, stability counters, and cooldown state."""
        with self._lock:
            self.buffer.clear()
            self.temporal_tracker.clear()
            self._reset_stability_locked()
            self._last_emitted_time.clear()

    def reset(self) -> None:
        """Alias for clear(), matching smoother and tracker interfaces."""
        self.clear()

    def is_lstm_loaded(self, language: Optional[str] = None) -> bool:
        lang = _dyn_deps()["normalize_dynamic_language"](language or self.language)
        return self.model_loader.is_loaded(lang)

    @torch.inference_mode()
    def predict_window(
        self,
        sequence_window: Union[np.ndarray, torch.Tensor],
        language: Optional[str] = None,
        top_k: int = 3,
    ) -> DynamicPredictionResult:
        """
        Run direct DynamicSignLSTM softmax inference on a `(T, D)` feature sequence
        without modifying session stability or cooldown state.
        """
        deps = _dyn_deps()
        lang = deps["normalize_dynamic_language"](language or self.language)
        expected_dim = deps["get_feature_dim"](lang)
        model = self.model_loader.get_model(lang)
        classes = self.model_loader.get_classes(lang)

        if isinstance(sequence_window, torch.Tensor):
            arr = sequence_window.detach().cpu().numpy().astype(np.float32)
        else:
            arr = np.asarray(sequence_window, dtype=np.float32)

        if arr.ndim != 2 or arr.shape[1] != expected_dim:
            raise ValueError(f"Expected 2D sequence (T, {expected_dim}) for {lang}, got {arr.shape}.")
        if not np.all(np.isfinite(arr)):
            raise ValueError("Sequence window contains non-finite values (NaN or Inf).")

        raw_len = arr.shape[0]
        if raw_len != self.window_size:
            arr = deps["resample_or_pad_sequence"](arr, target_len=self.window_size, expected_dim=expected_dim)

        if model is None:
            return DynamicPredictionResult(
                predicted_sign=None,
                raw_predicted_sign=UNKNOWN_DYNAMIC_TOKEN,
                confidence=0.0,
                is_confident=False,
                is_stable=False,
                language=lang,
                source="unknown",
                buffer_length=raw_len,
                window_size=self.window_size,
                threshold=self.confidence_threshold,
            )

        t0 = time.perf_counter()
        tensor = torch.from_numpy(arr).unsqueeze(0).to(self.model_loader.device)
        probs_tensor = model.predict_proba(tensor).squeeze(0).detach().cpu()
        inference_ms = round((time.perf_counter() - t0) * 1000.0, 4)

        probs = probs_tensor.numpy()
        k = max(1, min(int(top_k), len(classes)))
        top_indices = np.argsort(probs)[::-1][:k]
        top_preds = [
            {"label": classes[int(i)], "confidence": round(float(probs[int(i)]), 4)}
            for i in top_indices
        ]

        best_idx = int(top_indices[0])
        raw_label = classes[best_idx]
        best_conf = float(probs[best_idx])
        is_conf = best_conf >= self.confidence_threshold

        return DynamicPredictionResult(
            predicted_sign=raw_label if is_conf else None,
            raw_predicted_sign=raw_label,
            confidence=round(best_conf, 4),
            is_confident=is_conf,
            is_stable=is_conf,
            language=lang,
            source="lstm" if is_conf else "unknown",
            buffer_length=raw_len,
            window_size=self.window_size,
            inference_ms=inference_ms,
            threshold=self.confidence_threshold,
            top_predictions=top_preds,
        )

    def _has_active_motion(self) -> bool:
        """
        True when either wrist velocity is active or fingertips/thumb snap
        exhibit active movement (covers J, Z, and NO alongside wrist gestures).
        """
        if not self.temporal_tracker.is_resting_pose():
            return True

        recent = list(self.temporal_tracker._history)[-8:]
        if len(recent) < 2:
            return False

        for tip_attr in ("index_tip_pos", "pinky_tip_pos"):
            _, peak_tip, has_dt = self.temporal_tracker._window_speed(recent, pos_attr=tip_attr)
            if has_dt and peak_tip >= (self.temporal_tracker.min_wrist_velocity * 0.8):
                return True

        dists = [s.thumb_index_dist for s in recent]
        return (max(dists) - min(dists)) > 0.08

    def _can_emit(self, label: str, now: float) -> bool:
        if self.cooldown_seconds <= 0.0:
            return True
        last_t = self._last_emitted_time.get(label)
        return last_t is None or (now - last_t) > self.cooldown_seconds

    def _apply_stability_and_cooldown(
        self,
        raw_res: DynamicPredictionResult,
        now: float,
        is_bimanual: bool,
        is_fallback: bool,
        buf_len: int,
    ) -> DynamicPredictionResult:
        raw_res.buffer_length = buf_len
        raw_res.is_bimanual = is_bimanual
        raw_res.is_fallback = is_fallback

        if not raw_res.is_confident or not raw_res.predicted_sign:
            self._reset_stability_locked()
            raw_res.predicted_sign = None
            raw_res.is_stable = False
            raw_res.source = "unknown"
            return raw_res

        candidate = raw_res.predicted_sign
        if candidate == self._consecutive_label:
            self._consecutive_count += 1
        else:
            self._consecutive_label = candidate
            self._consecutive_count = 1

        if self._consecutive_count < self.stability_frames:
            raw_res.predicted_sign = None
            raw_res.is_stable = False
            return raw_res

        if not self._can_emit(candidate, now):
            raw_res.predicted_sign = None
            raw_res.is_stable = False
            return raw_res

        self._last_emitted_time[candidate] = now
        raw_res.is_stable = True
        return raw_res

    def update(
        self,
        primary_landmarks: List[Tuple[float, float, float]],
        secondary_landmarks: Optional[List[Tuple[float, float, float]]] = None,
        language: Optional[str] = None,
        timestamp: Optional[float] = None,
        precomputed_features: Optional[HandFeatures] = None,
        precomputed_feature_vector: Optional[Union[np.ndarray, Sequence[float]]] = None,
        enable_lstm: bool = True,
    ) -> DynamicPredictionResult:
        """
        Ingest one frame of hand landmarks, update both rolling T=30 buffer and
        fallback TemporalGestureTracker, and return stabilized dynamic inference.
        """
        deps = _dyn_deps()
        now = float(timestamp) if timestamp is not None else time.time()
        lang = deps["normalize_dynamic_language"](language or self.language)

        feats = (
            precomputed_features
            if precomputed_features is not None
            else self.feature_engineer.extract_features(primary_landmarks)
        )

        is_bimanual = False
        is_fallback_hand = False
        if precomputed_feature_vector is not None:
            frame_vec = np.asarray(precomputed_feature_vector, dtype=np.float32).reshape(-1)
            if lang == "ISL":
                is_bimanual = secondary_landmarks is not None
                is_fallback_hand = not is_bimanual
        elif lang == "ISL":
            if secondary_landmarks is not None:
                dual_feats = self.feature_engineer.extract_dual_features(primary_landmarks, secondary_landmarks)
                frame_vec = dual_feats.feature_vector
                is_bimanual = dual_feats.is_bimanual
                is_fallback_hand = not is_bimanual
            else:
                frame_vec = deps["adapt_single_hand_to_dual"](feats.feature_vector).squeeze(0).cpu().numpy()
                is_fallback_hand = True
        else:
            frame_vec = feats.feature_vector

        with self._lock:
            if lang != self.language:
                self.language = lang
                self.buffer.set_language(lang)
                self._reset_stability_locked()

            buf_len = self.buffer.push(frame_vec, language=lang, timestamp=now)

            fallback_sign = self.temporal_tracker.update(
                landmarks=primary_landmarks,
                finger_extensions=feats.finger_extensions,
                thumb_index_dist=feats.fingertip_distances["thumb_index"],
                timestamp=now,
                secondary_landmarks=secondary_landmarks,
                language=lang,
            )

            motion_active = self._has_active_motion() if self.require_motion else True
            lstm_ready = enable_lstm and self.model_loader.is_loaded(lang)

            if not lstm_ready or buf_len < self.min_frames:
                if self.enable_heuristic_fallback and fallback_sign is not None and self._can_emit(fallback_sign, now):
                    self._last_emitted_time[fallback_sign] = now
                    return DynamicPredictionResult(
                        predicted_sign=fallback_sign,
                        raw_predicted_sign=fallback_sign,
                        confidence=0.90,
                        is_confident=True,
                        is_stable=True,
                        language=lang,
                        source="heuristic_fallback",
                        buffer_length=buf_len,
                        window_size=self.window_size,
                        is_bimanual=is_bimanual,
                        is_fallback=is_fallback_hand,
                        threshold=self.confidence_threshold,
                        top_predictions=[{"label": fallback_sign, "confidence": 0.90}],
                    )
                return DynamicPredictionResult(
                    predicted_sign=None,
                    raw_predicted_sign=UNKNOWN_DYNAMIC_TOKEN,
                    confidence=0.0,
                    is_confident=False,
                    is_stable=False,
                    language=lang,
                    source="warming_up" if buf_len < self.min_frames else "resting",
                    buffer_length=buf_len,
                    window_size=self.window_size,
                    is_bimanual=is_bimanual,
                    is_fallback=is_fallback_hand,
                    threshold=self.confidence_threshold,
                )

            if not motion_active:
                self._reset_stability_locked()
                if self.enable_heuristic_fallback and fallback_sign is not None and self._can_emit(fallback_sign, now):
                    self._last_emitted_time[fallback_sign] = now
                    return DynamicPredictionResult(
                        predicted_sign=fallback_sign,
                        raw_predicted_sign=fallback_sign,
                        confidence=0.90,
                        is_confident=True,
                        is_stable=True,
                        language=lang,
                        source="heuristic_fallback",
                        buffer_length=buf_len,
                        window_size=self.window_size,
                        is_bimanual=is_bimanual,
                        is_fallback=is_fallback_hand,
                        threshold=self.confidence_threshold,
                        top_predictions=[{"label": fallback_sign, "confidence": 0.90}],
                    )
                return DynamicPredictionResult(
                    predicted_sign=None,
                    raw_predicted_sign=UNKNOWN_DYNAMIC_TOKEN,
                    confidence=0.0,
                    is_confident=False,
                    is_stable=False,
                    language=lang,
                    source="resting",
                    buffer_length=buf_len,
                    window_size=self.window_size,
                    is_bimanual=is_bimanual,
                    is_fallback=is_fallback_hand,
                    threshold=self.confidence_threshold,
                )

            window = self.buffer.get_window(pad_or_resample=True)
            raw_res = self.predict_window(window, language=lang, top_k=3)
            stabilized = self._apply_stability_and_cooldown(
                raw_res,
                now=now,
                is_bimanual=is_bimanual,
                is_fallback=is_fallback_hand,
                buf_len=buf_len,
            )

            if (
                not stabilized.is_stable
                and self.enable_heuristic_fallback
                and fallback_sign is not None
                and self._can_emit(fallback_sign, now)
            ):
                self._last_emitted_time[fallback_sign] = now
                return DynamicPredictionResult(
                    predicted_sign=fallback_sign,
                    raw_predicted_sign=fallback_sign,
                    confidence=0.88,
                    is_confident=True,
                    is_stable=True,
                    language=lang,
                    source="heuristic_fallback",
                    buffer_length=buf_len,
                    window_size=self.window_size,
                    is_bimanual=is_bimanual,
                    is_fallback=is_fallback_hand,
                    inference_ms=stabilized.inference_ms,
                    threshold=self.confidence_threshold,
                    top_predictions=[{"label": fallback_sign, "confidence": 0.88}],
                )

            return stabilized
