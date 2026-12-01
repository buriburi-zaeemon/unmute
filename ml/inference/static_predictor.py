"""
UNMUTE - Unified Static Sign Inference Engine (Contributor 1)
Provides factory checkpoint loaders, automatic CPU/CUDA device selection,
and standardized prediction interfaces decoupled from training dependencies.
"""

from dataclasses import asdict, dataclass, field
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch

from ml.data.labels import SignLanguage, SignType, get_classes, get_sign_type
from ml.models.static_mlp import StaticASL_MLP, StaticISL_MLP

DEFAULT_ASL_CHECKPOINT = os.path.join("models", "asl_static_mlp.pt")
DEFAULT_ISL_CHECKPOINT = os.path.join("models", "isl_static_mlp.pt")
DEFAULT_CONFIDENCE_THRESHOLD = 0.65
UNKNOWN_TOKEN = "UNKNOWN"

_TOKEN_SIGN_TYPE_MAP: Dict[str, str] = {
    SignType.LETTER.value: "letter",
    SignType.NUMBER.value: "number",
    SignType.STATIC_PHRASE.value: "phrase",
    SignType.DYNAMIC.value: "dynamic",
    SignType.CONTROL.value: "control",
    SignType.UNKNOWN.value: "control",
}


def map_sign_type_for_token(sign_type: Union[SignType, str]) -> str:
    """
    Map ML canonical SignType values (e.g. 'static_phrase') onto Contributor 3's
    nlp.token_schema.VALID_SIGN_TYPES ('letter', 'number', 'phrase', 'dynamic', 'control').
    """
    raw = sign_type.value if isinstance(sign_type, SignType) else str(sign_type).strip().lower()
    return _TOKEN_SIGN_TYPE_MAP.get(raw, "letter")


@dataclass
class StaticPredictionResult:
    """Standardized output contract returned by StaticSignPredictor."""

    predicted_sign: str
    raw_predicted_sign: str
    confidence: float
    is_confident: bool
    language: str
    sign_type: str
    token_sign_type: str
    top_predictions: List[Dict[str, Any]] = field(default_factory=list)
    is_fallback: bool = False
    threshold: float = DEFAULT_CONFIDENCE_THRESHOLD
    inference_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Serialize prediction result into a JSON-compatible dictionary."""
        return asdict(self)

    def to_token_dict(self, timestamp: Optional[float] = None) -> Dict[str, Any]:
        """Convert prediction into a dictionary compatible with nlp.token_schema.Token.from_dict()."""
        return {
            "text": self.predicted_sign,
            "confidence": self.confidence,
            "language": self.language,
            "sign_type": self.token_sign_type,
            "timestamp": timestamp if timestamp is not None else time.time(),
        }


def resolve_device(device: Optional[Union[str, torch.device]] = None) -> torch.device:
    """Resolve runtime execution device, preferring CUDA when available."""
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


ASL_FEATURE_DIM = 109
ISL_FEATURE_DIM = 228
INTER_HAND_DIM = 10


def adapt_single_hand_to_dual(primary_features: Union[np.ndarray, torch.Tensor, Sequence[float]]) -> torch.Tensor:
    """
    Adapt a 109-dim single-hand feature vector to 228-dim bimanual ISL format
    by zero-padding the secondary hand (109 dims) and inter-hand metrics (10 dims).
    """
    if isinstance(primary_features, torch.Tensor):
        tensor = primary_features.detach().to(dtype=torch.float32)
    else:
        tensor = torch.as_tensor(np.asarray(primary_features, dtype=np.float32), dtype=torch.float32)

    if tensor.dim() == 1:
        tensor = tensor.unsqueeze(0)
    if tensor.shape[1] != ASL_FEATURE_DIM:
        raise ValueError(
            f"Single-hand fallback requires {ASL_FEATURE_DIM} primary features, got {tensor.shape[1]}."
        )
    padding = torch.zeros((tensor.shape[0], ASL_FEATURE_DIM + INTER_HAND_DIM), dtype=torch.float32, device=tensor.device)
    return torch.cat([tensor, padding], dim=1)


def normalize_language_mode(mode: Union[SignLanguage, str]) -> SignLanguage:
    """Normalize string or enum language selector into SignLanguage."""
    if isinstance(mode, SignLanguage):
        return mode
    cleaned = str(mode).strip().upper()
    if cleaned not in ("ASL", "ISL"):
        raise ValueError(f"Unsupported sign language mode '{mode}'. Expected 'ASL' or 'ISL'.")
    return SignLanguage(cleaned)


class StaticSignPredictor:
    """
    Unified static sign predictor serving StaticASL_MLP (109-dim, 41 classes)
    and StaticISL_MLP (228-dim, 44 classes) without importing training loops.
    """

    def __init__(
        self,
        asl_checkpoint: str = DEFAULT_ASL_CHECKPOINT,
        isl_checkpoint: str = DEFAULT_ISL_CHECKPOINT,
        default_mode: Union[SignLanguage, str] = SignLanguage.ASL,
        confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        device: Optional[Union[str, torch.device]] = None,
        lazy_load: bool = False,
    ):
        self.device = resolve_device(device)
        self.default_mode = normalize_language_mode(default_mode)
        self.confidence_threshold = max(0.0, min(1.0, float(confidence_threshold)))
        self.checkpoint_paths: Dict[SignLanguage, str] = {
            SignLanguage.ASL: asl_checkpoint,
            SignLanguage.ISL: isl_checkpoint,
        }
        self._models: Dict[SignLanguage, Union[StaticASL_MLP, StaticISL_MLP]] = {}
        self._classes: Dict[SignLanguage, List[str]] = {
            SignLanguage.ASL: get_classes(SignLanguage.ASL),
            SignLanguage.ISL: get_classes(SignLanguage.ISL),
        }
        self._feature_engineer = None

        if not lazy_load:
            for lang in (SignLanguage.ASL, SignLanguage.ISL):
                if os.path.exists(self.checkpoint_paths[lang]):
                    self.load_model(lang)

    def set_mode(self, mode: Union[SignLanguage, str]) -> SignLanguage:
        """Switch active default language mode ('ASL' or 'ISL')."""
        self.default_mode = normalize_language_mode(mode)
        return self.default_mode

    def load_model(self, mode: Union[SignLanguage, str]) -> Union[StaticASL_MLP, StaticISL_MLP]:
        """Factory loader instantiating and caching the target language MLP in eval mode."""
        lang = normalize_language_mode(mode)
        ckpt_path = self.checkpoint_paths[lang]
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(
                f"Static {lang.value} checkpoint not found at '{ckpt_path}'. "
                f"Train or supply a valid checkpoint before running {lang.value} inference."
            )

        if lang == SignLanguage.ASL:
            model = StaticASL_MLP.load_checkpoint(ckpt_path, map_location=self.device)
        else:
            model = StaticISL_MLP.load_checkpoint(ckpt_path, map_location=self.device)

        model.to(self.device)
        model.eval()
        self._models[lang] = model
        return model

    def get_model(self, mode: Union[SignLanguage, str]) -> Union[StaticASL_MLP, StaticISL_MLP]:
        """Return cached model for the target language, loading on demand if needed."""
        lang = normalize_language_mode(mode)
        if lang not in self._models:
            return self.load_model(lang)
        return self._models[lang]

    def is_loaded(self, mode: Union[SignLanguage, str]) -> bool:
        """Check whether the requested language model checkpoint is currently loaded."""
        lang = normalize_language_mode(mode)
        return lang in self._models

    @staticmethod
    def _to_batch_tensor(
        features: Union[np.ndarray, torch.Tensor, Sequence[float]],
        device: torch.device,
    ) -> torch.Tensor:
        """Convert 1D or 2D feature container to validated float32 tensor on target device."""
        if isinstance(features, torch.Tensor):
            tensor = features.detach().to(dtype=torch.float32)
        else:
            arr = np.asarray(features, dtype=np.float32)
            tensor = torch.as_tensor(arr, dtype=torch.float32)

        if tensor.dim() == 1:
            tensor = tensor.unsqueeze(0)
        elif tensor.dim() != 2:
            raise ValueError(f"Expected 1D or 2D feature input, received {tensor.dim()}D tensor.")

        if tensor.shape[0] < 1:
            raise ValueError("Feature batch must contain at least 1 sample.")

        if not torch.isfinite(tensor).all():
            raise ValueError("Feature vector contains NaN or Inf values.")

        return tensor.to(device)

    def _validate_and_route_features(
        self,
        features: Union[np.ndarray, torch.Tensor, Sequence[float]],
        lang: SignLanguage,
        allow_single_hand_fallback: bool = True,
    ) -> Tuple[torch.Tensor, bool]:
        """
        Enforce strict language-specific feature dimensions and adapt single-hand input
        when ISL mode receives a 109-dim feature vector with fallback enabled.
        """
        batch = self._to_batch_tensor(features, self.device)
        feat_dim = batch.shape[1]

        if lang == SignLanguage.ASL:
            if feat_dim != ASL_FEATURE_DIM:
                raise ValueError(
                    f"ASL mode requires exactly {ASL_FEATURE_DIM} features per sample, received {feat_dim}."
                )
            return batch, False

        if feat_dim == ISL_FEATURE_DIM:
            return batch, False

        if feat_dim == ASL_FEATURE_DIM and allow_single_hand_fallback:
            adapted = adapt_single_hand_to_dual(batch).to(self.device)
            return adapted, True

        raise ValueError(
            f"ISL mode requires {ISL_FEATURE_DIM} bimanual features (or {ASL_FEATURE_DIM} with "
            f"single-hand fallback enabled), received {feat_dim}."
        )

    @torch.inference_mode()
    def predict_proba(
        self,
        features: Union[np.ndarray, torch.Tensor, Sequence[float]],
        mode: Optional[Union[SignLanguage, str]] = None,
        allow_single_hand_fallback: bool = True,
    ) -> Dict[str, float]:
        """Compute canonical class probability mapping for a validated feature sample."""
        lang = normalize_language_mode(mode) if mode is not None else self.default_mode
        model = self.get_model(lang)
        batch, _ = self._validate_and_route_features(
            features, lang, allow_single_hand_fallback=allow_single_hand_fallback
        )
        probs = model.predict_proba(batch)[0].detach().cpu().numpy()
        classes = self._classes[lang]
        return {classes[idx]: float(probs[idx]) for idx in range(len(classes))}

    @torch.inference_mode()
    def predict(
        self,
        features: Union[np.ndarray, torch.Tensor, Sequence[float]],
        mode: Optional[Union[SignLanguage, str]] = None,
        top_k: int = 5,
        allow_single_hand_fallback: bool = True,
        threshold: Optional[float] = None,
    ) -> StaticPredictionResult:
        """
        Run static sign classification with language routing, strict dimension validation,
        and confidence thresholding (emitting 'UNKNOWN' below threshold).
        """
        lang = normalize_language_mode(mode) if mode is not None else self.default_mode
        model = self.get_model(lang)
        classes = self._classes[lang]
        active_threshold = (
            max(0.0, min(1.0, float(threshold)))
            if threshold is not None
            else self.confidence_threshold
        )

        t0 = time.perf_counter()
        batch, is_fallback = self._validate_and_route_features(
            features, lang, allow_single_hand_fallback=allow_single_hand_fallback
        )
        probs = model.predict_proba(batch)[0].detach().cpu().numpy()
        inference_ms = round((time.perf_counter() - t0) * 1000.0, 4)

        k = max(1, min(int(top_k), len(classes)))
        top_indices = np.argsort(probs)[::-1][:k]

        top_predictions = [
            {"label": classes[int(i)], "confidence": round(float(probs[int(i)]), 4)}
            for i in top_indices
        ]
        raw_label = classes[int(top_indices[0])]
        max_conf = float(probs[int(top_indices[0])])
        is_confident = max_conf >= active_threshold

        emitted_label = raw_label if is_confident else UNKNOWN_TOKEN
        sign_type_val = (
            get_sign_type(raw_label, lang).value if is_confident else SignType.UNKNOWN.value
        )
        token_sign_type = map_sign_type_for_token(sign_type_val)

        return StaticPredictionResult(
            predicted_sign=emitted_label,
            raw_predicted_sign=raw_label,
            confidence=round(max_conf, 4),
            is_confident=is_confident,
            language=lang.value,
            sign_type=sign_type_val,
            token_sign_type=token_sign_type,
            top_predictions=top_predictions,
            is_fallback=is_fallback,
            threshold=active_threshold,
            inference_ms=inference_ms,
        )

    def _get_feature_engineer(self):
        """Lazily initialize FeatureEngineer to keep pure feature inference lightweight."""
        if self._feature_engineer is None:
            from sign_engine.feature_engineering import FeatureEngineer

            self._feature_engineer = FeatureEngineer()
        return self._feature_engineer

    @torch.no_grad()
    def predict_from_landmarks(
        self,
        primary_landmarks: Sequence[Tuple[float, float, float]],
        secondary_landmarks: Optional[Sequence[Tuple[float, float, float]]] = None,
        mode: Optional[Union[SignLanguage, str]] = None,
        top_k: int = 5,
        threshold: Optional[float] = None,
    ) -> StaticPredictionResult:
        """
        Extract invariant geometric features from raw 21-point MediaPipe landmarks
        and run static prediction for ASL (109-dim) or ISL (228-dim with 1-hand fallback).
        """
        if not primary_landmarks or len(primary_landmarks) != 21:
            raise ValueError(
                f"Expected 21 (x, y, z) primary landmarks, got {len(primary_landmarks) if primary_landmarks else 0}."
            )

        lang = normalize_language_mode(mode) if mode is not None else self.default_mode
        fe = self._get_feature_engineer()

        if lang == SignLanguage.ASL:
            feats = fe.extract_features(list(primary_landmarks))
            return self.predict(
                feats.feature_vector,
                mode=lang,
                top_k=top_k,
                allow_single_hand_fallback=False,
                threshold=threshold,
            )

        dual_feats = fe.extract_dual_features(
            list(primary_landmarks),
            list(secondary_landmarks) if secondary_landmarks else None,
        )
        res = self.predict(
            dual_feats.feature_vector,
            mode=lang,
            top_k=top_k,
            allow_single_hand_fallback=True,
            threshold=threshold,
        )
        res.is_fallback = not dual_feats.is_bimanual
        return res


class TemporalHysteresisSmoother:
    """
    Temporal hysteresis stabilization buffer eliminating single-frame prediction flicker
    while gracefully tolerating transient MediaPipe missing-hand dropouts.
    """

    def __init__(
        self,
        enter_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
        exit_threshold: float = 0.50,
        min_consecutive_frames: int = 2,
        missing_grace_frames: int = 3,
    ):
        self.enter_threshold = max(0.0, min(1.0, float(enter_threshold)))
        self.exit_threshold = max(0.0, min(self.enter_threshold, float(exit_threshold)))
        self.min_consecutive_frames = max(1, int(min_consecutive_frames))
        self.missing_grace_frames = max(0, int(missing_grace_frames))

        self._active_sign: Optional[str] = None
        self._active_confidence: float = 0.0
        self._candidate_sign: Optional[str] = None
        self._candidate_count: int = 0
        self._missing_count: int = 0

    def reset(self) -> None:
        """Clear active lock and candidate history."""
        self._active_sign = None
        self._active_confidence = 0.0
        self._candidate_sign = None
        self._candidate_count = 0
        self._missing_count = 0

    def record_missing_hand(self) -> bool:
        """
        Track consecutive missing-hand frames.
        Returns True if the missing-hand streak exceeded missing_grace_frames and cleared state.
        """
        self._missing_count += 1
        self._candidate_sign = None
        self._candidate_count = 0
        if self._missing_count > self.missing_grace_frames:
            self.reset()
            return True
        return False

    def update(self, label: str, confidence: float) -> Tuple[str, float, bool]:
        """
        Ingest a per-frame label and confidence, returning (smoothed_label, confidence, is_stable).
        Uses dual-threshold Schmitt hysteresis so an active sign stays locked down to exit_threshold,
        while switching requires min_consecutive_frames at or above enter_threshold.
        """
        self._missing_count = 0
        clean_label = str(label or UNKNOWN_TOKEN).strip().upper()
        conf = max(0.0, min(1.0, float(confidence)))

        # Maintain active sign through mild confidence dips using hysteresis exit threshold
        if (
            self._active_sign is not None
            and clean_label == self._active_sign
            and conf >= self.exit_threshold
        ):
            self._active_confidence = conf
            self._candidate_sign = None
            self._candidate_count = 0
            return self._active_sign, conf, True

        # Evaluate transition to a high-confidence new candidate
        if clean_label != UNKNOWN_TOKEN and conf >= self.enter_threshold:
            if clean_label == self._candidate_sign:
                self._candidate_count += 1
            else:
                self._candidate_sign = clean_label
                self._candidate_count = 1

            if self._candidate_count >= self.min_consecutive_frames:
                self._active_sign = clean_label
                self._active_confidence = conf
                self._candidate_sign = None
                self._candidate_count = 0
                return self._active_sign, conf, True
        else:
            self._candidate_sign = None
            self._candidate_count = 0

        # Hold active sign through single-frame flicker if we haven't timed out yet
        if self._active_sign is not None:
            return self._active_sign, self._active_confidence, True

        return UNKNOWN_TOKEN, conf, False


def create_predictor(
    default_mode: Union[SignLanguage, str] = SignLanguage.ASL,
    asl_checkpoint: str = DEFAULT_ASL_CHECKPOINT,
    isl_checkpoint: str = DEFAULT_ISL_CHECKPOINT,
    confidence_threshold: float = DEFAULT_CONFIDENCE_THRESHOLD,
    device: Optional[Union[str, torch.device]] = None,
    lazy_load: bool = False,
) -> StaticSignPredictor:
    """Factory helper returning a configured StaticSignPredictor instance."""
    return StaticSignPredictor(
        asl_checkpoint=asl_checkpoint,
        isl_checkpoint=isl_checkpoint,
        default_mode=default_mode,
        confidence_threshold=confidence_threshold,
        device=device,
        lazy_load=lazy_load,
    )
