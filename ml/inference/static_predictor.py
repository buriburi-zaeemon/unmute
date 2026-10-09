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

from ml.data.labels import SignLanguage, get_classes, get_sign_type
from ml.models.static_mlp import StaticASL_MLP, StaticISL_MLP

DEFAULT_ASL_CHECKPOINT = os.path.join("models", "asl_static_mlp.pt")
DEFAULT_ISL_CHECKPOINT = os.path.join("models", "isl_static_mlp.pt")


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
    threshold: float = 0.65
    inference_ms: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        """Serialize prediction result into a JSON-compatible dictionary."""
        return asdict(self)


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
        device: Optional[Union[str, torch.device]] = None,
        lazy_load: bool = False,
    ):
        self.device = resolve_device(device)
        self.default_mode = normalize_language_mode(default_mode)
        self.checkpoint_paths: Dict[SignLanguage, str] = {
            SignLanguage.ASL: asl_checkpoint,
            SignLanguage.ISL: isl_checkpoint,
        }
        self._models: Dict[SignLanguage, Union[StaticASL_MLP, StaticISL_MLP]] = {}
        self._classes: Dict[SignLanguage, List[str]] = {
            SignLanguage.ASL: get_classes(SignLanguage.ASL),
            SignLanguage.ISL: get_classes(SignLanguage.ISL),
        }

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

    @torch.no_grad()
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

    @torch.no_grad()
    def predict(
        self,
        features: Union[np.ndarray, torch.Tensor, Sequence[float]],
        mode: Optional[Union[SignLanguage, str]] = None,
        top_k: int = 5,
        allow_single_hand_fallback: bool = True,
    ) -> StaticPredictionResult:
        """Run static sign classification with language routing and dimension validation."""
        lang = normalize_language_mode(mode) if mode is not None else self.default_mode
        model = self.get_model(lang)
        classes = self._classes[lang]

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
        sign_type_val = get_sign_type(raw_label, lang).value

        return StaticPredictionResult(
            predicted_sign=raw_label,
            raw_predicted_sign=raw_label,
            confidence=round(max_conf, 4),
            is_confident=True,
            language=lang.value,
            sign_type=sign_type_val,
            token_sign_type=sign_type_val,
            top_predictions=top_predictions,
            is_fallback=is_fallback,
            threshold=0.0,
            inference_ms=inference_ms,
        )


def create_predictor(
    default_mode: Union[SignLanguage, str] = SignLanguage.ASL,
    asl_checkpoint: str = DEFAULT_ASL_CHECKPOINT,
    isl_checkpoint: str = DEFAULT_ISL_CHECKPOINT,
    device: Optional[Union[str, torch.device]] = None,
    lazy_load: bool = False,
) -> StaticSignPredictor:
    """Factory helper returning a configured StaticSignPredictor instance."""
    return StaticSignPredictor(
        asl_checkpoint=asl_checkpoint,
        isl_checkpoint=isl_checkpoint,
        default_mode=default_mode,
        device=device,
        lazy_load=lazy_load,
    )
