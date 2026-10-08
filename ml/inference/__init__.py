"""
UNMUTE - Lightweight Static Sign Inference Package (Contributor 1)
Decoupled runtime prediction interfaces for StaticASL_MLP and StaticISL_MLP.
"""

from ml.inference.static_predictor import (
    StaticPredictionResult,
    StaticSignPredictor,
    create_predictor,
)

__all__ = [
    "StaticPredictionResult",
    "StaticSignPredictor",
    "create_predictor",
]
