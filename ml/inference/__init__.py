"""
UNMUTE - Lightweight Static Sign Inference Package (Contributor 1)
Decoupled runtime prediction interfaces for StaticASL_MLP and StaticISL_MLP.
"""

from ml.inference.static_predictor import (
    ASL_FEATURE_DIM,
    INTER_HAND_DIM,
    ISL_FEATURE_DIM,
    StaticPredictionResult,
    StaticSignPredictor,
    adapt_single_hand_to_dual,
    create_predictor,
)

__all__ = [
    "ASL_FEATURE_DIM",
    "INTER_HAND_DIM",
    "ISL_FEATURE_DIM",
    "StaticPredictionResult",
    "StaticSignPredictor",
    "adapt_single_hand_to_dual",
    "create_predictor",
]
