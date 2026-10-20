"""
UNMUTE - Self-Contained Static Sign Inference Example (Contributor 1)
Demonstrates ASL unimanual (109-dim), ISL bimanual (228-dim), and ISL single-hand
fallback invocation directly from raw 21-point MediaPipe landmarks.
"""

import json
import os
import sys
from typing import List, Tuple

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from ml.inference import StaticSignPredictor


def _sample_hand(offset_x: float = 0.0) -> List[Tuple[float, float, float]]:
    """Build a synthetic 21-landmark open palm pose for demonstration."""
    pts: List[Tuple[float, float, float]] = [(0.50 + offset_x, 0.82, 0.0)]
    for finger_idx in range(5):
        base_x = 0.40 + offset_x + finger_idx * 0.05
        pts.extend([
            (base_x, 0.65, 0.0),
            (base_x, 0.50, 0.0),
            (base_x, 0.35, 0.0),
            (base_x, 0.20, 0.0),
        ])
    return pts


def main() -> None:
    predictor = StaticSignPredictor(confidence_threshold=0.65)
    primary_hand = _sample_hand(offset_x=0.0)
    secondary_hand = _sample_hand(offset_x=-0.22)

    print("=== UNMUTE StaticSignPredictor Example Usage ===")
    print(f"Device: {predictor.device}")
    print(f"ASL Loaded: {predictor.is_loaded('ASL')} | ISL Loaded: {predictor.is_loaded('ISL')}")

    # 1. ASL Unimanual Inference (109-dim)
    asl_res = predictor.predict_from_landmarks(primary_hand, mode="ASL", top_k=3)
    print("\n1) ASL Unimanual Result (threshold=0.65):")
    print(json.dumps(asl_res.to_dict(), indent=2))
    print("   NLP Token Dict:", json.dumps(asl_res.to_token_dict()))

    # 2. ISL Bimanual Inference (228-dim)
    isl_res = predictor.predict_from_landmarks(
        primary_hand,
        secondary_landmarks=secondary_hand,
        mode="ISL",
        top_k=3,
    )
    print("\n2) ISL Bimanual Result (2 hands):")
    print(json.dumps(isl_res.to_dict(), indent=2))

    # 3. ISL Single-Hand Fallback (228-dim zero-padded, is_fallback=True)
    isl_fallback = predictor.predict_from_landmarks(
        primary_hand,
        secondary_landmarks=None,
        mode="ISL",
        top_k=3,
    )
    print("\n3) ISL Single-Hand Fallback Result (is_fallback=True):")
    print(json.dumps(isl_fallback.to_dict(), indent=2))


if __name__ == "__main__":
    main()
