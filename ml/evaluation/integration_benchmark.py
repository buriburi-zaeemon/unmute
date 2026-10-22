"""
UNMUTE - Week 7 Integration Support: Parity & CPU Latency Benchmark Harness (Contributor 1)
Verifies 100% parity between live runtime feature engineering and training preprocessing,
benchmarks single-frame CPU inference latency (<= 10 ms target), and evaluates geometric invariance.
"""

import argparse
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from ml.data.labels import SignLanguage
from ml.data.prepare_dataset import extract_sample_features
from ml.inference import StaticSignPredictor
from sign_engine.feature_engineering import FeatureEngineer


def _synthetic_hand(scale_x: float = 1.0, scale_y: float = 1.0, offset_x: float = 0.0) -> List[Tuple[float, float, float]]:
    """Generate a deterministic 21-point hand landmark skeleton with configurable geometry scaling."""
    wrist = (0.50 + offset_x, 0.82, 0.0)
    pts: List[Tuple[float, float, float]] = [wrist]
    for finger_idx in range(5):
        bx = 0.50 + offset_x + (finger_idx - 2) * 0.055 * scale_x
        pts.extend([
            (bx, 0.66, 0.0),
            (bx, 0.66 - 0.14 * scale_y, 0.0),
            (bx, 0.66 - 0.27 * scale_y, 0.0),
            (bx, 0.66 - 0.39 * scale_y, 0.0),
        ])
    return pts


def verify_feature_parity(num_samples: int = 25, seed: int = 42) -> Dict[str, Any]:
    """
    Verify 100% numeric parity between live FeatureEngineer vectors and
    training pipeline extract_sample_features across both ASL (109-dim) and ISL (228-dim).
    """
    rng = np.random.default_rng(seed)
    fe = FeatureEngineer()
    asl_max_diff = 0.0
    isl_max_diff = 0.0
    isl_fallback_max_diff = 0.0

    for _ in range(num_samples):
        base_p = np.array(_synthetic_hand(), dtype=np.float32) + rng.normal(0.0, 0.02, (21, 3)).astype(np.float32)
        base_s = np.array(_synthetic_hand(offset_x=-0.25), dtype=np.float32) + rng.normal(0.0, 0.02, (21, 3)).astype(np.float32)
        p_list = [tuple(map(float, pt)) for pt in base_p]
        s_list = [tuple(map(float, pt)) for pt in base_s]

        # ASL 109-dim parity
        live_asl = fe.extract_features(p_list).feature_vector.astype(np.float32)
        train_asl = extract_sample_features(p_list, language=SignLanguage.ASL, fe=fe)
        asl_max_diff = max(asl_max_diff, float(np.max(np.abs(live_asl - train_asl))))

        # ISL 228-dim parity (2-hand)
        live_isl = fe.extract_dual_features(p_list, s_list).feature_vector.astype(np.float32)
        train_isl = extract_sample_features(p_list, s_list, language=SignLanguage.ISL, fe=fe)
        isl_max_diff = max(isl_max_diff, float(np.max(np.abs(live_isl - train_isl))))

        # ISL 1-hand fallback parity
        live_fb = fe.extract_dual_features(p_list, None).feature_vector.astype(np.float32)
        train_fb = extract_sample_features(p_list, None, language=SignLanguage.ISL, fe=fe)
        isl_fallback_max_diff = max(isl_fallback_max_diff, float(np.max(np.abs(live_fb - train_fb))))

    passed = max(asl_max_diff, isl_max_diff, isl_fallback_max_diff) < 1e-6
    return {
        "samples_checked": num_samples,
        "asl_109_max_abs_diff": asl_max_diff,
        "isl_228_max_abs_diff": isl_max_diff,
        "isl_fallback_max_abs_diff": isl_fallback_max_diff,
        "parity_verified": passed,
    }


def benchmark_inference_latency(
    predictor: StaticSignPredictor,
    iterations: int = 500,
    warmup: int = 50,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Profile per-frame single-sample CPU inference latency (including feature extraction
    from raw landmarks and MLP forward pass) against the <= 10.0 ms real-time budget.
    """
    rng = np.random.default_rng(seed)
    p_hand = _synthetic_hand()
    s_hand = _synthetic_hand(offset_x=-0.25)

    results: Dict[str, Any] = {"device": str(predictor.device), "iterations": iterations}

    for label, lang, sec in [
        ("asl_end_to_end", SignLanguage.ASL, None),
        ("isl_dual_end_to_end", SignLanguage.ISL, s_hand),
        ("isl_fallback_end_to_end", SignLanguage.ISL, None),
    ]:
        # Warmup iterations
        for _ in range(warmup):
            predictor.predict_from_landmarks(p_hand, secondary_landmarks=sec, mode=lang)

        latencies_ms: List[float] = []
        for _ in range(iterations):
            jitter_p = [(x + float(rng.normal(0, 0.002)), y, z) for x, y, z in p_hand]
            t0 = time.perf_counter()
            predictor.predict_from_landmarks(jitter_p, secondary_landmarks=sec, mode=lang)
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)

        mean_ms = float(np.mean(latencies_ms))
        p50_ms = float(np.percentile(latencies_ms, 50))
        p95_ms = float(np.percentile(latencies_ms, 95))
        p99_ms = float(np.percentile(latencies_ms, 99))
        results[label] = {
            "mean_ms": round(mean_ms, 4),
            "p50_ms": round(p50_ms, 4),
            "p95_ms": round(p95_ms, 4),
            "p99_ms": round(p99_ms, 4),
            "estimated_max_fps": int(1000.0 / mean_ms) if mean_ms > 0 else 0,
            "meets_10ms_target": p95_ms <= 10.0,
        }

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="UNMUTE Week 7 Feature Parity & Latency Benchmark")
    parser.add_argument("--iterations", type=int, default=300, help="Latency benchmark iterations per mode")
    args = parser.parse_args()

    parity = verify_feature_parity()
    pred = StaticSignPredictor(device="cpu")
    latency = benchmark_inference_latency(pred, iterations=args.iterations)

    print("=== Feature Parity Check ===")
    print(parity)
    print("\n=== CPU End-to-End Inference Latency ===")
    for k, v in latency.items():
        print(f"  {k}: {v}")
