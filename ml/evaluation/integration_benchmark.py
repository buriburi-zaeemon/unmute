"""
UNMUTE - Week 7 Integration Support: Parity & CPU Latency Benchmark Harness (Contributor 1)
Verifies 100% parity between live runtime feature engineering and training preprocessing,
benchmarks single-frame CPU inference latency (<= 10 ms target), and evaluates geometric invariance.
"""

import argparse
import json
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
from sign_engine.asl_classifier import ASLClassifier
from sign_engine.feature_engineering import FeatureEngineer
from sign_engine.landmark_extractor import SingleHandData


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


def _curled_finger(mx: float, my: float, palm_scale: float = 1.0) -> List[Tuple[float, float, float]]:
    return [
        (mx, my, 0.0),
        (mx, my + 0.04 * palm_scale, -0.04 * palm_scale),
        (mx, my + 0.06 * palm_scale, -0.07 * palm_scale),
        (mx, my + 0.07 * palm_scale, -0.09 * palm_scale),
    ]


def _extended_finger(mx: float, my: float, finger_len: float, spread_x: float = 0.0) -> List[Tuple[float, float, float]]:
    return [
        (mx, my, 0.0),
        (mx + spread_x * 0.33, my - 0.33 * finger_len, 0.0),
        (mx + spread_x * 0.66, my - 0.66 * finger_len, 0.0),
        (mx + spread_x * 1.0, my - finger_len, 0.0),
    ]


def _build_pose_for_profile(sign: str, palm_w: float, finger_len: float, scale: float = 1.0) -> List[Tuple[float, float, float]]:
    """Build canonical geometric hand poses scaled to slender, broad, or child proportions."""
    wrist = (0.50, 0.82, 0.0)
    idx_x = 0.50 - 0.06 * palm_w * scale
    mid_x = 0.50
    rng_x = 0.50 + 0.06 * palm_w * scale
    pnk_x = 0.50 + 0.12 * palm_w * scale
    knuckle_y = 0.82 - 0.18 * scale
    flen = finger_len * scale

    curled_th = [(0.42, knuckle_y + 0.10 * scale, 0.0), (0.45, knuckle_y + 0.08 * scale, 0.0), (0.48, knuckle_y + 0.07 * scale, 0.0), (0.50, knuckle_y + 0.06 * scale, 0.0)]
    thumb_pts = curled_th
    index_pts = _curled_finger(idx_x, knuckle_y, scale)
    middle_pts = _curled_finger(mid_x, knuckle_y, scale)
    ring_pts = _curled_finger(rng_x, knuckle_y, scale)
    pinky_pts = _curled_finger(pnk_x, knuckle_y, scale)

    if sign == "U":
        index_pts = _extended_finger(idx_x, knuckle_y, flen, spread_x=0.0)
        middle_pts = _extended_finger(mid_x, knuckle_y, flen, spread_x=-0.03 * scale)
    elif sign == "V":
        index_pts = _extended_finger(idx_x, knuckle_y, flen, spread_x=-0.08 * scale)
        middle_pts = _extended_finger(mid_x, knuckle_y, flen, spread_x=0.08 * scale)
    elif sign == "L":
        thumb_pts = [(idx_x - 0.04 * scale, knuckle_y + 0.08 * scale, 0.0), (idx_x - 0.12 * scale, knuckle_y + 0.05 * scale, 0.0), (idx_x - 0.20 * scale, knuckle_y + 0.02 * scale, 0.0), (idx_x - 0.28 * scale, knuckle_y, 0.0)]
        index_pts = _extended_finger(idx_x, knuckle_y, flen)
    elif sign == "I":
        pinky_pts = _extended_finger(pnk_x, knuckle_y, flen)
    elif sign == "THUMBS UP":
        thumb_pts = [(idx_x - 0.04 * scale, knuckle_y + 0.08 * scale, 0.0), (idx_x - 0.06 * scale, knuckle_y - 0.05 * scale, 0.0), (idx_x - 0.08 * scale, knuckle_y - 0.18 * scale, 0.0), (idx_x - 0.10 * scale, knuckle_y - 0.30 * scale, 0.0)]

    return [wrist] + thumb_pts + index_pts + middle_pts + ring_pts + pinky_pts


def evaluate_diverse_hand_geometries() -> Dict[str, Any]:
    """
    Evaluate classifier and feature engineering invariance across synthetic hand geometry profiles
    (standard, slender long-fingered, broad short-fingered, and smaller child-scaled hands).
    Note: Tests geometric proportion invariance, not real human multi-signer camera variance.
    """
    profiles = {
        "standard": {"palm_w": 1.0, "finger_len": 0.30, "scale": 1.0},
        "slender_long_fingers": {"palm_w": 0.85, "finger_len": 0.36, "scale": 1.0},
        "broad_short_fingers": {"palm_w": 1.30, "finger_len": 0.18, "scale": 1.0},
        "child_small_scale": {"palm_w": 0.90, "finger_len": 0.28, "scale": 0.65},
    }
    accepted_map = {
        "U": ("U", "2", "V"),
        "V": ("V", "PEACE", "2"),
        "L": ("L",),
        "I": ("I",),
        "THUMBS UP": ("THUMBS UP",),
    }

    classifier = ASLClassifier(stability_threshold=1)
    profile_results: Dict[str, Any] = {}
    total_checks = 0
    total_passed = 0

    for prof_name, cfg in profiles.items():
        passed_signs = []
        failed_signs = []
        for sign, valid_labels in accepted_map.items():
            classifier.reset_buffer()
            lms = _build_pose_for_profile(sign, **cfg)
            hand = SingleHandData(
                landmarks=lms,
                world_landmarks=lms,
                handedness="Right",
                confidence=0.95,
                bbox=(0.2, 0.2, 0.7, 0.85),
                bbox_pixels=(128, 96, 448, 408),
            )
            res = classifier.classify_hand(hand)
            total_checks += 1
            if res.predicted_sign in valid_labels:
                total_passed += 1
                passed_signs.append(sign)
            else:
                failed_signs.append({"expected": sign, "got": res.predicted_sign})

        profile_results[prof_name] = {
            "passed": len(passed_signs),
            "total": len(accepted_map),
            "accuracy": round(len(passed_signs) / len(accepted_map), 4),
            "failed_details": failed_signs,
        }

    return {
        "evaluation_scope": "synthetic_canonical_hand_proportions",
        "overall_accuracy": round(total_passed / total_checks, 4) if total_checks else 0.0,
        "profiles": profile_results,
    }


def evaluate_distance_and_tremor_stability(
    predictor: StaticSignPredictor,
    sigmas: Tuple[float, ...] = (0.0, 0.01, 0.02, 0.05),
    scales: Tuple[float, ...] = (0.7, 1.0, 1.35),
    seed: int = 42,
) -> Dict[str, Any]:
    """Measure feature-vector and MLP output consistency across hand scales and Gaussian jitter."""
    rng = np.random.default_rng(seed)
    fe = FeatureEngineer()
    base_hand = np.array(_synthetic_hand(), dtype=np.float32)

    base_vec = fe.extract_features([tuple(map(float, pt)) for pt in base_hand]).feature_vector
    base_pred = predictor.predict(base_vec, mode="ASL", threshold=0.0).raw_predicted_sign

    scale_consistency: Dict[str, Any] = {}
    for s in scales:
        scaled = (base_hand - np.array([0.5, 0.5, 0.0], dtype=np.float32)) * s + np.array([0.5, 0.5, 0.0], dtype=np.float32)
        s_vec = fe.extract_features([tuple(map(float, pt)) for pt in scaled]).feature_vector
        max_feat_drift = float(np.max(np.abs(base_vec - s_vec)))
        s_pred = predictor.predict(s_vec, mode="ASL", threshold=0.0).raw_predicted_sign
        scale_consistency[f"scale_{s:.2f}"] = {
            "max_feature_drift": round(max_feat_drift, 6),
            "matches_base_prediction": s_pred == base_pred,
        }

    jitter_stability: Dict[str, Any] = {}
    for sigma in sigmas:
        matches = 0
        trials = 25
        for _ in range(trials):
            noisy = base_hand + rng.normal(0.0, sigma, base_hand.shape).astype(np.float32)
            n_vec = fe.extract_features([tuple(map(float, pt)) for pt in noisy]).feature_vector
            if predictor.predict(n_vec, mode="ASL", threshold=0.0).raw_predicted_sign == base_pred:
                matches += 1
        jitter_stability[f"sigma_{sigma:.2f}"] = {
            "agreement_rate": round(matches / trials, 4),
            "trials": trials,
        }

    return {
        "scale_invariance": scale_consistency,
        "gaussian_tremor_agreement": jitter_stability,
    }


def run_week7_benchmark(output_path: str = "reports/week7_integration_benchmark.json", iterations: int = 300) -> Dict[str, Any]:
    """Execute full Week 7 parity, CPU latency, geometry, and scale/jitter suite."""
    predictor = StaticSignPredictor(device="cpu")
    report = {
        "feature_parity": verify_feature_parity(),
        "latency_benchmark": benchmark_inference_latency(predictor, iterations=iterations),
        "diverse_geometry_invariance": evaluate_diverse_hand_geometries(),
        "distance_and_tremor_stability": evaluate_distance_and_tremor_stability(predictor),
    }

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="UNMUTE Week 7 Feature Parity & Latency Benchmark")
    parser.add_argument("--iterations", type=int, default=300, help="Latency benchmark iterations per mode")
    parser.add_argument("--output", default="reports/week7_integration_benchmark.json", help="Output JSON report path")
    args = parser.parse_args()

    res = run_week7_benchmark(output_path=args.output, iterations=args.iterations)

    print("=== Feature Parity Check ===")
    print(res["feature_parity"])
    print("\n=== CPU End-to-End Inference Latency ===")
    for k, v in res["latency_benchmark"].items():
        print(f"  {k}: {v}")
    print("\n=== Diverse Geometry Invariance (Synthetic Profiles) ===")
    print(res["diverse_geometry_invariance"])
    print(f"\nSaved Week 7 benchmark report to: {args.output}")
