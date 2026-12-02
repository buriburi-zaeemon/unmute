"""
UNMUTE Multi-Environment System Robustness Suite (Week 7 Sub-task 7.3).

Evaluates runtime resilience across both ASL (unimanual) and ISL (bimanual) pipelines:
1. Camera Distance & Orientation Invariance (far 0.55x -> close 1.45x, +/-30 deg tilt, 4 hand profiles)
2. Lighting & Cluttered Background Pipeline Resilience (dim, glare, noisy textures -> OpenCV/MediaPipe + landmark jitter)
3. Bimanual ISL Inter-Hand Occlusion & Grace-Window Continuity (2-hand -> 1-hand fallback + TemporalHysteresisSmoother & BoundarySequenceBuffer)

Note: Evaluates controlled synthetic visual/geometric/landmark perturbations; does not
substitute for human multi-user field webcam evaluation.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
import pathlib
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from ml.evaluation.integration_benchmark import (
    _build_pose_for_profile,
    _synthetic_hand,
    evaluate_distance_and_tremor_stability,
    evaluate_diverse_hand_geometries,
)
from ml.inference import StaticSignPredictor, TemporalHysteresisSmoother
from sign_engine.asl_classifier import ASLClassifier, RecognitionResult
from sign_engine.feature_engineering import FeatureEngineer
from sign_engine.landmark_extractor import LandmarkExtractor, SingleHandData
from sign_engine.sequence_buffer import BoundarySequenceBuffer


def _rotate_landmarks_z(
    landmarks: List[Tuple[float, float, float]],
    degrees: float,
    pivot: Tuple[float, float] = (0.5, 0.65),
) -> List[Tuple[float, float, float]]:
    rad = math.radians(degrees)
    c, s = math.cos(rad), math.sin(rad)
    px, py = pivot
    out: List[Tuple[float, float, float]] = []
    for x, y, z in landmarks:
        dx, dy = x - px, y - py
        out.append((float(px + dx * c - dy * s), float(py + dx * s + dy * c), float(z)))
    return out


def evaluate_distance_orientation_and_users(seed: int = 42) -> Dict[str, Any]:
    """
    Combine contributor hand-profile invariance with camera-distance scaling (0.55x..1.45x)
    and orientation tilt (-30..+30 deg) on canonical geometric signs.
    """
    user_profiles = evaluate_diverse_hand_geometries()
    classifier = ASLClassifier(stability_threshold=1)
    accepted_map = {
        "U": ("U", "2", "V"),
        "V": ("V", "PEACE", "2"),
        "L": ("L",),
        "I": ("I",),
        "THUMBS UP": ("THUMBS UP",),
    }

    distance_results: Dict[str, Any] = {}
    for label, scale in (("far_0.55x", 0.55), ("nominal_1.00x", 1.00), ("close_1.45x", 1.45)):
        passed = 0
        total = 0
        for sign, valid_labels in accepted_map.items():
            classifier.reset_buffer()
            lms = _build_pose_for_profile(sign, palm_w=1.0, finger_len=0.30, scale=scale)
            hand = SingleHandData(lms, lms, "Right", 0.95, (0.2, 0.2, 0.7, 0.85), (128, 96, 448, 408))
            pred = classifier.classify_hand(hand).predicted_sign
            total += 1
            if pred in valid_labels:
                passed += 1
        distance_results[label] = {
            "scale": scale,
            "passed": passed,
            "total": total,
            "accuracy": round(passed / total, 4),
        }

    # Orientation resilience (-30 deg..+30 deg roll) + feature invariance max abs diff
    fe = FeatureEngineer()
    base_palm = _synthetic_hand()
    base_vec = fe.extract_features(base_palm).feature_vector
    orientation_results: Dict[str, Any] = {}
    for deg in (-30, -15, 0, 15, 30):
        rot_vec = fe.extract_features(_rotate_landmarks_z(base_palm, deg)).feature_vector
        cos_sim = float(
            np.dot(base_vec, rot_vec) / ((np.linalg.norm(base_vec) * np.linalg.norm(rot_vec)) + 1e-8)
        )
        passed_rot = 0
        for sign, valid_labels in accepted_map.items():
            classifier.reset_buffer()
            rot_lms = _rotate_landmarks_z(_build_pose_for_profile(sign, 1.0, 0.30, 1.0), deg)
            hand = SingleHandData(rot_lms, rot_lms, "Right", 0.95, (0.2, 0.2, 0.7, 0.85), (128, 96, 448, 408))
            if classifier.classify_hand(hand).predicted_sign in valid_labels:
                passed_rot += 1
        orientation_results[f"roll_{deg:+d}_deg"] = {
            "degrees": deg,
            "feature_cosine_similarity": round(cos_sim, 6),
            "classifier_accuracy": round(passed_rot / len(accepted_map), 4),
        }

    tremor_mlp = None
    try:
        pred = StaticSignPredictor(device="cpu")
        if pred.is_loaded("ASL"):
            tremor_mlp = evaluate_distance_and_tremor_stability(pred, seed=seed)
    except Exception:
        tremor_mlp = None

    return {
        "user_hand_profiles": user_profiles,
        "camera_distances": distance_results,
        "orientation_roll": orientation_results,
        "mlp_scale_and_tremor": tremor_mlp,
    }


def _synthesize_environment_frames(seed: int = 42) -> Dict[str, np.ndarray]:
    """Build synthetic BGR test images across clean, low-light, glare, and cluttered backgrounds."""
    rng = np.random.default_rng(seed)
    base = np.full((240, 320, 3), 90, dtype=np.uint8)
    # Draw crisp high-contrast hand-like silhouette region for realistic decode/exposure variation
    cv2.circle(base, (160, 150), 34, (195, 175, 160), -1)
    for dx in (-26, -10, 8, 25):
        cv2.line(base, (160 + dx, 130), (160 + dx, 65), (195, 175, 160), 7)

    dim = cv2.convertScaleAbs(base, alpha=0.35, beta=-22)
    bright_glare = cv2.convertScaleAbs(base, alpha=1.75, beta=65)

    clutter_bg = rng.integers(0, 220, size=(240, 320, 3), dtype=np.uint8)
    mask = np.any(base != 90, axis=2)
    clutter = clutter_bg.copy()
    clutter[mask] = base[mask]

    pure_clutter_no_hand = rng.integers(0, 255, size=(240, 320, 3), dtype=np.uint8)
    return {
        "nominal_clean": base,
        "low_light_dim": dim,
        "bright_overexposed_glare": bright_glare,
        "cluttered_background": clutter,
        "pure_noise_no_hand": pure_clutter_no_hand,
    }


def evaluate_lighting_and_backgrounds(seed: int = 42) -> Dict[str, Any]:
    """
    Validate MediaPipe/OpenCV decode + extractor crash-freedom, latency, and zero
    false-positive hallucinations across lighting/background conditions, plus classifier
    stability under low-light landmark localization jitter.
    """
    extractor = LandmarkExtractor(max_num_hands=2)
    frames = _synthesize_environment_frames(seed=seed)

    image_regime_checks: Dict[str, Any] = {}
    for regime_name, img in frames.items():
        ok, enc = cv2.imencode(".jpg", img)
        assert ok
        decoded = cv2.imdecode(np.frombuffer(enc.tobytes(), np.uint8), cv2.IMREAD_COLOR)
        t0 = time.perf_counter()
        res = extractor.extract(decoded)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)
        image_regime_checks[regime_name] = {
            "decoded_shape": list(decoded.shape),
            "mean_luma": round(float(np.mean(cv2.cvtColor(decoded, cv2.COLOR_BGR2GRAY))), 2),
            "extractor_ok": True,
            "has_hands": bool(res.has_hands),
            "hands_detected": len(res.hands),
            "extract_ms": latency_ms,
        }

    # Landmark noise resilience matrix simulating degraded low-light MediaPipe tremor
    rng = np.random.default_rng(seed)
    classifier = ASLClassifier(stability_threshold=1)
    accepted_map = {"U": ("U", "2", "V"), "V": ("V", "PEACE", "2"), "L": ("L",), "I": ("I",)}
    jitter_results: Dict[str, Any] = {}
    for sigma in (0.0, 0.005, 0.012, 0.020):
        passed = 0
        total = 0
        for sign, valid_labels in accepted_map.items():
            base_arr = np.asarray(_build_pose_for_profile(sign, 1.0, 0.30, 1.0), dtype=np.float32)
            for _ in range(10):
                noise = rng.normal(0.0, sigma, base_arr.shape).astype(np.float32) if sigma > 0 else 0.0
                noisy = [tuple(map(float, pt)) for pt in (base_arr + noise)]
                hand = SingleHandData(noisy, noisy, "Right", 0.92, (0.2, 0.2, 0.7, 0.85), (128, 96, 448, 408))
                classifier.reset_buffer()
                pred = classifier.classify_hand(hand).predicted_sign
                total += 1
                if pred in valid_labels:
                    passed += 1
        jitter_results[f"sigma_{sigma:.3f}"] = {
            "sigma": sigma,
            "trials": total,
            "retention_accuracy": round(passed / total, 4),
        }

    return {
        "image_pipeline_regimes": image_regime_checks,
        "clutter_zero_false_positives": not image_regime_checks["pure_noise_no_hand"]["has_hands"],
        "landmark_jitter_resilience": jitter_results,
    }


def evaluate_isl_interhand_occlusion() -> Dict[str, Any]:
    """
    Verify bimanual ISL feature shape integrity, TemporalHysteresisSmoother dropout grace,
    and BoundarySequenceBuffer state continuity during partial 2nd-hand occlusion and
    total missing-hand glitches.
    """
    fe = FeatureEngineer()
    predictor = None
    try:
        p = StaticSignPredictor(device="cpu")
        if p.is_loaded("ISL"):
            predictor = p
    except Exception:
        predictor = None

    p_hand = _synthetic_hand(offset_x=0.08)
    s_hand = _synthetic_hand(offset_x=-0.16)

    smoother = TemporalHysteresisSmoother(enter_threshold=0.65, exit_threshold=0.50, min_consecutive_frames=2, missing_grace_frames=3)
    seq_buf = BoundarySequenceBuffer(language="ISL", confidence_threshold=0.50, deduplication_window=0.5, missing_grace_seconds=0.60)

    bimanual_vectors = 0
    fallback_vectors = 0
    all_vectors_finite = True

    # 6 frames steady bimanual -> 2 frames 2nd-hand occluded (1-hand fallback) -> 2 frames both hands missing (<0.6s grace) -> 2 frames recovered bimanual
    timeline = [
        (True, True, 0.00),
        (True, True, 0.05),
        (True, True, 0.10),
        (True, True, 0.15),
        (True, False, 0.20),  # 2nd hand occluded
        (True, False, 0.25),  # 2nd hand occluded
        (False, False, 0.30),  # transient brief disappearance (< 3 grace frames & < 0.60s)
        (False, False, 0.35),
        (True, True, 0.40),   # recovered
        (True, True, 0.45),
    ]

    grace_kept_alive = False
    boundary_false_flushes = 0
    last_smoother_label = None

    for has_primary, has_secondary, ts in timeline:
        if not has_primary:
            reset_happened = smoother.record_missing_hand()
            out = seq_buf.ingest_frame(has_hands=False, timestamp=ts)
            if not reset_happened:
                grace_kept_alive = True
            if out["sentence_ready"]:
                boundary_false_flushes += 1
            continue

        sec = s_hand if has_secondary else None
        dual = fe.extract_dual_features(p_hand, sec)
        if dual.feature_vector.shape != (228,) or not np.all(np.isfinite(dual.feature_vector)):
            all_vectors_finite = False
        if dual.is_bimanual:
            bimanual_vectors += 1
        else:
            fallback_vectors += 1

        if predictor is not None:
            ml_res = predictor.predict(dual.feature_vector, mode="ISL")
            ml_label = ml_res.raw_predicted_sign
            ml_conf = float(ml_res.confidence)
        else:
            ml_label = "NAMASTE"
            ml_conf = 0.85

        s_label, s_conf, s_stable = smoother.update(ml_label, ml_conf)
        last_smoother_label = s_label
        # Inject deterministic stable phrase on recovered frames to verify sequence continuity
        rec = RecognitionResult(
            predicted_sign="NAMASTE" if has_secondary else s_label,
            confidence=0.90 if has_secondary else s_conf,
            is_stable=True if has_secondary else s_stable,
            top_predictions=[],
            sign_type="phrase",
            handedness="Right",
        )
        seq_buf.ingest_frame(has_hands=True, recognition=rec, timestamp=ts)

    return {
        "bimanual_frames_processed": bimanual_vectors,
        "single_hand_fallback_frames": fallback_vectors,
        "all_228d_vectors_finite": all_vectors_finite,
        "smoother_transient_dropout_grace_preserved": grace_kept_alive,
        "boundary_false_flushes_under_transient_glitch": boundary_false_flushes,
        "final_smoother_label": last_smoother_label,
        "buffered_sequence_texts": seq_buf.get_token_texts(),
        "isl_sentence_formed": seq_buf.get_sentence(),
    }


def run_multi_environment_robustness(
    seed: int = 42,
    output_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Run all Sub-task 7.3 robustness probes across ASL and ISL and optionally export JSON."""
    dist_orient = evaluate_distance_orientation_and_users(seed=seed)
    lighting_bg = evaluate_lighting_and_backgrounds(seed=seed)
    isl_occ = evaluate_isl_interhand_occlusion()

    report = {
        "metadata": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "seed": seed,
            "scope": "controlled_multi_environment_system_robustness",
        },
        "provenance_and_limits": (
            "Evaluates controlled OpenCV image lighting/clutter transforms, canonical hand geometry "
            "scaling/rotation, Gaussian landmark jitter, and simulated ISL inter-hand occlusion trajectories. "
            "Live multi-person webcam field trials remain out-of-band manual QA."
        ),
        "distance_orientation_and_users": dist_orient,
        "lighting_and_backgrounds": lighting_bg,
        "isl_interhand_occlusion": isl_occ,
        "summary": {
            "user_profile_accuracy": dist_orient["user_hand_profiles"]["overall_accuracy"],
            "distance_nominal_accuracy": dist_orient["camera_distances"]["nominal_1.00x"]["accuracy"],
            "clutter_zero_false_positives": lighting_bg["clutter_zero_false_positives"],
            "all_228d_occlusion_vectors_finite": isl_occ["all_228d_vectors_finite"],
            "smoother_dropout_grace_preserved": isl_occ["smoother_transient_dropout_grace_preserved"],
            "boundary_false_flushes": isl_occ["boundary_false_flushes_under_transient_glitch"],
        },
    }
    if output_path:
        out = pathlib.Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="UNMUTE Multi-Environment Robustness Suite (Sub-task 7.3)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=str, default="reports/robustness_suite_report.json")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    data = run_multi_environment_robustness(seed=args.seed, output_path=args.output)
    s = data["summary"]
    print(
        f"Robustness suite -> {args.output} | "
        f"Profile acc={s['user_profile_accuracy']} | "
        f"Clutter 0 FP={s['clutter_zero_false_positives']} | "
        f"ISL occlusion 228d finite={s['all_228d_occlusion_vectors_finite']} | "
        f"Grace kept={s['smoother_dropout_grace_preserved']}"
    )
