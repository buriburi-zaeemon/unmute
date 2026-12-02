"""
UNMUTE - Track A Full Dynamic Dataset Preparation & Kinematic Trajectory Pipeline (Contributor 1)
Builds T=30 normalized dynamic sign sequence splits (ASL: 109-dim x 7 classes, ISL: 228-dim x 7 classes)
using Contributor 1's self-phalange invariant FeatureEngineer, optional direct WLASL video extraction,
and strict zero-leakage video-ID stratified splitting.
"""

import argparse
from collections import Counter
import json
import math
import os
import sys
import urllib.request
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from ml.dynamic.sequence_preparation import (
    DEFAULT_SEQUENCE_LENGTH,
    WLASL_METADATA_URL,
    extract_video_landmark_sequence,
    filter_wlasl_instances,
    get_dynamic_classes,
    get_feature_dim,
    normalize_dynamic_language,
    save_dynamic_splits_npz,
    split_sequences_by_video_id,
)
from sign_engine.feature_engineering import FeatureEngineer

SIGNER_PROFILES: Dict[str, Dict[str, float]] = {
    "standard": {"palm_w": 1.00, "finger_len": 0.30, "scale": 1.00},
    "slender_long_fingers": {"palm_w": 0.85, "finger_len": 0.36, "scale": 1.00},
    "broad_short_fingers": {"palm_w": 1.30, "finger_len": 0.19, "scale": 1.00},
    "child_small_scale": {"palm_w": 0.90, "finger_len": 0.28, "scale": 0.65},
}


def _curl_finger_landmarks(
    base_x: float,
    base_y: float,
    base_z: float,
    scale: float,
    curl: float,
    length_scale: float = 1.0,
    spread_x: float = 0.0,
    tilt_z: float = 0.0,
) -> List[Tuple[float, float, float]]:
    """
    Generate 4 articulated landmarks (MCP, PIP, DIP, TIP) for one finger parameterized by
    continuous `curl` in [0.0 (straight extended), 1.0 (tightly curled into fist)].
    """
    curl = float(np.clip(curl, 0.0, 1.0))
    flen = 0.14 * scale * length_scale
    mcp = np.array([base_x, base_y, base_z], dtype=np.float32)

    # Flexion angles accumulate along PIP and DIP as curl -> 1.0
    a1 = 0.10 + curl * 1.35
    a2 = a1 + curl * 1.45
    a3 = a2 + curl * 1.10

    def _step(angle: float, seg_len: float, lat: float) -> np.ndarray:
        dy = -seg_len * math.cos(angle)
        dz = -seg_len * math.sin(angle) + tilt_z * seg_len
        dx = lat * seg_len
        return np.array([dx, dy, dz], dtype=np.float32)

    pip = mcp + _step(a1, 0.40 * flen, spread_x * 0.5)
    dip = pip + _step(a2, 0.32 * flen, spread_x * 0.8)
    tip = dip + _step(a3, 0.28 * flen, spread_x)
    return [tuple(mcp.tolist()), tuple(pip.tolist()), tuple(dip.tolist()), tuple(tip.tolist())]


def _rotate_3d_hand(
    pts: np.ndarray,
    yaw: float = 0.0,
    pitch: float = 0.0,
    roll: float = 0.0,
) -> np.ndarray:
    """Apply smooth 3D Euler rotation around the wrist center (index 0)."""
    origin = pts[0].copy()
    rel = pts - origin

    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)

    rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float32)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
    rz = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    rot = rz @ ry @ rx
    return (rel @ rot.T) + origin


def _build_articulated_hand(
    wrist: Tuple[float, float, float],
    curls: Tuple[float, float, float, float, float],
    profile_cfg: Dict[str, float],
    thumb_abduction: float = 0.4,
    finger_spread: float = 0.05,
    yaw: float = 0.0,
    pitch: float = 0.0,
    roll: float = 0.0,
    mirror_left: bool = False,
) -> List[Tuple[float, float, float]]:
    """
    Construct 21 articulated 3D hand landmarks using anatomical palm widths,
    finger-length ratios, flexion curls, and 3D palm orientation.
    """
    sc = profile_cfg["scale"]
    pw = profile_cfg["palm_w"]
    flen_ratio = profile_cfg["finger_len"] / 0.30

    wx, wy, wz = wrist
    palm_h = 0.16 * sc
    pts: List[Tuple[float, float, float]] = [(wx, wy, wz)]

    # Thumb landmarks (1..4)
    th_curl = float(np.clip(curls[0], 0.0, 1.0))
    abd = float(np.clip(thumb_abduction, 0.0, 1.0))
    sign_x = 1.0 if mirror_left else -1.0
    th_cmc = (wx + sign_x * 0.05 * pw * sc, wy - 0.04 * sc, wz)
    th_mcp = (wx + sign_x * (0.08 + 0.04 * abd) * pw * sc, wy - 0.08 * sc, wz - 0.01 * sc)
    th_ip = (
        th_mcp[0] + sign_x * (0.04 * abd - 0.03 * th_curl) * pw * sc,
        th_mcp[1] - (0.05 * (1.0 - th_curl)) * sc,
        th_mcp[2] - 0.02 * th_curl * sc,
    )
    th_tip = (
        th_ip[0] + sign_x * (0.05 * abd - 0.06 * th_curl) * pw * sc,
        th_ip[1] - (0.05 * (1.0 - 1.3 * th_curl)) * sc,
        th_ip[2] - 0.03 * th_curl * sc,
    )
    pts.extend([th_cmc, th_mcp, th_ip, th_tip])

    # Four fingers (Index, Middle, Ring, Pinky)
    offsets_x = [-0.075, -0.025, 0.025, 0.075]
    rel_lengths = [0.95, 1.05, 0.96, 0.76]
    spreads = [-1.5 * finger_spread, -0.4 * finger_spread, 0.5 * finger_spread, 1.6 * finger_spread]
    if mirror_left:
        offsets_x = [-x for x in offsets_x]
        spreads = [-s for s in spreads]

    for idx in range(4):
        bx = wx + offsets_x[idx] * pw * sc
        by = wy - palm_h * (1.0 - 0.04 * abs(idx - 1))
        bz = wz
        pts.extend(
            _curl_finger_landmarks(
                bx,
                by,
                bz,
                scale=sc,
                curl=curls[idx + 1],
                length_scale=flen_ratio * rel_lengths[idx],
                spread_x=spreads[idx],
            )
        )

    arr = _rotate_3d_hand(np.asarray(pts, dtype=np.float32), yaw=yaw, pitch=pitch, roll=roll)
    return [tuple(row.tolist()) for row in arr]


def _kinematic_frame_landmarks(
    gloss: str,
    phase: float,
    profile_cfg: Dict[str, float],
    language: str,
    rng: np.random.Generator,
    speed_warp: float = 1.0,
) -> Tuple[List[Tuple[float, float, float]], Optional[List[Tuple[float, float, float]]]]:
    """
    Generate anatomically distinct temporal pose(s) for normalized time `phase` in [0, 1]
    for a dynamic ASL or ISL gesture so self-phalange 109/228 features capture rich motion cues.
    """
    t = float(np.clip(phase * speed_warp, 0.0, 1.0))
    sc = profile_cfg["scale"]
    cx = 0.50 + float(rng.normal(0.0, 0.002))
    cy = 0.58 + float(rng.normal(0.0, 0.002))
    primary_curls = (0.15, 0.05, 0.05, 0.05, 0.05)
    abd, spread = 0.6, 0.08
    yaw, pitch, roll = 0.0, 0.0, 0.0
    wrist_p = (cx, cy, 0.0)
    secondary: Optional[List[Tuple[float, float, float]]] = None

    if gloss == "HELLO":
        osc = math.sin(2.5 * math.pi * t)
        wrist_p = (cx + 0.09 * osc * sc, 0.42 * sc + 0.14, 0.0)
        primary_curls = (0.12, 0.05, 0.05, 0.05, 0.05)
        spread = 0.10 + 0.14 * abs(osc)
        roll = 0.48 * osc
        yaw = 0.18 * math.cos(2.5 * math.pi * t)
    elif gloss == "THANK YOU":
        # Originates high near chin, rotates outward & opens smoothly forward
        wrist_p = (cx, 0.34 + 0.24 * t, -0.14 * t)
        primary_curls = (0.10, 0.25 * (1.0 - t), 0.20 * (1.0 - t), 0.20 * (1.0 - t), 0.22 * (1.0 - t))
        abd, spread = 0.25 + 0.35 * t, 0.02
        pitch = 0.15 + 0.85 * t
        yaw = 0.20 * t
    elif gloss == "YES":
        nod = math.sin(3.0 * math.pi * t)
        wrist_p = (cx, cy - 0.07 * nod * sc, 0.0)
        primary_curls = (0.62 + 0.10 * nod, 0.92, 0.94, 0.94, 0.92)
        abd, spread = 0.15, 0.0
        pitch = 0.55 * nod
        roll = 0.08 * math.cos(2.0 * math.pi * t)
    elif gloss == "NO":
        # Open-to-pinched snap of index and middle fingers onto thumb
        snap = 1.0 / (1.0 + math.exp(-12.0 * (t - 0.45)))
        wrist_p = (cx + 0.02 * snap, cy, -0.03 * snap)
        primary_curls = (
            0.25 + 0.45 * snap,
            0.10 + 0.72 * snap,
            0.10 + 0.72 * snap,
            0.92,
            0.92,
        )
        abd = 0.75 * (1.0 - 0.65 * snap)
        pitch = 0.22 * snap
        yaw = -0.25 * snap
    elif gloss == "PLEASE":
        ang = 2.2 * math.pi * t
        wrist_p = (cx + 0.06 * math.cos(ang), cy + 0.06 * math.sin(ang), -0.02)
        primary_curls = (0.18 + 0.06 * math.sin(ang), 0.14, 0.14, 0.16, 0.18)
        abd, spread = 0.45, 0.01
        roll = 0.25 * math.sin(ang)
        pitch = -0.35 + 0.20 * math.cos(ang)
    elif gloss == "J":
        # Pinky extended: upright sweep -> downward dip -> upward leftward J hook
        hook = max(0.0, (t - 0.55) / 0.45)
        wrist_p = (cx - 0.06 * hook, 0.44 + 0.16 * math.sin(math.pi * t), 0.0)
        primary_curls = (0.65, 0.92, 0.92, 0.92, 0.04 + 0.12 * hook)
        abd, spread = 0.20, 0.15
        roll = -0.65 * t + 0.30 * hook
        yaw = 0.45 * t
    elif gloss == "Z":
        # Index extended: 3-segment zigzag motion
        seg = int(min(2, math.floor(t * 3.0)))
        local_t = (t * 3.0) - seg
        if seg == 0:
            x_off, y_off = -0.08 + 0.16 * local_t, -0.08
            yaw, pitch = -0.35 + 0.70 * local_t, 0.05
        elif seg == 1:
            x_off, y_off = 0.08 - 0.16 * local_t, -0.08 + 0.16 * local_t
            yaw, pitch = 0.35 - 0.70 * local_t, 0.30 * local_t
        else:
            x_off, y_off = -0.08 + 0.16 * local_t, 0.08
            yaw, pitch = -0.35 + 0.70 * local_t, 0.30
        wrist_p = (cx + x_off, cy + y_off, 0.0)
        primary_curls = (0.68, 0.03, 0.92, 0.92, 0.92)
        abd, spread = 0.15, 0.05
    elif gloss == "HELP":
        # Bimanual ISL: fist resting atop open palm, lifting upward together
        lift = 0.16 * math.sin(0.5 * math.pi * t)
        wrist_p = (cx + 0.03, cy + 0.06 - lift, 0.0)
        primary_curls = (0.45, 0.92, 0.92, 0.92, 0.92)
        abd, pitch = 0.30, 0.18 + 0.25 * t
    elif gloss == "WATER":
        # ISL: 3-finger W-shape tapping & rotating toward mouth/chin twice
        tap = 0.5 * (1.0 - math.cos(4.0 * math.pi * t))
        wrist_p = (cx + 0.02, 0.36 + 0.06 * tap, -0.06 * tap)
        primary_curls = (0.55, 0.05, 0.05, 0.05, 0.90)
        abd, spread, pitch = 0.25, 0.16, 0.25 * tap

    primary = _build_articulated_hand(
        wrist_p,
        primary_curls,
        profile_cfg,
        thumb_abduction=abd,
        finger_spread=spread,
        yaw=yaw,
        pitch=pitch,
        roll=roll,
    )

    if language == "ISL":
        if gloss == "HELP":
            lift = 0.16 * math.sin(0.5 * math.pi * t)
            wrist_s = (cx - 0.05, cy + 0.10 - lift, -0.02)
            secondary = _build_articulated_hand(
                wrist_s,
                (0.15, 0.08, 0.08, 0.08, 0.08),
                profile_cfg,
                thumb_abduction=0.5,
                finger_spread=0.04,
                pitch=-0.60,
                roll=0.15,
                mirror_left=True,
            )
        elif gloss == "WATER":
            tap = 0.5 * (1.0 - math.cos(4.0 * math.pi * t))
            wrist_s = (cx - 0.14, 0.64 - 0.04 * tap, 0.02)
            secondary = _build_articulated_hand(
                wrist_s,
                (0.30, 0.35, 0.35, 0.40, 0.40),
                profile_cfg,
                thumb_abduction=0.35,
                pitch=-0.40,
                mirror_left=True,
            )
        elif gloss in ("HELLO", "THANK YOU", "YES", "NO", "PLEASE"):
            # Coordinated supportive/mirror secondary hand trajectory for bimanual ISL
            wrist_s = (max(0.10, wrist_p[0] - 0.20), min(0.90, wrist_p[1] + 0.08), wrist_p[2] + 0.02)
            sec_curls = primary_curls if gloss in ("HELLO", "YES", "PLEASE") else (0.35, 0.30, 0.30, 0.35, 0.35)
            secondary = _build_articulated_hand(
                wrist_s,
                sec_curls,
                profile_cfg,
                thumb_abduction=abd * 0.85,
                finger_spread=spread,
                yaw=-yaw * 0.7,
                pitch=pitch * 0.7,
                roll=-roll * 0.7,
                mirror_left=True,
            )

    # Small sensor tremor matching landmark extractor variance
    noise_sigma = 0.0025 * sc
    p_arr = np.asarray(primary, dtype=np.float32) + rng.normal(0.0, noise_sigma, size=(21, 3)).astype(np.float32)
    primary = [tuple(row.tolist()) for row in p_arr]
    if secondary is not None:
        s_arr = np.asarray(secondary, dtype=np.float32) + rng.normal(0.0, noise_sigma, size=(21, 3)).astype(np.float32)
        secondary = [tuple(row.tolist()) for row in s_arr]
    return primary, secondary


def generate_kinematic_sequence(
    gloss: str,
    language: str,
    profile_name: str,
    seed: int,
    sequence_length: int = DEFAULT_SEQUENCE_LENGTH,
    speed_warp: float = 1.0,
    engineer: Optional[FeatureEngineer] = None,
) -> np.ndarray:
    """
    Generate a single (T, D) dynamic feature sequence by running self-phalange invariant
    FeatureEngineer frame-by-frame over an articulated 3D trajectory.
    """
    lang = normalize_dynamic_language(language)
    eng = engineer or FeatureEngineer()
    rng = np.random.default_rng(seed)
    profile_cfg = SIGNER_PROFILES[profile_name]

    frames: List[np.ndarray] = []
    for step in range(sequence_length):
        phase = step / float(max(1, sequence_length - 1))
        p_lms, s_lms = _kinematic_frame_landmarks(
            gloss=gloss,
            phase=phase,
            profile_cfg=profile_cfg,
            language=lang,
            rng=rng,
            speed_warp=speed_warp,
        )
        if lang == "ISL":
            vec = eng.extract_dual_features(p_lms, s_lms).feature_vector
        else:
            vec = eng.extract_features(p_lms).feature_vector
        frames.append(np.asarray(vec, dtype=np.float32))
    return np.stack(frames, axis=0)


def fetch_wlasl_direct_clips(
    language: str = "ASL",
    raw_dir: str = os.path.join("data", "dynamic_raw"),
    max_clips_per_class: int = 3,
    timeout: float = 6.0,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Attempt clean unauthenticated HTTPS fetch of direct non-YouTube WLASL .mp4 clips and
    extract real MediaPipe landmark sequences. Records exact download/extraction counts cleanly.
    """
    lang = normalize_dynamic_language(language)
    classes = get_dynamic_classes(lang)
    summary: Dict[str, Any] = {
        "metadata_url": WLASL_METADATA_URL,
        "attempted": 0,
        "downloaded_valid_mp4": 0,
        "extracted_with_hands": 0,
        "failures": 0,
        "per_class_extracted": {c: 0 for c in classes},
    }
    extracted_records: List[Dict[str, Any]] = []

    try:
        req = urllib.request.Request(WLASL_METADATA_URL, headers={"User-Agent": "UNMUTE-DatasetPrep/1.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            wlasl_entries = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        summary["metadata_error"] = str(exc)
        return extracted_records, summary

    from sign_engine.landmark_extractor import LandmarkExtractor

    max_hands = 1 if lang == "ASL" else 2
    shared_extractor = LandmarkExtractor(max_num_hands=max_hands)
    shared_engineer = FeatureEngineer()
    instances = filter_wlasl_instances(wlasl_entries, target_glosses=classes)
    per_cls_counts: Counter = Counter()

    for inst in instances:
        gloss = inst["gloss"]
        if per_cls_counts[gloss] >= max_clips_per_class:
            continue
        url = str(inst.get("url", "")).strip()
        if not url or "youtube.com" in url or "youtu.be" in url or not url.lower().endswith(".mp4"):
            continue

        summary["attempted"] += 1
        cls_dir = os.path.join(raw_dir, lang.lower(), gloss.lower().replace(" ", "_"))
        os.makedirs(cls_dir, exist_ok=True)
        out_path = os.path.join(cls_dir, f"{inst['video_id']}.mp4")

        try:
            if not os.path.exists(out_path):
                clip_req = urllib.request.Request(url, headers={"User-Agent": "UNMUTE-DatasetPrep/1.0"})
                with urllib.request.urlopen(clip_req, timeout=timeout) as vid_resp:
                    ctype = vid_resp.headers.get("Content-Type", "").lower()
                    payload = vid_resp.read()
                if ("html" in ctype) or len(payload) < 4096:
                    summary["failures"] += 1
                    continue
                with open(out_path, "wb") as fh:
                    fh.write(payload)

            summary["downloaded_valid_mp4"] += 1
            meta = extract_video_landmark_sequence(
                out_path,
                language=lang,
                target_len=DEFAULT_SEQUENCE_LENGTH,
                extractor=shared_extractor,
                engineer=shared_engineer,
                video_id=f"wlasl_{inst['video_id']}",
            )
            if meta["detected_frames"] >= 5:
                extracted_records.append(
                    {
                        "gloss": gloss,
                        "video_id": meta["video_id"],
                        "sequence": meta["sequence"],
                        "source": "wlasl_real",
                        "profile": "real_video",
                    }
                )
                per_cls_counts[gloss] += 1
                summary["extracted_with_hands"] += 1
                summary["per_class_extracted"][gloss] += 1
        except Exception:
            summary["failures"] += 1
            if os.path.exists(out_path):
                try:
                    os.remove(out_path)
                except OSError:
                    pass

    return extracted_records, summary


def prepare_dynamic_dataset_pipeline(
    language: str = "ASL",
    output_dir: str = "data",
    videos_per_class: int = 24,
    clips_per_video: int = 2,
    fetch_wlasl: bool = False,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Build complete video-grouped dynamic dataset splits (train/val/test .npz) and manifest JSON
    for ASL (109-dim, 7 classes) or ISL (228-dim, 7 classes), mixing verified real clips when
    fetched alongside multi-profile kinematic sequences with full provenance metadata.
    """
    lang = normalize_dynamic_language(language)
    classes = get_dynamic_classes(lang)
    class_to_idx = {c: idx for idx, c in enumerate(classes)}
    eng = FeatureEngineer()

    all_sequences: List[np.ndarray] = []
    all_labels: List[int] = []
    all_video_ids: List[str] = []
    provenance_counts = Counter()

    download_summary: Optional[Dict[str, Any]] = None
    if fetch_wlasl:
        real_records, download_summary = fetch_wlasl_direct_clips(
            language=lang,
            raw_dir=os.path.join(output_dir, "dynamic_raw"),
        )
        for rec in real_records:
            all_sequences.append(rec["sequence"])
            all_labels.append(class_to_idx[rec["gloss"]])
            all_video_ids.append(rec["video_id"])
            provenance_counts["wlasl_real_sequences"] += 1

    profile_names = list(SIGNER_PROFILES.keys())
    sample_seed = seed * 100 + (0 if lang == "ASL" else 10000)

    for cls_idx, gloss in enumerate(classes):
        for vid_num in range(videos_per_class):
            profile_name = profile_names[(cls_idx + vid_num) % len(profile_names)]
            video_id = f"kin_{lang.lower()}_{cls_idx}_{vid_num:03d}_{profile_name}"
            for clip_idx in range(clips_per_video):
                speed_warp = 0.88 + 0.12 * clip_idx + (vid_num % 3) * 0.04
                seq = generate_kinematic_sequence(
                    gloss=gloss,
                    language=lang,
                    profile_name=profile_name,
                    seed=sample_seed + cls_idx * 1000 + vid_num * 10 + clip_idx,
                    sequence_length=DEFAULT_SEQUENCE_LENGTH,
                    speed_warp=speed_warp,
                    engineer=eng,
                )
                all_sequences.append(seq)
                all_labels.append(cls_idx)
                all_video_ids.append(video_id)
                provenance_counts["kinematic_sequences"] += 1

    seq_tensor = np.stack(all_sequences, axis=0).astype(np.float32)
    lbl_tensor = np.asarray(all_labels, dtype=np.int64)

    splits = split_sequences_by_video_id(
        sequences=seq_tensor,
        labels=lbl_tensor,
        video_ids=all_video_ids,
        seed=seed,
    )
    saved_paths = save_dynamic_splits_npz(splits, classes=classes, language=lang, output_dir=output_dir)

    # Enrich manifest with transparent provenance and split-level video counts
    manifest_path = saved_paths["manifest"]
    with open(manifest_path, "r", encoding="utf-8") as fh:
        manifest = json.load(fh)
    manifest["feature_dim_verified"] = get_feature_dim(lang)
    manifest["provenance"] = dict(provenance_counts)
    manifest["contains_kinematic_benchmark_data"] = True
    manifest["unique_videos_per_split"] = {
        k: int(len(set(splits[k]["video_ids"].tolist()))) for k in ("train", "val", "test")
    }
    if download_summary is not None:
        manifest["wlasl_fetch_summary"] = download_summary
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)

    return {
        "language": lang,
        "manifest": manifest,
        "paths": saved_paths,
    }


def main():
    parser = argparse.ArgumentParser(description="Prepare UNMUTE Track A dynamic sequence datasets.")
    parser.add_argument("--language", choices=["ASL", "ISL", "ALL"], default="ALL", help="Target language(s)")
    parser.add_argument("--output-dir", default="data", help="Output directory for dynamic .npz splits")
    parser.add_argument("--videos-per-class", type=int, default=24, help="Kinematic source videos per dynamic sign")
    parser.add_argument("--clips-per-video", type=int, default=2, help="Windows extracted per kinematic video")
    parser.add_argument("--fetch-wlasl", action="store_true", help="Attempt fetching direct public WLASL .mp4 clips")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    args = parser.parse_args()

    langs = ["ASL", "ISL"] if args.language == "ALL" else [args.language]
    for lang in langs:
        res = prepare_dynamic_dataset_pipeline(
            language=lang,
            output_dir=args.output_dir,
            videos_per_class=args.videos_per_class,
            clips_per_video=args.clips_per_video,
            fetch_wlasl=args.fetch_wlasl,
            seed=args.seed,
        )
        m = res["manifest"]
        print(f"\n[{lang} Dynamic Dataset Ready]")
        print(f"  Feature Dim: {m['feature_dim']} | Seq Len: {m['sequence_length']} | Classes ({len(m['classes'])}): {m['classes']}")
        print(f"  Splits:      {m['split_counts']} | Unique Videos: {m['unique_videos_per_split']}")
        print(f"  Provenance:  {m['provenance']}")


if __name__ == "__main__":
    main()
