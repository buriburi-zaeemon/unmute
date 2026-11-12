"""
UNMUTE - Track A Dynamic Sequence Preparation Pipeline (Contributor 1)
Reuses Contributor 1's self-phalange invariant LandmarkExtractor and FeatureEngineer
across rolling/fixed T=30 video windows for ASL (109-dim) and ISL (228-dim), with
strict zero-leakage video-level stratified dataset splitting.
"""

from collections import defaultdict
import json
import os
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from ml.data.labels import ASL_DYNAMIC_SIGNS, ISL_DYNAMIC_SIGNS
from sign_engine.feature_engineering import FeatureEngineer

DEFAULT_SEQUENCE_LENGTH: int = 30
ASL_FEATURE_DIM: int = FeatureEngineer.SINGLE_HAND_FEATURES
ISL_FEATURE_DIM: int = FeatureEngineer.DUAL_HAND_FEATURES
WLASL_METADATA_URL: str = (
    "https://raw.githubusercontent.com/dxli94/WLASL/master/start_kit/WLASL_v0.3.json"
)


def normalize_dynamic_language(language: str) -> str:
    """Normalize and validate supported dynamic recognition languages."""
    lang = str(language).strip().upper()
    if lang not in ("ASL", "ISL"):
        raise ValueError(f"Unsupported dynamic language '{language}'. Must be 'ASL' or 'ISL'.")
    return lang


def get_dynamic_classes(language: str) -> List[str]:
    """Return ordered canonical dynamic classes for ASL or ISL."""
    lang = normalize_dynamic_language(language)
    return list(ASL_DYNAMIC_SIGNS if lang == "ASL" else ISL_DYNAMIC_SIGNS)


def get_feature_dim(language: str) -> int:
    """Return per-frame feature dimension (109 ASL / 228 ISL)."""
    lang = normalize_dynamic_language(language)
    return ASL_FEATURE_DIM if lang == "ASL" else ISL_FEATURE_DIM


def resample_or_pad_sequence(
    sequence: np.ndarray,
    target_len: int = DEFAULT_SEQUENCE_LENGTH,
    expected_dim: Optional[int] = None,
) -> np.ndarray:
    """
    Normalize a variable-length (T_raw, D) temporal sequence into a fixed-length
    (target_len, D) float32 array using linear interpolation or zero-padding.
    """
    if target_len <= 0:
        raise ValueError(f"target_len must be positive, got {target_len}.")

    arr = np.asarray(sequence, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D sequence array (T, D), got shape {arr.shape}.")

    raw_len, feat_dim = arr.shape
    if expected_dim is not None and feat_dim != expected_dim:
        raise ValueError(f"Expected feature dim {expected_dim}, got {feat_dim}.")

    if raw_len == 0:
        return np.zeros((target_len, feat_dim), dtype=np.float32)

    if raw_len == target_len:
        return arr.astype(np.float32, copy=True)

    # Zero-pad very short sequences only after scaling existing frames cleanly, or interpolate
    if raw_len == 1:
        padded = np.zeros((target_len, feat_dim), dtype=np.float32)
        padded[0] = arr[0]
        return padded

    if raw_len < target_len:
        # Preserve raw temporal spacing via linear interpolation across [0, raw_len - 1]
        src_x = np.linspace(0.0, float(raw_len - 1), num=raw_len, dtype=np.float32)
        dst_x = np.linspace(0.0, float(raw_len - 1), num=target_len, dtype=np.float32)
    else:
        src_x = np.linspace(0.0, 1.0, num=raw_len, dtype=np.float32)
        dst_x = np.linspace(0.0, 1.0, num=target_len, dtype=np.float32)

    resampled = np.empty((target_len, feat_dim), dtype=np.float32)
    for col in range(feat_dim):
        resampled[:, col] = np.interp(dst_x, src_x, arr[:, col])
    return resampled


def filter_wlasl_instances(
    wlasl_entries: Sequence[Dict[str, Any]],
    target_glosses: Optional[Iterable[str]] = None,
) -> List[Dict[str, Any]]:
    """
    Filter raw WLASL_v0.3.json gloss records down to normalized target dynamic classes
    without fabricating or altering source video metadata.
    """
    targets = {
        str(g).strip().upper()
        for g in (target_glosses if target_glosses is not None else ASL_DYNAMIC_SIGNS)
    }
    records: List[Dict[str, Any]] = []
    for entry in wlasl_entries:
        gloss = str(entry.get("gloss", "")).strip().upper()
        if gloss not in targets:
            continue
        for inst in entry.get("instances", []):
            vid = str(inst.get("video_id", "")).strip()
            if not vid:
                continue
            records.append(
                {
                    "gloss": gloss,
                    "video_id": vid,
                    "signer_id": inst.get("signer_id"),
                    "fps": inst.get("fps", 25),
                    "frame_start": inst.get("frame_start", 1),
                    "frame_end": inst.get("frame_end", -1),
                    "split": inst.get("split", "train"),
                    "url": inst.get("url", ""),
                    "source": inst.get("source", ""),
                }
            )
    return records


def extract_video_landmark_sequence(
    video_path: str,
    language: str = "ASL",
    target_len: int = DEFAULT_SEQUENCE_LENGTH,
    extractor: Optional[Any] = None,
    engineer: Optional[FeatureEngineer] = None,
    video_id: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Extract an invariant (target_len, D) dynamic landmark feature sequence from a video file.
    Uses LandmarkExtractor (1 hand ASL / 2 hands ISL) and Contributor 1's self-phalange
    FeatureEngineer so dynamic features remain invariant to hand scale and camera distance.
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    lang = normalize_dynamic_language(language)
    feat_dim = get_feature_dim(lang)
    max_hands = 1 if lang == "ASL" else 2

    if extractor is None:
        from sign_engine.landmark_extractor import LandmarkExtractor

        extractor = LandmarkExtractor(max_num_hands=max_hands)
    if engineer is None:
        engineer = FeatureEngineer()

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video capture for '{video_path}'.")

    fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
    raw_vectors: List[np.ndarray] = []
    total_frames = 0
    detected_frames = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            total_frames += 1
            hand_res = extractor.extract(frame)
            if not hand_res.has_hands or not hand_res.hands:
                raw_vectors.append(np.zeros(feat_dim, dtype=np.float32))
                continue

            detected_frames += 1
            primary = hand_res.hands[0].landmarks
            if lang == "ISL":
                secondary = hand_res.hands[1].landmarks if len(hand_res.hands) > 1 else None
                vec = engineer.extract_dual_features(primary, secondary).feature_vector
            else:
                vec = engineer.extract_features(primary).feature_vector
            raw_vectors.append(np.asarray(vec, dtype=np.float32))
    finally:
        cap.release()

    raw_array = (
        np.stack(raw_vectors, axis=0)
        if raw_vectors
        else np.zeros((0, feat_dim), dtype=np.float32)
    )
    normalized_seq = resample_or_pad_sequence(raw_array, target_len=target_len, expected_dim=feat_dim)

    return {
        "video_id": video_id or os.path.splitext(os.path.basename(video_path))[0],
        "language_mode": lang,
        "sequence_length": int(target_len),
        "feature_dim": int(feat_dim),
        "fps": fps,
        "total_frames": int(total_frames),
        "detected_frames": int(detected_frames),
        "sequence": normalized_seq,
    }


def split_sequences_by_video_id(
    sequences: np.ndarray,
    labels: np.ndarray,
    video_ids: Sequence[str],
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> Dict[str, Dict[str, np.ndarray]]:
    """
    Stratified group split ensuring every sequence sharing a `video_id` stays in a single
    partition (zero contiguous-frame data leakage between train, validation, and test).
    """
    total_ratio = train_ratio + val_ratio + test_ratio
    if abs(total_ratio - 1.0) > 1e-5:
        raise ValueError(f"Split ratios must sum to 1.0, got {total_ratio:.4f}.")

    seq_arr = np.asarray(sequences, dtype=np.float32)
    lbl_arr = np.asarray(labels, dtype=np.int64)
    vid_arr = np.asarray([str(v) for v in video_ids])

    if not (len(seq_arr) == len(lbl_arr) == len(vid_arr)):
        raise ValueError("sequences, labels, and video_ids must have identical length.")

    # Group sequence indices by unique (label, video_id)
    rng = np.random.default_rng(seed)
    class_to_vids: Dict[int, List[str]] = defaultdict(list)
    vid_to_indices: Dict[str, List[int]] = defaultdict(list)

    for idx, (lbl, vid) in enumerate(zip(lbl_arr.tolist(), vid_arr.tolist())):
        if vid not in vid_to_indices:
            class_to_vids[lbl].append(vid)
        vid_to_indices[vid].append(idx)

    split_indices: Dict[str, List[int]] = {"train": [], "val": [], "test": []}
    for cls_id in sorted(class_to_vids.keys()):
        vids = list(class_to_vids[cls_id])
        rng.shuffle(vids)
        n_vids = len(vids)
        if n_vids == 1:
            split_indices["train"].extend(vid_to_indices[vids[0]])
            continue
        if n_vids == 2:
            split_indices["train"].extend(vid_to_indices[vids[0]])
            split_indices["test"].extend(vid_to_indices[vids[1]])
            continue

        n_val = max(1, int(round(n_vids * val_ratio)))
        n_test = max(1, int(round(n_vids * test_ratio)))
        while n_val + n_test >= n_vids:
            if n_val >= n_test and n_val > 1:
                n_val -= 1
            elif n_test > 1:
                n_test -= 1
            else:
                break
        n_train = n_vids - n_val - n_test

        for vid in vids[:n_train]:
            split_indices["train"].extend(vid_to_indices[vid])
        for vid in vids[n_train : n_train + n_val]:
            split_indices["val"].extend(vid_to_indices[vid])
        for vid in vids[n_train + n_val :]:
            split_indices["test"].extend(vid_to_indices[vid])

    # Integrity assertion: zero video_id overlap across any split pair
    train_vids = set(vid_arr[split_indices["train"]].tolist())
    val_vids = set(vid_arr[split_indices["val"]].tolist())
    test_vids = set(vid_arr[split_indices["test"]].tolist())
    assert train_vids.isdisjoint(val_vids) and train_vids.isdisjoint(test_vids) and val_vids.isdisjoint(test_vids)

    return {
        name: {
            "sequences": seq_arr[idxs] if idxs else np.zeros((0, seq_arr.shape[1], seq_arr.shape[2]), dtype=np.float32),
            "labels": lbl_arr[idxs] if idxs else np.zeros((0,), dtype=np.int64),
            "video_ids": vid_arr[idxs] if idxs else np.zeros((0,), dtype=str),
        }
        for name, idxs in split_indices.items()
    }


def save_dynamic_splits_npz(
    splits: Dict[str, Dict[str, np.ndarray]],
    classes: Sequence[str],
    language: str,
    output_dir: str,
) -> Dict[str, str]:
    """Persist train/val/test dynamic sequence archives and label manifest JSON."""
    lang = normalize_dynamic_language(language)
    os.makedirs(output_dir, exist_ok=True)
    prefix = lang.lower()
    saved_paths: Dict[str, str] = {}

    for split_name in ("train", "val", "test"):
        out_path = os.path.join(output_dir, f"{prefix}_dynamic_{split_name}.npz")
        data = splits[split_name]
        np.savez_compressed(
            out_path,
            sequences=data["sequences"].astype(np.float32),
            labels=data["labels"].astype(np.int64),
            video_ids=np.asarray(data["video_ids"], dtype=str),
            classes=np.asarray(list(classes), dtype=str),
        )
        saved_paths[split_name] = out_path

    manifest_path = os.path.join(output_dir, f"{prefix}_dynamic_manifest.json")
    manifest = {
        "language_mode": lang,
        "sequence_length": int(splits["train"]["sequences"].shape[1]) if len(splits["train"]["sequences"]) else DEFAULT_SEQUENCE_LENGTH,
        "feature_dim": get_feature_dim(lang),
        "classes": list(classes),
        "split_counts": {k: int(len(splits[k]["labels"])) for k in ("train", "val", "test")},
    }
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    saved_paths["manifest"] = manifest_path
    return saved_paths


def load_dynamic_splits_npz(npz_path: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Load a compressed dynamic split archive produced by `save_dynamic_splits_npz`."""
    data = np.load(npz_path, allow_pickle=False)
    return (
        data["sequences"].astype(np.float32),
        data["labels"].astype(np.int64),
        data["video_ids"],
        data["classes"].tolist(),
    )

