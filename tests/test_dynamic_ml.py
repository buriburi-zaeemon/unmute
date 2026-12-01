"""Unit and integration tests for Contributor 1 Track A Dynamic Sequence Pipeline."""

import json
import pathlib
import sys

import numpy as np
import pytest
import torch

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from ml.dynamic import (
    ASL_FEATURE_DIM,
    DEFAULT_SEQUENCE_LENGTH,
    ISL_FEATURE_DIM,
    DynamicSequenceDataset,
    create_dynamic_dataloaders,
    extract_video_landmark_sequence,
    filter_wlasl_instances,
    get_dynamic_classes,
    get_feature_dim,
    load_dynamic_splits_npz,
    resample_or_pad_sequence,
    save_dynamic_splits_npz,
    split_sequences_by_video_id,
)


def test_dynamic_vocabularies_and_feature_dims():
    asl = get_dynamic_classes("ASL")
    isl = get_dynamic_classes("ISL")
    assert len(asl) == 7 and {"HELLO", "THANK YOU", "YES", "NO", "PLEASE", "J", "Z"} == set(asl)
    assert len(isl) == 7 and {"HELLO", "THANK YOU", "YES", "NO", "PLEASE", "HELP", "WATER"} == set(isl)
    assert get_feature_dim("ASL") == ASL_FEATURE_DIM == 109
    assert get_feature_dim("ISL") == ISL_FEATURE_DIM == 228
    with pytest.raises(ValueError):
        get_dynamic_classes("INVALID")


def test_resample_or_pad_sequence_shapes_and_validation():
    short_seq = np.ones((12, 109), dtype=np.float32)
    out_short = resample_or_pad_sequence(short_seq, target_len=30, expected_dim=109)
    assert out_short.shape == (30, 109) and out_short.dtype == np.float32
    assert np.allclose(out_short, 1.0)

    long_seq = np.linspace(0.0, 1.0, 55 * 228, dtype=np.float32).reshape(55, 228)
    out_long = resample_or_pad_sequence(long_seq, target_len=30, expected_dim=228)
    assert out_long.shape == (30, 228) and np.all(np.isfinite(out_long))

    single_seq = np.full((1, 109), 2.5, dtype=np.float32)
    out_single = resample_or_pad_sequence(single_seq, target_len=30, expected_dim=109)
    assert out_single.shape == (30, 109) and np.allclose(out_single[0], 2.5) and np.allclose(out_single[1:], 0.0)

    empty_seq = np.zeros((0, 109), dtype=np.float32)
    out_empty = resample_or_pad_sequence(empty_seq, target_len=30, expected_dim=109)
    assert out_empty.shape == (30, 109) and np.allclose(out_empty, 0.0)

    with pytest.raises(ValueError):
        resample_or_pad_sequence(np.zeros((10, 109)), target_len=30, expected_dim=228)


def test_filter_wlasl_instances_controlled_vocab():
    sample = [
        {"gloss": "hello", "instances": [{"video_id": "v1", "signer_id": 1}, {"video_id": "v2", "signer_id": 2}]},
        {"gloss": "unrelated_word", "instances": [{"video_id": "v3", "signer_id": 3}]},
        {"gloss": "thank you", "instances": [{"video_id": "v4", "signer_id": 4}]},
    ]
    filtered = filter_wlasl_instances(sample)
    assert [r["video_id"] for r in filtered] == ["v1", "v2", "v4"]
    assert {r["gloss"] for r in filtered} == {"HELLO", "THANK YOU"}


def test_video_level_split_zero_leakage_and_npz_roundtrip(tmp_path):
    rng = np.random.default_rng(7)
    # 2 classes x 6 distinct videos each x 3 sliding clips per video = 36 clips
    seqs, lbls, vids = [], [], []
    for cls_idx in range(2):
        for v in range(6):
            vid = f"vid_c{cls_idx}_{v}"
            for _ in range(3):
                seqs.append(rng.normal(size=(DEFAULT_SEQUENCE_LENGTH, 109)).astype(np.float32))
                lbls.append(cls_idx)
                vids.append(vid)

    splits = split_sequences_by_video_id(np.stack(seqs), np.array(lbls), vids, seed=123)
    train_vids = set(splits["train"]["video_ids"].tolist())
    val_vids = set(splits["val"]["video_ids"].tolist())
    test_vids = set(splits["test"]["video_ids"].tolist())

    assert len(train_vids) > 0 and len(val_vids) > 0 and len(test_vids) > 0
    assert train_vids.isdisjoint(val_vids)
    assert train_vids.isdisjoint(test_vids)
    assert val_vids.isdisjoint(test_vids)
    assert len(splits["train"]["labels"]) + len(splits["val"]["labels"]) + len(splits["test"]["labels"]) == 36

    classes = get_dynamic_classes("ASL")
    paths = save_dynamic_splits_npz(splits, classes=classes, language="ASL", output_dir=str(tmp_path))
    manifest = json.loads(pathlib.Path(paths["manifest"]).read_text(encoding="utf-8"))
    assert manifest["language_mode"] == "ASL" and manifest["feature_dim"] == 109
    seq_loaded, lbl_loaded, vid_loaded, cls_loaded = load_dynamic_splits_npz(paths["train"])
    assert seq_loaded.shape[1:] == (30, 109) and len(lbl_loaded) == len(vid_loaded)
    assert cls_loaded == classes


def test_dynamic_sequence_dataset_and_dataloaders_asl_and_isl():
    for lang, dim in (("ASL", 109), ("ISL", 228)):
        # 17 samples with batch_size=8 exercises drop_trailing_singleton protection
        train_x = np.random.randn(17, 30, dim).astype(np.float32)
        train_y = np.arange(17, dtype=np.int64) % 7
        val_x = np.random.randn(6, 30, dim).astype(np.float32)
        val_y = np.arange(6, dtype=np.int64) % 7

        train_ds = DynamicSequenceDataset(train_x, train_y)
        val_ds = DynamicSequenceDataset(val_x, val_y)
        loaders = create_dynamic_dataloaders(train_ds, val_ds, batch_size=8)

        batches = list(loaders["train"])
        assert len(batches) == 2
        xb, yb = batches[0]
        assert xb.shape == (8, 30, dim) and xb.dtype == torch.float32
        assert yb.shape == (8,) and yb.dtype == torch.int64


def test_extract_video_landmark_sequence_real_sample_clip():
    sample_mp4 = REPO_ROOT / "sample_data" / "sample_sign.mp4"
    assert sample_mp4.exists()

    asl_meta = extract_video_landmark_sequence(str(sample_mp4), language="ASL", target_len=30)
    assert asl_meta["sequence"].shape == (30, 109)
    assert np.all(np.isfinite(asl_meta["sequence"]))
    assert asl_meta["total_frames"] > 0 and asl_meta["detected_frames"] >= 0

    isl_meta = extract_video_landmark_sequence(str(sample_mp4), language="ISL", target_len=30)
    assert isl_meta["sequence"].shape == (30, 228)
    assert np.all(np.isfinite(isl_meta["sequence"]))

