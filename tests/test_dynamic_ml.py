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
    DynamicSignLSTM,
    create_dynamic_dataloaders,
    create_dynamic_model,
    extract_video_landmark_sequence,
    filter_wlasl_instances,
    get_dynamic_classes,
    get_feature_dim,
    load_dynamic_splits_npz,
    resample_or_pad_sequence,
    save_dynamic_splits_npz,
    split_sequences_by_video_id,
)
from ml.dynamic.prepare_dynamic_dataset import (
    generate_kinematic_sequence,
    prepare_dynamic_dataset_pipeline,
)
from ml.dynamic.train_dynamic import train_dynamic_model
from ml.dynamic.evaluate_dynamic import (
    evaluate_dynamic_checkpoint,
    evaluate_dynamic_signer_invariance,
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


def test_dynamic_lstm_forward_backward_and_checkpoint_roundtrip(tmp_path):
    for lang, dim in (("ASL", 109), ("ISL", 228)):
        model = create_dynamic_model(language=lang, hidden_dim=64, num_layers=2)
        xb = torch.randn(4, 30, dim)
        yb = torch.arange(4) % 7
        logits = model(xb)
        assert logits.shape == (4, 7)

        loss = torch.nn.CrossEntropyLoss()(logits, yb)
        loss.backward()
        for name, param in model.named_parameters():
            assert param.grad is not None and torch.all(torch.isfinite(param.grad)), f"Invalid grad in {name}"

        # Unbatched (T, D) inference
        probs = model.predict_proba(xb[0])
        assert probs.shape == (7,) and torch.isclose(probs.sum(), torch.tensor(1.0), atol=1e-4)

        ckpt = tmp_path / f"{lang.lower()}_dyn.pt"
        model.save_checkpoint(str(ckpt), metadata={"epoch": 1})
        restored = DynamicSignLSTM.load_checkpoint(str(ckpt))
        assert torch.allclose(model.predict_proba(xb), restored.predict_proba(xb), atol=1e-5)

        if torch.cuda.is_available():
            cuda_device = torch.device("cuda")
            restored_cuda = DynamicSignLSTM.load_checkpoint(str(ckpt), map_location=cuda_device)
            assert next(restored_cuda.parameters()).device.type == "cuda"
            cuda_probs = restored_cuda.predict_proba(xb.to(cuda_device))
            assert cuda_probs.device.type == "cuda"
            assert torch.allclose(probs_batch := model.predict_proba(xb), cuda_probs.cpu(), atol=1e-5)
            assert probs_batch.shape == (4, 7)

        with pytest.raises(ValueError, match="Expected feature dim"):
            restored(torch.zeros((2, 30, dim + 1)))


def test_kinematic_sequence_motion_and_isolated_train_eval_pipeline(tmp_path):
    seq_hello = generate_kinematic_sequence("HELLO", "ASL", "standard", seed=1)
    seq_yes = generate_kinematic_sequence("YES", "ASL", "child_small_scale", seed=2)
    assert seq_hello.shape == (30, 109) and seq_yes.shape == (30, 109)
    assert np.std(seq_hello, axis=0).max() > 1e-3  # Genuine temporal change across frames
    assert not np.allclose(seq_hello, seq_yes)

    data_dir = tmp_path / "data"
    ckpt_dir = tmp_path / "models"
    rep_dir = tmp_path / "reports"
    prepare_dynamic_dataset_pipeline(
        language="ASL",
        output_dir=str(data_dir),
        videos_per_class=6,
        clips_per_video=1,
        fetch_wlasl=False,
        seed=11,
    )
    hist = train_dynamic_model(
        language="ASL",
        data_dir=str(data_dir),
        checkpoint_dir=str(ckpt_dir),
        epochs=6,
        batch_size=8,
        hidden_dim=32,
        patience=4,
    )
    assert hist["best_epoch"] >= 1 and (ckpt_dir / "asl_dynamic_lstm.pt").exists()

    rep = evaluate_dynamic_checkpoint(
        checkpoint_path=str(ckpt_dir / "asl_dynamic_lstm.pt"),
        test_data_path=str(data_dir / "asl_dynamic_test.npz"),
        language="ASL",
        output_dir=str(rep_dir),
    )
    assert 0.0 <= rep["accuracy"] <= 1.0
    assert (rep_dir / "asl_dynamic_evaluation_report.json").exists()
    assert (rep_dir / "asl_dynamic_confusion_matrix.png").exists()

    inv = evaluate_dynamic_signer_invariance(
        asl_checkpoint=str(ckpt_dir / "asl_dynamic_lstm.pt"),
        isl_checkpoint=str(ckpt_dir / "missing_isl.pt"),
        output_path=str(rep_dir / "signer_inv.json"),
        trials_per_class=1,
    )
    assert "ASL" in inv["languages"] and len(inv["languages"]["ASL"]["profiles"]) == 4


def test_repo_dynamic_datasets_checkpoints_and_reports_integrity():
    for lang, dim in (("ASL", 109), ("ISL", 228)):
        prefix = lang.lower()
        manifest = json.loads((REPO_ROOT / "data" / f"{prefix}_dynamic_manifest.json").read_text(encoding="utf-8"))
        assert manifest["feature_dim"] == dim and len(manifest["classes"]) == 7

        split_vids = {}
        for split in ("train", "val", "test"):
            seqs, lbls, vids, classes = load_dynamic_splits_npz(str(REPO_ROOT / "data" / f"{prefix}_dynamic_{split}.npz"))
            assert seqs.ndim == 3 and seqs.shape[1:] == (30, dim)
            assert np.all(np.isfinite(seqs))
            assert set(lbls.tolist()).issubset(set(range(7)))
            assert classes == get_dynamic_classes(lang)
            split_vids[split] = set(vids.tolist())
        assert split_vids["train"].isdisjoint(split_vids["val"])
        assert split_vids["train"].isdisjoint(split_vids["test"])
        assert split_vids["val"].isdisjoint(split_vids["test"])

        ckpt_path = REPO_ROOT / "models" / f"{prefix}_dynamic_lstm.pt"
        assert ckpt_path.exists()
        model = DynamicSignLSTM.load_checkpoint(str(ckpt_path), map_location="cpu")
        probs = model.predict_proba(torch.zeros((2, 30, dim)))
        assert torch.allclose(probs.sum(dim=-1), torch.ones(2), atol=1e-4)

        rep_path = REPO_ROOT / "reports" / f"{prefix}_dynamic_evaluation_report.json"
        cm_path = REPO_ROOT / "reports" / f"{prefix}_dynamic_confusion_matrix.png"
        assert rep_path.exists() and cm_path.exists()
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        assert {"language", "accuracy", "macro_f1", "weighted_f1", "unique_test_videos"}.issubset(rep.keys())

    inv_path = REPO_ROOT / "reports" / "dynamic_signer_invariance_report.json"
    assert inv_path.exists()
    inv_rep = json.loads(inv_path.read_text(encoding="utf-8"))
    assert {"ASL", "ISL"}.issubset(inv_rep["languages"].keys())


