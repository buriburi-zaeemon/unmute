"""
Integration Tests for Week 7 Sub-task 7.3 — Multi-Environment Robustness Suite (`evaluation/robustness_suite.py`).
"""

import json
import pathlib
import sys

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


@pytest.mark.integration
def test_multi_environment_robustness_suite_and_report(tmp_path):
    from evaluation.robustness_suite import run_multi_environment_robustness

    out_path = tmp_path / "robustness.json"
    report = run_multi_environment_robustness(seed=42, output_path=str(out_path))
    assert out_path.exists()

    parsed = json.loads(out_path.read_text(encoding="utf-8"))
    summary = parsed["summary"]
    assert summary["user_profile_accuracy"] == 1.0
    assert summary["distance_nominal_accuracy"] == 1.0
    assert summary["clutter_zero_false_positives"] is True
    assert summary["all_228d_occlusion_vectors_finite"] is True
    assert summary["smoother_dropout_grace_preserved"] is True
    assert summary["boundary_false_flushes"] == 0

    regimes = parsed["lighting_and_backgrounds"]["image_pipeline_regimes"]
    for key in ("nominal_clean", "low_light_dim", "bright_overexposed_glare", "cluttered_background", "pure_noise_no_hand"):
        assert regimes[key]["extractor_ok"] is True

    assert regimes["low_light_dim"]["mean_luma"] < regimes["nominal_clean"]["mean_luma"] < regimes["bright_overexposed_glare"]["mean_luma"]

    dist = parsed["distance_orientation_and_users"]["camera_distances"]
    assert dist["far_0.55x"]["accuracy"] == 1.0
    assert dist["close_1.45x"]["accuracy"] == 1.0

    occ = parsed["isl_interhand_occlusion"]
    assert occ["bimanual_frames_processed"] >= 4
    assert occ["single_hand_fallback_frames"] >= 1
    assert occ["isl_sentence_formed"] == "Namaste."

    checked_report = REPO_ROOT / "reports" / "robustness_suite_report.json"
    assert checked_report.exists()
    checked = json.loads(checked_report.read_text(encoding="utf-8"))
    assert "provenance_and_limits" in checked and checked["summary"]["clutter_zero_false_positives"] is True
