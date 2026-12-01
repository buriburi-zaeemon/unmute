"""
UNMUTE - Track A Dynamic LSTM Evaluation & Signer-Invariance Benchmark (Contributor 1)
Reuses `compute_classification_metrics` and `plot_confusion_matrix` from `ml.evaluation.evaluate_static`
to evaluate DynamicSignLSTM on held-out test splits, analyze weak classes, measure CPU sequence
latency, and verify invariance across slender, broad, standard, and child hand proportions.
"""

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from ml.dynamic.dataset import DynamicSequenceDataset
from ml.dynamic.dynamic_lstm import DynamicSignLSTM
from ml.dynamic.prepare_dynamic_dataset import (
    SIGNER_PROFILES,
    generate_kinematic_sequence,
)
from ml.dynamic.sequence_preparation import (
    DEFAULT_SEQUENCE_LENGTH,
    get_dynamic_classes,
    get_feature_dim,
    load_dynamic_splits_npz,
    normalize_dynamic_language,
)
from ml.evaluation.evaluate_static import (
    compute_classification_metrics,
    evaluate_model_on_dataset,
    plot_confusion_matrix,
)
from sign_engine.feature_engineering import FeatureEngineer


def _rel_or_abs(path: str) -> str:
    try:
        return os.path.relpath(path, REPO_ROOT)
    except ValueError:
        return path


def evaluate_dynamic_checkpoint(
    checkpoint_path: str,
    test_data_path: str,
    language: str = "ASL",
    output_dir: str = "reports",
) -> Dict[str, Any]:
    """
    Evaluate a trained DynamicSignLSTM checkpoint against its held-out test split,
    exporting metrics JSON and a high-resolution confusion matrix PNG heatmap.
    """
    lang = normalize_dynamic_language(language)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DynamicSignLSTM.load_checkpoint(checkpoint_path, map_location=device)

    test_seqs, test_lbls, test_vids, loaded_classes = load_dynamic_splits_npz(test_data_path)
    classes = loaded_classes or get_dynamic_classes(lang)
    test_ds = DynamicSequenceDataset(test_seqs, test_lbls, test_vids)
    test_loader = torch.utils.data.DataLoader(test_ds, batch_size=64, shuffle=False)

    metrics, _, _ = evaluate_model_on_dataset(model, test_loader, device=device, class_names=classes)

    weak_classes = [
        {
            "class": cls_name,
            "f1_score": round(float(cls_metrics.get("f1-score", 0.0)), 4),
            "support": int(cls_metrics.get("support", 0)),
        }
        for cls_name in classes
        for cls_metrics in [metrics["per_class"].get(cls_name, {})]
        if cls_metrics and float(cls_metrics.get("f1-score", 1.0)) < 0.85
    ]

    os.makedirs(output_dir, exist_ok=True)
    prefix = lang.lower()
    cm_path = os.path.join(output_dir, f"{prefix}_dynamic_confusion_matrix.png")
    json_path = os.path.join(output_dir, f"{prefix}_dynamic_evaluation_report.json")

    plot_confusion_matrix(
        metrics["confusion_matrix"],
        class_names=classes,
        output_path=cm_path,
        title=f"UNMUTE — {lang} Dynamic LSTM Confusion Matrix (Test Split)",
        figsize=(9, 7),
    )

    report_data = {
        "language": lang,
        "checkpoint": _rel_or_abs(checkpoint_path),
        "test_dataset": _rel_or_abs(test_data_path),
        "sequence_length": int(test_seqs.shape[1]),
        "feature_dim": int(test_seqs.shape[2]),
        "unique_test_videos": int(len(set(test_vids.tolist()))),
        "total_test_samples": metrics["total_samples"],
        "accuracy": metrics["accuracy"],
        "macro_precision": metrics["macro_precision"],
        "macro_recall": metrics["macro_recall"],
        "macro_f1": metrics["macro_f1"],
        "weighted_precision": metrics["weighted_precision"],
        "weighted_recall": metrics["weighted_recall"],
        "weighted_f1": metrics["weighted_f1"],
        "weak_classes": weak_classes,
        "per_class_metrics": metrics["per_class"],
        "confusion_matrix_image": _rel_or_abs(cm_path),
    }

    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(report_data, fh, indent=2)

    return report_data


@torch.inference_mode()
def benchmark_dynamic_cpu_latency(
    model: DynamicSignLSTM,
    sequence_length: int = DEFAULT_SEQUENCE_LENGTH,
    warmup: int = 30,
    runs: int = 200,
) -> Dict[str, float]:
    """Measure single-sequence (1, T, D) CPU inference latency for DynamicSignLSTM."""
    cpu_model = model.to(torch.device("cpu"))
    cpu_model.eval()
    sample = torch.randn((1, sequence_length, cpu_model.input_dim), dtype=torch.float32)

    for _ in range(warmup):
        _ = cpu_model(sample)

    times_ms: List[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        _ = cpu_model(sample)
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    mean_ms = float(np.mean(times_ms))
    return {
        "runs": runs,
        "mean_ms": round(mean_ms, 4),
        "p50_ms": round(float(np.percentile(times_ms, 50)), 4),
        "p95_ms": round(float(np.percentile(times_ms, 95)), 4),
        "sequences_per_sec": round(1000.0 / mean_ms, 1) if mean_ms > 0 else 0.0,
    }


@torch.inference_mode()
def evaluate_dynamic_signer_invariance(
    asl_checkpoint: str = os.path.join("models", "asl_dynamic_lstm.pt"),
    isl_checkpoint: str = os.path.join("models", "isl_dynamic_lstm.pt"),
    output_path: Optional[str] = os.path.join("reports", "dynamic_signer_invariance_report.json"),
    trials_per_class: int = 3,
    seed: int = 2026,
) -> Dict[str, Any]:
    """
    Evaluate trained ASL & ISL DynamicSignLSTM invariance across standard, slender,
    broad, and child hand proportion trajectories (kinematic benchmark profiles).
    """
    eng = FeatureEngineer()
    report: Dict[str, Any] = {
        "note": (
            "Evaluates self-phalange sequence invariance across 4 anatomical proportion "
            "profiles (standard, slender, broad, child) on kinematic trajectories; "
            "not a replacement for live human multi-signer camera collection."
        ),
        "languages": {},
    }

    configs = [("ASL", asl_checkpoint), ("ISL", isl_checkpoint)]
    for lang, ckpt_path in configs:
        if not os.path.exists(ckpt_path):
            continue
        model = DynamicSignLSTM.load_checkpoint(ckpt_path, map_location="cpu")
        classes = get_dynamic_classes(lang)
        profile_scores: Dict[str, Any] = {}

        for p_idx, prof_name in enumerate(SIGNER_PROFILES.keys()):
            y_true: List[int] = []
            y_pred: List[int] = []
            for cls_idx, gloss in enumerate(classes):
                for trial in range(trials_per_class):
                    seq = generate_kinematic_sequence(
                        gloss=gloss,
                        language=lang,
                        profile_name=prof_name,
                        seed=seed + p_idx * 1000 + cls_idx * 100 + trial,
                        sequence_length=DEFAULT_SEQUENCE_LENGTH,
                        speed_warp=0.92 + 0.06 * trial,
                        engineer=eng,
                    )
                    pred_idx = int(model.predict(torch.from_numpy(seq)).item())
                    y_true.append(cls_idx)
                    y_pred.append(pred_idx)
            metrics = compute_classification_metrics(y_true, y_pred, class_names=classes)
            profile_scores[prof_name] = {
                "samples": metrics["total_samples"],
                "accuracy": round(metrics["accuracy"], 4),
                "macro_f1": round(metrics["macro_f1"], 4),
            }

        mean_acc = float(np.mean([v["accuracy"] for v in profile_scores.values()]))
        report["languages"][lang] = {
            "checkpoint": _rel_or_abs(ckpt_path),
            "feature_dim": get_feature_dim(lang),
            "profiles": profile_scores,
            "mean_cross_profile_accuracy": round(mean_acc, 4),
            "cpu_sequence_latency": benchmark_dynamic_cpu_latency(model),
        }

    if output_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)

    return report


def main():
    parser = argparse.ArgumentParser(description="Evaluate UNMUTE Track A DynamicSignLSTM models.")
    parser.add_argument("--language", choices=["ASL", "ISL", "ALL"], default="ALL")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--checkpoint-dir", default="models")
    parser.add_argument("--output-dir", default="reports")
    parser.add_argument("--with-signer-benchmark", action="store_true")
    args = parser.parse_args()

    langs = ["ASL", "ISL"] if args.language == "ALL" else [args.language]
    for lang in langs:
        prefix = lang.lower()
        ckpt = os.path.join(args.checkpoint_dir, f"{prefix}_dynamic_lstm.pt")
        test_npz = os.path.join(args.data_dir, f"{prefix}_dynamic_test.npz")
        rep = evaluate_dynamic_checkpoint(ckpt, test_npz, language=lang, output_dir=args.output_dir)
        print(
            f"[{lang} Dynamic Eval] acc={rep['accuracy']*100:.2f}% | "
            f"macro_f1={rep['macro_f1']*100:.2f}% | weak={len(rep['weak_classes'])}"
        )

    if args.with_signer_benchmark:
        inv = evaluate_dynamic_signer_invariance(
            asl_checkpoint=os.path.join(args.checkpoint_dir, "asl_dynamic_lstm.pt"),
            isl_checkpoint=os.path.join(args.checkpoint_dir, "isl_dynamic_lstm.pt"),
            output_path=os.path.join(args.output_dir, "dynamic_signer_invariance_report.json"),
        )
        for lang, data in inv["languages"].items():
            print(
                f"[{lang} Signer Invariance] cross_profile_acc={data['mean_cross_profile_accuracy']*100:.2f}% | "
                f"cpu_mean_ms={data['cpu_sequence_latency']['mean_ms']:.4f}ms"
            )


if __name__ == "__main__":
    main()
