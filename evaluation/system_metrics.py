"""
UNMUTE Automated System Metrics Collector (Contributor 3 — Week 7 Sub-task 7.1).

Measures CPU per-frame latency, estimated FPS throughput, and memory footprint across:
- Geometric feature extraction (109-dim ASL / 228-dim ISL bimanual)
- Static MLP inference (StaticSignPredictor)
- Dynamic Bidirectional LSTM inference (DynamicRecognizer / DynamicModelLoader)
- Boundary sequence buffering & deterministic NLP processing (BoundarySequenceBuffer + SentenceProcessor)
- End-to-end multimodal single-frame pipeline for unimanual ASL, bimanual ISL, and 1-hand ISL fallback

Uses existing repository runtime components and stdlib `tracemalloc` + OS RSS APIs
with zero external profiling dependencies.
"""

from __future__ import annotations

import argparse
import ctypes
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import os
import pathlib
import sys
import time
import tracemalloc
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from ml.evaluation.integration_benchmark import _synthetic_hand
from ml.inference import StaticSignPredictor
from nlp.sentence_processor import SentenceProcessor
from sign_engine.asl_classifier import ASLClassifier, RecognitionResult
from sign_engine.dynamic_recognizer import DynamicModelLoader, DynamicRecognizer
from sign_engine.feature_engineering import FeatureEngineer
from sign_engine.landmark_extractor import SingleHandData
from sign_engine.sequence_buffer import BoundarySequenceBuffer

DEFAULT_PORT = 8505
DEFAULT_BASE_URL = f"http://127.0.0.1:{DEFAULT_PORT}"
DEFAULT_WS_URL = f"ws://127.0.0.1:{DEFAULT_PORT}/ws/live-stream"
DEFAULT_BUDGET_MS = 25.0


@dataclass
class LatencySummary:
    """Latency, throughput, and memory summary for a profiled pipeline stage."""

    stage: str
    iterations: int
    warmup: int
    mean_ms: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float
    estimated_max_fps: int
    peak_traced_kb: float
    within_budget: bool
    budget_ms: float = DEFAULT_BUDGET_MS

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def get_process_rss_mb() -> Optional[float]:
    """Return current resident set size (RSS) in MiB using OS-native APIs when available."""
    try:
        if os.name == "nt":
            class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = _PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
            get_proc = ctypes.windll.kernel32.GetCurrentProcess
            get_proc.restype = ctypes.c_void_p
            handle = get_proc()

            mem_fn = getattr(ctypes.windll.kernel32, "K32GetProcessMemoryInfo", None)
            if mem_fn is None:
                mem_fn = ctypes.windll.psapi.GetProcessMemoryInfo
            mem_fn.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_ulong]
            mem_fn.restype = ctypes.c_int
            if mem_fn(handle, ctypes.byref(counters), counters.cb):
                return round(float(counters.WorkingSetSize) / (1024.0 * 1024.0), 3)
        else:
            import resource  # POSIX only

            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            # macOS reports bytes; Linux reports KiB
            divisor = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
            return round(float(rss) / divisor, 3)
    except Exception:
        return None
    return None


def compute_latency_summary(
    stage: str,
    samples_ms: List[float],
    warmup: int = 0,
    peak_traced_kb: float = 0.0,
    budget_ms: float = DEFAULT_BUDGET_MS,
) -> LatencySummary:
    """Compute latency percentiles, estimated max FPS, and budget compliance from timing samples."""
    if not samples_ms:
        raise ValueError("samples_ms must be non-empty")

    arr = np.asarray(samples_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    p50_ms = float(np.percentile(arr, 50))
    p95_ms = float(np.percentile(arr, 95))
    p99_ms = float(np.percentile(arr, 99))
    max_ms = float(np.max(arr))

    return LatencySummary(
        stage=stage,
        iterations=len(samples_ms),
        warmup=warmup,
        mean_ms=round(mean_ms, 4),
        p50_ms=round(p50_ms, 4),
        p95_ms=round(p95_ms, 4),
        p99_ms=round(p99_ms, 4),
        max_ms=round(max_ms, 4),
        estimated_max_fps=int(1000.0 / mean_ms) if mean_ms > 0.0 else 0,
        peak_traced_kb=round(max(0.0, float(peak_traced_kb)), 3),
        within_budget=(p95_ms <= budget_ms),
        budget_ms=budget_ms,
    )


def _profile_callable(
    stage: str,
    fn: Callable[[int], Any],
    iterations: int = 100,
    warmup: int = 10,
    budget_ms: float = DEFAULT_BUDGET_MS,
) -> LatencySummary:
    """Measure per-call latency distribution, estimated FPS, and peak traced allocation."""
    if iterations < 1:
        raise ValueError(f"iterations must be >= 1, got {iterations}")
    if warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup}")

    for idx in range(warmup):
        fn(idx)

    started_here = False
    if not tracemalloc.is_tracing():
        tracemalloc.start()
        started_here = True
    else:
        tracemalloc.reset_peak()

    samples_ms: List[float] = []
    _, peak_before = tracemalloc.get_traced_memory()
    tracemalloc.reset_peak()
    try:
        for idx in range(iterations):
            t0 = time.perf_counter()
            fn(idx)
            samples_ms.append((time.perf_counter() - t0) * 1000.0)
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        if started_here:
            tracemalloc.stop()

    effective_peak_kb = max(0.0, float(peak_bytes - min(peak_before, peak_bytes)) / 1024.0)
    if effective_peak_kb == 0.0 and peak_bytes > 0:
        effective_peak_kb = float(peak_bytes) / 1024.0

    return compute_latency_summary(
        stage=stage,
        samples_ms=samples_ms,
        warmup=warmup,
        peak_traced_kb=effective_peak_kb,
        budget_ms=budget_ms,
    )


class SystemMetricsCollector:
    """
    Automated CPU benchmark collector for UNMUTE's live translation subsystems.
    Profiles feature engineering, static MLPs, bidirectional dynamic LSTMs,
    boundary NLP buffering, and complete ASL/ISL multimodal pipelines.
    """

    def __init__(
        self,
        budget_ms: float = DEFAULT_BUDGET_MS,
        device: Optional[str] = "cpu",
        feature_engineer: Optional[FeatureEngineer] = None,
        classifier: Optional[ASLClassifier] = None,
        static_predictor: Optional[StaticSignPredictor] = None,
        dynamic_loader: Optional[DynamicModelLoader] = None,
        sentence_processor: Optional[SentenceProcessor] = None,
    ):
        self.budget_ms = float(budget_ms)
        self.device = device or "cpu"
        self.feature_engineer = feature_engineer or FeatureEngineer()
        self.classifier = classifier or ASLClassifier(stability_threshold=2)
        self.sentence_processor = sentence_processor or SentenceProcessor()

        if static_predictor is not None:
            self.static_predictor = static_predictor
        else:
            try:
                self.static_predictor = StaticSignPredictor(device=self.device)
            except Exception:
                self.static_predictor = None

        if dynamic_loader is not None:
            self.dynamic_loader = dynamic_loader
        else:
            try:
                self.dynamic_loader = DynamicModelLoader(device=self.device, warmup=True)
            except Exception:
                self.dynamic_loader = None

    def _build_synthetic_streams(
        self,
        length: int = 32,
        seed: int = 7,
    ) -> Tuple[List[List[Tuple[float, float, float]]], List[List[Tuple[float, float, float]]]]:
        """Generate smooth kinematic primary/secondary hand streams for deterministic profiling."""
        rng = np.random.default_rng(seed)
        base_p = np.asarray(_synthetic_hand(scale_x=1.0, scale_y=1.0, offset_x=0.0), dtype=np.float32)
        base_s = np.asarray(_synthetic_hand(scale_x=1.0, scale_y=1.0, offset_x=-0.24), dtype=np.float32)

        primary_frames: List[List[Tuple[float, float, float]]] = []
        secondary_frames: List[List[Tuple[float, float, float]]] = []
        for idx in range(length):
            dx = 0.06 * float(np.sin(idx * 0.35))
            noise_p = rng.normal(0.0, 0.001, (21, 3)).astype(np.float32)
            noise_s = rng.normal(0.0, 0.001, (21, 3)).astype(np.float32)
            p_arr = base_p + np.array([dx, 0.0, 0.0], dtype=np.float32) + noise_p
            s_arr = base_s + np.array([-dx, 0.0, 0.0], dtype=np.float32) + noise_s
            primary_frames.append([tuple(map(float, row)) for row in p_arr])
            secondary_frames.append([tuple(map(float, row)) for row in s_arr])

        return primary_frames, secondary_frames

    def profile_stages(
        self,
        iterations: int = 100,
        warmup: int = 10,
        seed: int = 7,
    ) -> Dict[str, LatencySummary]:
        """Benchmark individual subsystem latencies across ASL and ISL paths."""
        p_frames, s_frames = self._build_synthetic_streams(length=32, seed=seed)
        p0, s0 = p_frames[0], s_frames[0]

        stages: Dict[str, LatencySummary] = {}

        stages["feature_extraction_asl_109"] = _profile_callable(
            "feature_extraction_asl_109",
            lambda i: self.feature_engineer.extract_features(p_frames[i % len(p_frames)]),
            iterations=iterations,
            warmup=warmup,
            budget_ms=self.budget_ms,
        )
        stages["feature_extraction_isl_228"] = _profile_callable(
            "feature_extraction_isl_228",
            lambda i: self.feature_engineer.extract_dual_features(
                p_frames[i % len(p_frames)],
                s_frames[i % len(s_frames)],
            ),
            iterations=iterations,
            warmup=warmup,
            budget_ms=self.budget_ms,
        )

        if self.static_predictor is not None and self.static_predictor.is_loaded("ASL"):
            stages["static_inference_asl"] = _profile_callable(
                "static_inference_asl",
                lambda i: self.static_predictor.predict_from_landmarks(p_frames[i % len(p_frames)], mode="ASL"),
                iterations=iterations,
                warmup=warmup,
                budget_ms=self.budget_ms,
            )

        if self.static_predictor is not None and self.static_predictor.is_loaded("ISL"):
            stages["static_inference_isl_bimanual"] = _profile_callable(
                "static_inference_isl_bimanual",
                lambda i: self.static_predictor.predict_from_landmarks(
                    p_frames[i % len(p_frames)],
                    secondary_landmarks=s_frames[i % len(s_frames)],
                    mode="ISL",
                ),
                iterations=iterations,
                warmup=warmup,
                budget_ms=self.budget_ms,
            )

        if self.dynamic_loader is not None and self.dynamic_loader.is_loaded("ASL"):
            dyn_rec_asl = DynamicRecognizer(
                model_loader=self.dynamic_loader,
                language="ASL",
                feature_engineer=self.feature_engineer,
            )
            win_asl = np.tile(
                self.feature_engineer.extract_features(p0).feature_vector.astype(np.float32),
                (30, 1),
            )
            stages["dynamic_lstm_asl"] = _profile_callable(
                "dynamic_lstm_asl",
                lambda _i: dyn_rec_asl.predict_window(win_asl, language="ASL"),
                iterations=iterations,
                warmup=warmup,
                budget_ms=self.budget_ms,
            )

        if self.dynamic_loader is not None and self.dynamic_loader.is_loaded("ISL"):
            dyn_rec_isl = DynamicRecognizer(
                model_loader=self.dynamic_loader,
                language="ISL",
                feature_engineer=self.feature_engineer,
            )
            win_isl = np.tile(
                self.feature_engineer.extract_dual_features(p0, s0).feature_vector.astype(np.float32),
                (30, 1),
            )
            stages["dynamic_lstm_isl"] = _profile_callable(
                "dynamic_lstm_isl",
                lambda _i: dyn_rec_isl.predict_window(win_isl, language="ISL"),
                iterations=iterations,
                warmup=warmup,
                budget_ms=self.budget_ms,
            )

        # BoundarySequenceBuffer + SentenceProcessor throughput (pure CPU NLP stage)
        asl_buf = BoundarySequenceBuffer(language="ASL", deduplication_window=0.05)
        isl_buf = BoundarySequenceBuffer(language="ISL", deduplication_window=0.05)
        asl_rec = RecognitionResult("HELLO", 0.92, True, [], "phrase", "Right")
        isl_rec = RecognitionResult("NAMASTE", 0.92, True, [], "phrase", "Right")

        def _step_nlp(buf: BoundarySequenceBuffer, rec: RecognitionResult, i: int) -> Any:
            if i % 5 == 0 and i > 0:
                buf.clear()
            return buf.ingest_frame(has_hands=True, recognition=rec, timestamp=100.0 + i * 0.1)

        stages["boundary_nlp_asl"] = _profile_callable(
            "boundary_nlp_asl",
            lambda i: _step_nlp(asl_buf, asl_rec, i),
            iterations=iterations,
            warmup=warmup,
            budget_ms=self.budget_ms,
        )
        stages["boundary_nlp_isl"] = _profile_callable(
            "boundary_nlp_isl",
            lambda i: _step_nlp(isl_buf, isl_rec, i),
            iterations=iterations,
            warmup=warmup,
            budget_ms=self.budget_ms,
        )
        return stages

    def profile_multimodal_e2e(
        self,
        iterations: int = 100,
        warmup: int = 32,
        seed: int = 7,
    ) -> Dict[str, LatencySummary]:
        """
        Profile end-to-end single-frame CPU execution from landmark coordinates through
        feature extraction, rolling T=30 DynamicRecognizer (plus StaticSignPredictor /
        ASLClassifier), BoundarySequenceBuffer, and SentenceProcessor.
        """
        p_frames, s_frames = self._build_synthetic_streams(length=32, seed=seed)
        results: Dict[str, LatencySummary] = {}

        def _run_e2e_step(
            lang: str,
            use_secondary: bool,
            dyn_rec: Optional[DynamicRecognizer],
            seq_buf: BoundarySequenceBuffer,
            clf: ASLClassifier,
            idx: int,
        ) -> Dict[str, Any]:
            p_lms = p_frames[idx % len(p_frames)]
            s_lms = s_frames[idx % len(s_frames)] if use_secondary else None
            ts = 1000.0 + idx * 0.033

            feats = self.feature_engineer.extract_features(p_lms)
            dual_vec = (
                self.feature_engineer.extract_dual_features(p_lms, s_lms).feature_vector
                if lang == "ISL"
                else feats.feature_vector
            )

            dyn_res = None
            dyn_sign = None
            if dyn_rec is not None:
                dyn_res = dyn_rec.update(
                    p_lms,
                    secondary_landmarks=s_lms,
                    language=lang,
                    timestamp=ts,
                    precomputed_features=feats,
                    precomputed_feature_vector=dual_vec,
                )
                if dyn_res.is_stable and dyn_res.source == "heuristic_fallback":
                    dyn_sign = dyn_res.predicted_sign

            if (
                lang == "ISL"
                and self.static_predictor is not None
                and self.static_predictor.is_loaded("ISL")
            ):
                ml_res = self.static_predictor.predict(dual_vec, mode="ISL")
                rec_res = RecognitionResult(
                    predicted_sign=ml_res.predicted_sign,
                    confidence=float(ml_res.confidence),
                    is_stable=bool(ml_res.is_confident),
                    top_predictions=ml_res.top_predictions,
                    sign_type="control" if ml_res.predicted_sign == "UNKNOWN" else ml_res.token_sign_type,
                    handedness="Right",
                )
            else:
                hand_data = SingleHandData(
                    p_lms,
                    p_lms,
                    "Right",
                    0.98,
                    (0.25, 0.25, 0.75, 0.85),
                    (160, 120, 480, 408),
                )
                rec_res = clf.classify_hand(hand_data, dynamic_sign=dyn_sign, precomputed_features=feats)

            return seq_buf.ingest_frame(
                has_hands=True,
                recognition=rec_res,
                dynamic_result=dyn_res,
                is_resting=(dyn_rec.temporal_tracker.is_resting_pose() if dyn_rec else False),
                timestamp=ts,
            )

        configs = [
            ("asl_unimanual_e2e", "ASL", False),
            ("isl_bimanual_e2e", "ISL", True),
            ("isl_single_hand_fallback_e2e", "ISL", False),
        ]

        # Ensure warmup runs >= 30 frames so DynamicRecognizer exercises steady-state T=30 LSTM path
        effective_warmup = max(32, warmup)
        for name, lang, use_sec in configs:
            clf = ASLClassifier(stability_threshold=2)
            seq_buf = BoundarySequenceBuffer(language=lang, deduplication_window=1.0)
            dyn_rec = (
                DynamicRecognizer(
                    model_loader=self.dynamic_loader,
                    language=lang,
                    temporal_tracker=clf.temporal_tracker if hasattr(clf, "temporal_tracker") else None,
                    feature_engineer=self.feature_engineer,
                    require_motion=False,
                )
                if self.dynamic_loader is not None
                else None
            )
            results[name] = _profile_callable(
                name,
                lambda idx, _l=lang, _s=use_sec, _d=dyn_rec, _b=seq_buf, _c=clf: _run_e2e_step(
                    _l, _s, _d, _b, _c, idx
                ),
                iterations=iterations,
                warmup=effective_warmup,
                budget_ms=self.budget_ms,
            )

        return results

    def collect(
        self,
        iterations: int = 100,
        warmup: int = 10,
        seed: int = 7,
    ) -> Dict[str, Any]:
        """Collect complete CPU system latency, throughput, and memory metrics."""
        rss_before = get_process_rss_mb()
        stages = self.profile_stages(iterations=iterations, warmup=warmup, seed=seed)
        e2e = self.profile_multimodal_e2e(iterations=iterations, warmup=max(32, warmup), seed=seed)
        rss_after = get_process_rss_mb()

        device = str(
            getattr(
                self.static_predictor,
                "device",
                getattr(self.dynamic_loader, "device", self.device),
            )
        )

        asl_e2e = e2e["asl_unimanual_e2e"]
        isl_e2e = e2e["isl_bimanual_e2e"]

        all_summaries = list(stages.values()) + list(e2e.values())
        return {
            "metadata": {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "target_port": DEFAULT_PORT,
                "base_url": DEFAULT_BASE_URL,
                "ws_url": DEFAULT_WS_URL,
                "python_version": sys.version.split()[0],
                "device": device,
                "budget_ms": self.budget_ms,
                "ws_sla_ms": 30.0,
                "iterations": iterations,
            },
            "models_loaded": {
                "asl_static_mlp": bool(self.static_predictor and self.static_predictor.is_loaded("ASL")),
                "isl_static_mlp": bool(self.static_predictor and self.static_predictor.is_loaded("ISL")),
                "asl_dynamic_lstm": bool(self.dynamic_loader and self.dynamic_loader.is_loaded("ASL")),
                "isl_dynamic_lstm": bool(self.dynamic_loader and self.dynamic_loader.is_loaded("ISL")),
            },
            "memory_profile": {
                "process_rss_before_mb": rss_before,
                "process_rss_after_mb": rss_after,
                "max_stage_peak_traced_kb": round(
                    max((s.peak_traced_kb for s in all_summaries), default=0.0), 3
                ),
            },
            "stages": {k: v.to_dict() for k, v in stages.items()},
            "multimodal_e2e": {k: v.to_dict() for k, v in e2e.items()},
            "summary": {
                "asl_e2e_mean_ms": asl_e2e.mean_ms,
                "asl_e2e_p95_ms": asl_e2e.p95_ms,
                "asl_e2e_fps": asl_e2e.estimated_max_fps,
                "isl_e2e_mean_ms": isl_e2e.mean_ms,
                "isl_e2e_p95_ms": isl_e2e.p95_ms,
                "isl_e2e_fps": isl_e2e.estimated_max_fps,
                "all_within_25ms_budget": all(s.within_budget for s in all_summaries),
                "all_within_30ms_ws_sla": all(s.p95_ms <= 30.0 for s in all_summaries),
            },
        }


def collect_system_metrics(
    iterations: int = 100,
    warmup: int = 10,
    budget_ms: float = DEFAULT_BUDGET_MS,
    device: Optional[str] = "cpu",
    output_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Convenience entry point to run SystemMetricsCollector and optionally write JSON output."""
    collector = SystemMetricsCollector(budget_ms=budget_ms, device=device)
    report = collector.collect(iterations=iterations, warmup=warmup)
    if output_path:
        out = pathlib.Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="UNMUTE Automated System Metrics Collector (Sub-task 7.1)")
    parser.add_argument("--iterations", type=int, default=100, help="Measurement iterations per stage (default: 100)")
    parser.add_argument("--warmup", type=int, default=10, help="Warmup iterations per stage (default: 10)")
    parser.add_argument("--budget-ms", type=float, default=DEFAULT_BUDGET_MS, help="Per-frame P95 latency budget in ms")
    parser.add_argument("--device", type=str, default="cpu", help="Torch execution device ('cpu' or 'cuda')")
    parser.add_argument(
        "--output",
        type=str,
        default="reports/system_metrics_report.json",
        help="Output JSON report path",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    data = collect_system_metrics(
        iterations=args.iterations,
        warmup=args.warmup,
        budget_ms=args.budget_ms,
        device=args.device,
        output_path=args.output,
    )
    s = data["summary"]
    print(
        f"System metrics collected -> {args.output} | "
        f"ASL E2E p95={s['asl_e2e_p95_ms']} ms ({s['asl_e2e_fps']} FPS) | "
        f"ISL E2E p95={s['isl_e2e_p95_ms']} ms ({s['isl_e2e_fps']} FPS) | "
        f"<=25ms budget: {s['all_within_25ms_budget']}"
    )
