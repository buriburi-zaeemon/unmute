# UNMUTE System Evaluation Plan (ASL & ISL — Week 7)

**Owner:** Contributor 3 (System Integration, NLP & Evaluation)  
**Target Service Endpoint:** `http://127.0.0.1:8505` / `ws://127.0.0.1:8505/ws/live-stream`  
**Collector Harness:** [`evaluation/system_metrics.py`](system_metrics.py) (`python -m evaluation.system_metrics --output reports/system_metrics_report.json`)

---

## 1. Metric Scope, Ownership & Data Requirements

| Category | What Is Measured | How It Is Measured | Primary Owner | Data Required |
| :--- | :--- | :--- | :--- | :--- |
| **Static ML Metrics (ASL 41 / ISL 44)** | Accuracy, Macro/Weighted Precision, Recall, F1, Confusion Matrix, Noise/1-Hand Fallback | `ml/evaluation/evaluate_static.py`, `ml/evaluation/robustness_test.py` -> `reports/*_evaluation_report.json`, `model_comparison_report.json` | Contributor 1 | Stratified `.npz` held-out test splits (`data/asl_*`, `data/isl_*`); real Kaggle/ISLRTC sets for production retraining |
| **Dynamic ML Metrics (ASL 7 / ISL 7)** | Sequence Accuracy, Macro F1, Confusion Matrix, 4-Profile Signer Invariance | `ml/dynamic/evaluate_dynamic.py --language ALL --with-signer-benchmark` -> `reports/*dynamic_evaluation_report.json`, `dynamic_signer_invariance_report.json` | Contributor 2 Track A (C1) | `T=30` disjoint video splits (`data/*dynamic_*.npz`: `15` ASL / `20` ISL WLASL clips + kinematic trajectories) |
| **CPU System Latency, FPS & Memory (`7.1`)** | Stage & E2E latency (`mean`, `p50`, `p95`, `p99`, `max` ms vs `<= 25 ms` budget), Estimated FPS, `tracemalloc` Peak KB & OS Process RSS MiB | [`evaluation/system_metrics.py`](system_metrics.py) -> `reports/system_metrics_report.json` | Contributor 3 (+ Track B `#17`) | Deterministic synthetic 21-point / 42-point kinematic streams + live checkpoints |
| **Continuous WS & 3D FPS (`7.2`)** | End-to-end WebSocket round-trip (`<= 30 ms`) on port `8505`; Three.js WebGL pause/resume context reuse across tab switches | [`evaluation/ws_benchmark.py`](ws_benchmark.py) -> `reports/ws_latency_report.json` (`uvicorn` + `websockets` + Node probe) | Contributor 3 | Live FastAPI backend on `127.0.0.1:8505` streaming binary frames across ASL & ISL |
| **Multi-Environment Robustness (`7.3`)** | Diverse hand proportions, lighting, backgrounds, camera distances, ISL inter-hand occlusion | `ml/evaluation/integration_benchmark.py` (proportions) + live webcam test checklist across varied environments | C1 (proportions) / C3 (live env) | Multi-user live camera trials in bright/dim lighting & cluttered backgrounds |
| **Sentence-Level Semantic Fidelity (`7.4`)** | Grammar precision, time-tense conjugation (ASL), SOV-to-SVO reordering (ISL), zero hallucination | Curated ASL & ISL scenario suite (`SentenceProcessor`, `BoundarySequenceBuffer`, `MockTokenGenerator`) | Contributor 3 | Annotated token sequences mapped to expected fluent English sentences |

---

## 2. Actual Observed Results vs. Planned Evaluation

### A. Implemented and Tested

- **Sub-task 7.1 — CPU System Latency, FPS & Memory Profile (`evaluation/system_metrics.py`, 100 iterations on `cpu`)** ([`reports/system_metrics_report.json`](../reports/system_metrics_report.json)):
  - **Memory Footprint**: Process RSS `528.746` MiB -> `530.996` MiB; peak Python traced allocation across any stage `158.36` KiB.
  - **Subsystem Stage P95 Latencies (CPU)**:
    - Feature Extraction (`109`-dim ASL / `228`-dim ISL): **`4.0195 ms`** (`320 FPS`) / **`7.1483 ms`** (`167 FPS`).
    - Static MLP (`ASL` / `ISL bimanual`): **`5.6334 ms`** (`203 FPS`) / **`10.5508 ms`** (`106 FPS`).
    - Dynamic LSTM `T=30` (`ASL` / `ISL`): **`2.3673 ms`** (`506 FPS`) / **`2.5725 ms`** (`481 FPS`).
    - Boundary Sequence + NLP (`ASL` / `ISL`): **`0.3406 ms`** (`4,588 FPS`) / **`0.3982 ms`** (`3,448 FPS`).
  - **Multimodal End-to-End Frame Loop (`warmup=32` exercising steady-state `T=30` LSTM + classifier + boundary buffer + NLP)**:
    - **ASL Unimanual E2E**: mean `9.918 ms`, **P95 `12.238 ms` (`100 FPS`)** — within `25.0 ms` budget.
    - **ISL Bimanual E2E**: mean `17.0133 ms`, **P95 `20.054 ms` (`58 FPS`)** — within `25.0 ms` budget.
    - **ISL Single-Hand Fallback E2E**: mean `14.9701 ms`, **P95 `18.3727 ms` (`66 FPS`)** — within `25.0 ms` budget.
- **Sub-task 7.2 — Continuous Port `8505` WebSocket Load & Three.js WebGL Lifecycle (`evaluation/ws_benchmark.py`)** ([`reports/ws_latency_report.json`](../reports/ws_latency_report.json)):
  - **ASL Unimanual WS (`60` binary frames, `warmup=35`, `ws://127.0.0.1:8505/ws/live-stream`)**: mean `5.3132 ms`, **P95 `5.9492 ms` (`188 FPS`)** — within `< 20 ms` target & `<= 30 ms` SLA.
  - **ISL Bimanual WS (`60` binary frames, `warmup=35`)**: mean `5.9499 ms`, **P95 `7.1795 ms` (`168 FPS`)** (`+1.2303 ms` bimanual P95 delta) — within `< 20 ms` target & `<= 30 ms` SLA.
  - **Raw MediaPipe Blank WS Baseline (`25` frames, `warmup=5`)**: mean `11.3813 ms`, **P95 `12.1095 ms` (`87 FPS`)** — within `< 20 ms` target & `<= 30 ms` SLA.
  - **Three.js WebGL Lifecycle (`10` tab-switch cycles)**: Verified `2` shared renderer instances across `camera-tab` / `practice-tab` / `dictionary-tab`, automatic off-screen `pause()`, and `0` active RAF leaks after `dispose()`.
- **Software Pipeline Correctness Separation (`6.4`)**: `pytest -m "not model_eval"` (`95` tests) and full `pytest tests/ -v` (`144` tests prior to 7.2 tests) verified in [`reports/week6_test_separation.md`](../reports/week6_test_separation.md).

### B. Implemented but Not Fully Evaluated

- **PyTorch Static & Dynamic Model Accuracies**: Existing `.pt` weights (`asl_static_mlp.pt`, `isl_static_mlp.pt`, `asl_dynamic_lstm.pt`, `isl_dynamic_lstm.pt`) are evaluated on synthetic/kinematic `.npz` splits plus partial WLASL dynamic clips; unrestricted real-world camera ML-only classification accuracy has **not** yet been evaluated without retraining on full external ASL/ISLRTC/WLASL datasets (live usage keeps `recognition_mode="hybrid"`).
- **Geometric & Noise Robustness**: Synthetic proportion invariance (`standard`, `slender_long_fingers`, `broad_short_fingers`, `child_small_scale`) and Gaussian landmark noise are benchmarked in `reports/week7_integration_benchmark.json` and `reports/model_comparison_report.json`, but real multi-user webcam recording suites remain pending.

### C. Planned but Incomplete

- **Sub-task 7.3 — Multi-Environment Webcam Robustness Evaluation**: Structured testing across lighting variations, camera distances, backgrounds, and ISL bimanual occlusions.
- **Sub-task 7.4 — Sentence-Level Semantic Fidelity Evaluation**: Quantitative pass-rate report across controlled ASL (Topic-Comment) and ISL (SOV + cultural greetings) token sequences vs. expected English references.
- **Week 8 (`8.1–8.4`)**: Full release validation checklist, [`reports/final_evaluation_report.md`](../reports/final_evaluation_report.md), and [`README.md`](../README.md) final synchronization.
