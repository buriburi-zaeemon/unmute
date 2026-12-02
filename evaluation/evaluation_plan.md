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
| **Multi-Environment Robustness (`7.3`)** | Diverse hand proportions, camera distances (`0.55x..1.45x`), `-30..+30 deg` roll, dim/glare/clutter OpenCV regimes, landmark jitter, and ISL inter-hand occlusion grace continuity | [`evaluation/robustness_suite.py`](robustness_suite.py) -> `reports/robustness_suite_report.json` & `ml/evaluation/integration_benchmark.py` | C1 (proportions) / C3 (multi-env & ISL occlusion) | Controlled environment frames, canonical hand poses, and multi-user live webcam QA |
| **Sentence-Level Semantic Fidelity (`7.4`)** | Exact match rate, strict-mode noise invariance, concept preservation, and zero-hallucination rate across controlled ASL/ISL sequences | [`evaluation/semantic_fidelity.py`](semantic_fidelity.py) -> `reports/semantic_fidelity_report.json` | Contributor 3 | Curated ASL Topic-Comment, ISL SOV, and Track B dynamic/compound sequences + `/api/process-sequence` |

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
- **Sub-task 7.3 — Controlled Multi-Environment Robustness Suite (`evaluation/robustness_suite.py`)** ([`reports/robustness_suite_report.json`](../reports/robustness_suite_report.json)):
  - **Users, Distances & Orientations**: **`100%`** (`5/5`) across `standard`, `slender_long_fingers`, `broad_short_fingers`, and `child_small_scale` hand profiles, `0.55x..1.45x` distance scaling, and `-30..+30 deg` roll (`1.0` feature cosine similarity); MLP distance scale agreement **`100%`** (`0.0..1e-6` feature drift).
  - **Lighting & Background Clutter**: Clean (`luma=96.26`), dim (`luma=11.18`), overexposed glare (`luma=224.47`), cluttered BGR noise, and pure-noise no-hand frames processed crash-free (`11.14–13.58 ms`) with **`0` false positives**; heuristic landmark jitter retention `100%` up to `sigma=0.012` and **`95%`** at `sigma=0.020`.
  - **Bimanual ISL Inter-Hand Occlusion**: `6` bimanual + `2` single-hand fallback frames processed cleanly with finite `228`-dim vectors, transient missing-hand dropout grace preserved by `TemporalHysteresisSmoother`, **`0` false flushes** in `BoundarySequenceBuffer`, and fluent output (`"Namaste."`).
- **Sub-task 7.4 — Sentence-Level Semantic Fidelity Evaluation (`evaluation/semantic_fidelity.py`)** ([`reports/semantic_fidelity_report.json`](../reports/semantic_fidelity_report.json)):
  - **Controlled Vocabulary Fidelity (`14` scenarios: `8` ASL + `6` ISL)**: **Exact match `1.0000`**, **Strict-mode noise invariance `1.0000`**, **Concept preservation `1.0000`**, **Hallucination rate `0.0000`** across `BoundarySequenceBuffer`, strict `SequenceBuffer`, `MockTokenGenerator(include_noise=True)`, and `POST /api/process-sequence`.
  - **Out-of-Scope Fallback Check**: Verified non-lexicon token combinations (`YESTERDAY CAT SLEEP`, `WHAT HOME WATER`) emit deterministic outputs with **`0` hallucinated words** (`out_of_scope_hallucination_detected = false`).
- **Software Pipeline Correctness Separation (`6.4`)**: `pytest -m "not model_eval"` (`95` tests) and full `pytest tests/ -v` verified in [`reports/week6_test_separation.md`](../reports/week6_test_separation.md).

### B. Implemented but Not Fully Evaluated

- **PyTorch Static & Dynamic Model Accuracies**: Existing `.pt` weights (`asl_static_mlp.pt`, `isl_static_mlp.pt`, `asl_dynamic_lstm.pt`, `isl_dynamic_lstm.pt`) are evaluated on synthetic/kinematic `.npz` splits plus partial WLASL dynamic clips; unrestricted real-world camera ML-only classification accuracy has **not** yet been evaluated without retraining on full external ASL/ISLRTC/WLASL datasets (live usage keeps `recognition_mode="hybrid"`).
- **Live Human Multi-Environment Field Trials**: [`reports/robustness_suite_report.json`](../reports/robustness_suite_report.json) validates controlled synthetic OpenCV lighting/clutter transforms and landmark perturbations; structured live multi-user human webcam field recordings across physical rooms remain manual QA.

### C. Planned but Incomplete

- **Week 8 (`8.1–8.4`)**: Full release validation checklist, [`reports/final_evaluation_report.md`](../reports/final_evaluation_report.md), and [`README.md`](../README.md) final synchronization.

---

## 3. Pause-and-Report Checkpoint — End of Week 7

1. **Evaluation framework completed**: `evaluation/system_metrics.py` (`7.1`), `evaluation/ws_benchmark.py` (`7.2`), `evaluation/robustness_suite.py` (`7.3`), `evaluation/semantic_fidelity.py` (`7.4`), and `evaluation/evaluation_plan.md`.
2. **Actual metrics collected for ASL & ISL**: CPU latency/FPS/RSS (`reports/system_metrics_report.json`), live port `8505` WebSocket RTT + WebGL tab audit (`reports/ws_latency_report.json`), controlled multi-environment robustness (`reports/robustness_suite_report.json`), and 14-scenario semantic fidelity (`reports/semantic_fidelity_report.json`).
3. **Metrics still unavailable**: Large-scale real-world webcam classification accuracy (`StaticASL_MLP` / `StaticISL_MLP` / `DynamicSignLSTM` live wild datasets) and multi-human lighting field trial recordings — external Kaggle/ISLRTC retraining and physical webcam QA remain outside synthetic splits.
4. **System-level latency & FPS (ASL vs ISL)**: On CPU (`100` iters), ASL E2E **P95 `12.238 ms` (`100 FPS`)** vs ISL bimanual E2E **P95 `20.054 ms` (`58 FPS`)**; over live TCP loopback `ws://127.0.0.1:8505/ws/live-stream` (`60` frames), ASL **P95 `5.9492 ms` (`188 FPS`)** vs ISL bimanual **P95 `7.1795 ms` (`168 FPS`)**, both well inside the `<= 30.0 ms` WS SLA.
5. **Robustness results**: `100%` canonical hand proportion/distance/roll retention, `0` background clutter false positives across dim (`11.18` luma) to glare (`224.47` luma), `95%` classifier retention at `sigma=0.020` landmark noise, and `0` false sequence flushes during ISL 2nd-hand occlusion & transient `<0.6s` dropouts.
6. **Sentence-level evaluation results**: `100%` (`14/14`) exact match, noise invariance, concept preservation, and `0%` hallucination across controlled ASL Topic-Comment & ISL SOV sequences after unifying strict `TokenNormalizer` lexicons (`_CONTROLLED_NLP_WORDS`) with `nlp/vocabulary.py`.
7. **Limitations discovered**: Fixed strict-lexicon sync gap during 7.4 development (resolved in `nlp/token_normalizer.py`); NLP translation remains strictly rule-based over controlled vocabulary; live ML checkpoints trained on synthetic/kinematic + partial WLASL splits.
