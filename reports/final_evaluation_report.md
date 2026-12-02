# UNMUTE — Project-Wide Final Evaluation Report (Week 8)

**Sub-task:** `8.3 — Project-Wide Evaluation Report Compilation` (+ Track B Deliverable `#17` Closure)  
**Target Service Port:** `8505` (`http://127.0.0.1:8505` / `ws://127.0.0.1:8505/ws/live-stream`)  
**Languages Supported:** American Sign Language (`ASL`, unimanual `109`-dim) & Indian Sign Language (`ISL`, bimanual `228`-dim + single-hand fallback)

> [!IMPORTANT]
> **Honest Capability Classification**: All metrics in this report are taken verbatim from executed evaluation scripts and generated JSON/Markdown artifacts under [`reports/`](.). UNMUTE performs **controlled-vocabulary** static, dynamic, and grammar-rule translation across ASL and ISL; it does **not** claim unrestricted open-vocabulary sign language machine translation.

---

## 1. Status Classification Overview

| Status Category | Scope & Verified Evidence |
| :--- | :--- |
| **Implemented and tested** | Dual `109`-dim ASL & `228`-dim ISL `FeatureEngineer` (`max_abs_diff = 0.0`); `ASLClassifier` self-phalange heuristic (`100%` on canonical hand profiles); hardened `TemporalGestureTracker`; Track A `DynamicSignLSTM` architecture, training & held-out evaluation; Track B `DynamicRecognizer` (`T=30` rolling buffer, loader & fallback), `BoundarySequenceBuffer` arbitration & segmentation; deterministic `nlp/` (`Token`, `TokenNormalizer`, `SequenceBuffer`, `ASLGrammarEngine`, `ISLGrammarEngine`, `SentenceProcessor`, `MockTokenGenerator`); FastAPI REST + WebSocket (`8505`) + async bilingual `VideoProcessor` (`SRT`/`VTT`/`JSON`/`TXT`); Three.js WebGL 3D guide + `5`-finger trajectory trails + Web Speech (`en-US`/`en-IN`); automated `evaluation/` benchmarks, release validation & stdlib coverage suite. |
| **Implemented but not fully evaluated** | Real-world unconstrained camera ML-only classification (`StaticASL_MLP` `1.62%` / `StaticISL_MLP` `5.15%` currently reflect synthetic Gaussian benchmark splits; `DynamicSignLSTM` evaluation mixes `15` ASL / `20` ISL real WLASL clips with `336` multi-profile kinematic sequences per language); physical multi-person webcam lighting trials & live hardware speaker audio playback (covered in automated runs with OpenCV transforms / DOM synthesis probes, leaving live human room QA manual). |
| **Planned but incomplete** | Retraining `StaticASL_MLP` and `StaticISL_MLP` on external Kaggle *ASL Alphabet* + ISLRTC datasets and fine-tuning `DynamicSignLSTM` on full external WLASL + AI4Bharat/INCLUDE corpora before switching default backend mode from `"hybrid"` to `"mlp"`. |

---

## 2. Architecture & Cross-Team Integration Summary

```text
Webcam / Uploaded Video
  -> MediaPipe HandLandmarker (1 hand ASL / 2 hands ISL)
  -> FeatureEngineer (109-dim ASL / 228-dim ISL, OPT-01 single pass per frame)
  -> Parallel Runtime Recognition:
       • Static Path:  ASLClassifier (heuristic) / StaticSignPredictor (MLP) + TemporalHysteresisSmoother
       • Dynamic Path: DynamicRecognizer (T=30 DynamicSignLSTM + TemporalGestureTracker fallback)
       • Custom Path:  GestureTrainer (k-NN local user gestures)
  -> BoundarySequenceBuffer (Custom > Dynamic LSTM > Static arbitration; pause/rest/disappear boundaries)
  -> NLP Pipeline (TokenNormalizer -> ASLGrammarEngine / ISLGrammarEngine -> SentenceProcessor)
  -> FastAPI Port 8505 Response & UI (5-finger trails, Three.js WebGL 3D Inspector, Web Speech TTS)
```

| Track / Owner | Integrated Contributions |
| :--- | :--- |
| **Contributor 1 (ML Foundation & Static Engine)** | `sign_engine/feature_engineering.py`, self-phalange bone-ratio `sign_engine/asl_classifier.py`, `ml/data/`, `ml/models/static_mlp.py` (`StaticASL_MLP`, `StaticISL_MLP`), `ml/inference/static_predictor.py` (`TemporalHysteresisSmoother`), Three.js r128 WebGL 3D hand guide & `OrbitControls`, dedicated port `8505` (`run.py`, `stop.py`), OPT-01/OPT-02. |
| **Contributor 2 Track A (Pranav Akshit)** | `ml/dynamic/` (`T=30` sequence preparation, WLASL clip ingestion + multi-profile kinematic synthesis, bidirectional `DynamicSignLSTM`, training & held-out + 4-profile signer invariance evaluation). |
| **Contributor 2 Track B (`AnanyaRana2312`)** | `reports/dynamic_tracker_audit.md`, hardened `sign_engine/temporal_tracker.py`, `sign_engine/dynamic_recognizer.py`, `sign_engine/sequence_buffer.py`, dynamic/compound NLP lexicon & SOV object rules, bilingual `POST /api/upload-video?language=ASL\|ISL` + `VideoProcessor`, `static/app.js` 5-finger trails (`#ff9f1c`, `#00f0ff`, `#20bf6b`, `#9b5de5`, `#f72585`) & `DYNAMIC_COMPOUND_GUIDES`. |
| **Contributor 3 (NLP, Integration & Evaluation)** | `nlp/` schema, normalizer, buffer, grammar engines, processor & `MockTokenGenerator`; `/api/process-sequence` & session buffers; `en-US`/`en-IN` Web Speech TTS + Replay/Clear UX; Week 6 test separation (`pytest.ini`, `tests/conftest.py`); Week 7–8 `evaluation/` harnesses (`system_metrics.py`, `ws_benchmark.py`, `robustness_suite.py`, `semantic_fidelity.py`, `release_validation.py`, `coverage_report.py`). |

---

## 3. System Throughput, Latency, WebSocket & Memory Metrics

### 3.1 Full Multimodal CPU Latency, FPS & Memory (`reports/system_metrics_report.json`)
Measured on Python `3.11.9` (`device="cpu"`, `100` iterations, `budget_ms = 25.0`, `ws_sla_ms = 30.0`, all 4 checkpoints loaded):
- **Process Memory**: RSS `528.746 MiB` -> `530.996 MiB` (`+2.250 MiB` across full sweep); peak traced Python heap allocation across any stage = **`158.36 KiB`**.

| Stage / End-to-End Pipeline | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) | Est. Max FPS | Peak KB | Budget (`<= 25 ms`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Feature Extraction — ASL (`109`-dim) | 3.1188 | 2.8361 | 4.0195 | 4.1891 | 320 | 18.008 | Pass |
| Feature Extraction — ISL (`228`-dim) | 5.9525 | 5.7239 | 7.1483 | 10.5366 | 167 | 17.090 | Pass |
| Static MLP — ASL | 4.9158 | 5.1179 | 5.6334 | 7.3279 | 203 | 13.904 | Pass |
| Static MLP — ISL Bimanual | 9.4112 | 10.1566 | 10.5508 | 10.6946 | 106 | 20.691 | Pass |
| Dynamic LSTM (`T=30`) — ASL | 1.9735 | 1.9847 | 2.3673 | 2.5163 | 506 | 12.104 | Pass |
| Dynamic LSTM (`T=30`) — ISL | 2.0766 | 2.1480 | 2.5725 | 3.0672 | 481 | 17.810 | Pass |
| Boundary Sequence + NLP — ASL | 0.2180 | 0.2074 | 0.3406 | 0.5044 | 4,588 | 39.810 | Pass |
| Boundary Sequence + NLP — ISL | 0.2900 | 0.2908 | 0.3982 | 0.4155 | 3,448 | 38.195 | Pass |
| **Multimodal E2E — ASL Unimanual** | **9.9180** | 9.8049 | **12.2380** | 13.3523 | **100** | 145.133 | Pass |
| **Multimodal E2E — ISL Bimanual** | **17.0133** | 16.8723 | **20.0540** | 20.6103 | **58** | 158.360 | Pass |
| **Multimodal E2E — ISL 1-Hand Fallback** | **14.9701** | 14.5961 | **18.3727** | 19.2977 | **66** | 124.218 | Pass |

- **Isolated Static Feature + MLP Micro-Benchmark (`reports/week7_integration_benchmark.json`, `300` CPU iters)**:
  - ASL `109`-dim E2E: mean **`0.8276 ms`**, P95 **`1.2923 ms`** (`1,208 FPS`, `< 10 ms` target).
  - ISL Dual `228`-dim E2E: mean **`1.4351 ms`**, P95 **`2.1427 ms`** (`696 FPS`, `< 10 ms` target).
  - ISL Fallback E2E: mean **`0.7366 ms`**, P95 **`1.1924 ms`** (`1,357 FPS`, `< 10 ms` target).
  - **OPT-01 (`precomputed_features`)** reduced `ASLClassifier.classify_hand()` from `0.4226 ms` to **`0.1259 ms` (`~3.36x` faster)** (`reports/deep_code_analysis_report.md`).

### 3.2 Continuous Port `8505` WebSocket Load (`reports/ws_latency_report.json`)
Measured against live `uvicorn` + `websockets` on `ws://127.0.0.1:8505/ws/live-stream` (`< 20 ms` target, `<= 30.0 ms` SLA):

| WebSocket Workload | Iterations (Warmup) | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) | Est. Max FPS | Within `< 20 ms` / `<= 30 ms` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ASL Unimanual WS (Binary JPEG)** | 60 (35) | **5.3132** | 5.3103 | **5.9492** | 7.0731 | **188** | Yes / Yes |
| **ISL Bimanual WS (Binary JPEG)** | 60 (35) | **5.9499** | 5.7950 | **7.1795** | 8.7083 | **168** | Yes / Yes |
| **Raw MediaPipe Blank WS (No Hand)** | 25 (5) | **11.3813** | 11.2480 | **12.1095** | 12.7334 | **87** | Yes / Yes |

- **Bimanual ISL vs. Unimanual ASL P95 Delta**: **`+1.2303 ms`**.

---

## 4. Machine Learning & Classifier Evaluation Metrics

| Model / Engine | Classes / Feature Dim | Dataset / Split Provenance | Observed Result | Source Report |
| :--- | :---: | :--- | :--- | :--- |
| **`StaticASL_MLP`** | 41 classes (`109`-dim, `133,417` params) | `data/asl_test.npz` (`308` test samples from `generate_benchmark_dataset`) | Acc **`1.62%`** (`0.0162`), Macro F1 **`0.0112`**, `0.003 ms/sample` | [`asl_evaluation_report.json`](asl_evaluation_report.json), [`model_comparison_report.json`](model_comparison_report.json) |
| **`asl_rf_model.joblib`** (Baseline) | 36 classes (`109`-dim, `18.27 MB`) | Same ASL benchmark split | Acc **`1.95%`**, Macro F1 **`0.0010`**, `0.037 ms/sample` | [`model_comparison_report.json`](model_comparison_report.json) |
| **`StaticISL_MLP`** | 44 classes (`228`-dim, `525,100` params) | `data/isl_test.npz` (`330` test samples from `generate_benchmark_dataset`) | Acc **`5.15%`** (`0.0515`), Macro F1 **`0.0248`**, `47.06%` 1-hand retention | [`isl_evaluation_report.json`](isl_evaluation_report.json), [`model_comparison_report.json`](model_comparison_report.json) |
| **`ASLClassifier`** (Rule Engine) | Unimanual anatomical tree | `20` canonical hand poses across 4 profiles | **`100.0%`** (`20/20`) cross-profile invariance | [`week7_integration_benchmark.json`](week7_integration_benchmark.json) |
| **ASL `DynamicSignLSTM`** | 7 dynamic (`109`-dim, `644,615` params) | `51` held-out samples across `28` disjoint `video_id`s (`15` WLASL + kinematic) | Acc **`100.00%`**, Macro F1 **`1.0000`**, Mean `1.1539 ms` (`866.6 seq/s`) | [`asl_dynamic_evaluation_report.json`](asl_dynamic_evaluation_report.json), [`dynamic_signer_invariance_report.json`](dynamic_signer_invariance_report.json) |
| **ISL `DynamicSignLSTM`** | 7 dynamic (`228`-dim, `766,471` params) | `49` held-out samples across `28` disjoint `video_id`s (`20` WLASL + kinematic) | Acc **`97.96%`**, Macro F1 **`0.9780`** (`HELLO` rec `85.71%`, `WATER` prec `85.71%`), Mean `1.3722 ms` (`728.8 seq/s`) | [`isl_dynamic_evaluation_report.json`](isl_dynamic_evaluation_report.json), [`dynamic_signer_invariance_report.json`](dynamic_signer_invariance_report.json) |
| **4-Profile Dynamic Signer Invariance** | 7 classes x 4 profiles (`84` trials/lang) | `standard`, `slender_long_fingers`, `broad_short_fingers`, `child_small_scale` | ASL **`100.00%`** / ISL **`100.00%`** | [`dynamic_signer_invariance_report.json`](dynamic_signer_invariance_report.json) |

---

## 5. Multi-Environment Robustness, Occlusion & User Experience Metrics

### 5.1 Controlled Multi-Environment Robustness (`reports/robustness_suite_report.json`)
- **Hand Proportions & Camera Distance**: **`100%`** (`5/5` each across `standard`, `slender_long_fingers`, `broad_short_fingers`, `child_small_scale`) and **`100%`** across `far_0.55x`, `nominal_1.00x`, and `close_1.45x` scales; Static MLP scale drift `0.0` at `0.70x`/`1.00x` and `1e-6` at `1.35x`.
- **Orientation Roll (`-30..+30 deg`)**: Feature cosine similarity **`1.0`** and classifier accuracy **`1.0`** at `-30`, `-15`, `0`, `+15`, and `+30 deg`.
- **Lighting & Background Clutter**: Across `nominal_clean` (`luma=96.26`), `low_light_dim` (`luma=11.18`), `bright_overexposed_glare` (`luma=224.47`), `cluttered_background` (`luma=114.02`), and `pure_noise_no_hand` (`luma=127.19`), MediaPipe extraction completed crash-free in `11.14–13.58 ms` with **`0` false positives** (`clutter_zero_false_positives = true`).
- **Gaussian Landmark Jitter Resilience (`40` trials/sigma)**: **`100%`** at `sigma=0.000`, `0.005`, `0.012`, and **`95%`** at `sigma=0.020`; Static MLP tremor agreement **`84%`** (`sigma=0.01`), **`80%`** (`0.02`), **`64%`** (`0.05`).
- **ISL Bimanual Inter-Hand Occlusion**: `6` bimanual + `2` single-hand fallback frames produced all finite `228`-dim vectors, preserved transient dropout grace in `TemporalHysteresisSmoother`, caused **`0` false flushes** in `BoundarySequenceBuffer`, and yielded `"Namaste."`.

### 5.2 Frontend 3D Visualizer & UX Verification (`reports/ws_latency_report.json`, `tests/test_speech_alignment.py`, `tests/test_full_system_audit.py`)
- **WebGL Context Lifecycle (`10` tab-switch cycles)**: `2` shared renderer instances across `camera-tab`, `practice-tab`, and `dictionary-tab`; automatic off-screen animation pause and **`0` leaked `requestAnimationFrame` loops** after `dispose()`.
- **Dictionary, Practice Studio & 3D Guide Parity**: Verified **`47/47` (100%) three-way parity** across `/api/dictionary`, `FALLBACK_SIGN_GUIDE`, and `getCanonicalLandmarks()`, plus Track B `DYNAMIC_COMPOUND_GUIDES` (`HELP`, `WATER`, `NAMASTE`, `WHAT`) and `5`-finger color coding (`#ff9f1c`, `#00f0ff`, `#20bf6b`, `#9b5de5`, `#f72585`).
- **Speech Synthesis & DOM Synchronization**: Verified automated `en-US` (`ASL`) / `en-IN` (`ISL`) locale selection, Replay & Clear TTS hooks, transcript segment selection, and `.srt`/`.vtt`/`.json`/`.txt` exports in `tests/test_speech_alignment.py`.

---

## 6. Sentence-Level NLP Semantic Fidelity, Supported Patterns & Rules

### 6.1 Semantic Fidelity Results (`reports/semantic_fidelity_report.json`)
Evaluated across **`14` scenarios (`8` ASL + `6` ISL)** comparing clean sequences, `MockTokenGenerator(include_noise=True)`, and `POST /api/process-sequence`:
- **Overall / ASL (`8`) / ISL (`6`)**: Exact match rate **`1.0` (`14/14`)**, noise invariance rate **`1.0`**, concept preservation rate **`1.0`**, hallucination rate **`0.0`**.
- **Out-of-Scope Boundary Check**: Unknown lexicon sequences (`["YESTERDAY", "CAT", "SLEEP"]` $\to$ `"Cat sleep yesterday."`; `["WHAT", "HOME", "WATER"]` $\to$ `"What home water?"`) execute deterministically with **zero hallucinated words**.

### 6.2 Supported Grammar Patterns, Rules & Transformation Examples
Implemented deterministically in [`nlp/vocabulary.py`](../nlp/vocabulary.py), [`nlp/token_normalizer.py`](../nlp/token_normalizer.py), [`nlp/grammar_rules.py`](../nlp/grammar_rules.py), and [`nlp/sentence_processor.py`](../nlp/sentence_processor.py):

- **Normalization & Debouncing**: `TokenNormalizer` uppercases, resolves `SYNONYM_MAP` (`THANKS -> THANK YOU`, `THANKYOU -> THANK YOU`, `NAMASKAR -> NAMASTE`, `THUMB UP -> THUMBS UP`, etc.), resolves `ALIAS_MAP` for static letters (`PEACE -> V`, `OKAY -> F`, `STOP -> 5`), and rejects low-confidence or duplicate window tokens in `SequenceBuffer` / `BoundarySequenceBuffer`.
- **ASL (`ASLGrammarEngine`)**: Extracts `TIME_MARKERS_PAST` (`YESTERDAY`, `BEFORE`, `PAST`, `LAST_WEEK`, `AGO`), `TIME_MARKERS_FUTURE` (`TOMORROW`, `LATER`, `FUTURE`, `NEXT_WEEK`, `SOON`), and `TIME_MARKERS_PRESENT` (`TODAY`, `NOW`, `CURRENT`), maps pronouns (`PRONOUN_MAP`), inflects `14` controlled verbs (`VERB_CONJUGATIONS`), inserts an opening greeting comma (`HELLO`/`NAMASTE` before `THANK YOU`, `PLEASE`, `HELP`, `WATER`), and repositions the time marker at sentence end.
- **ISL (`ISLGrammarEngine`)**: Pops opening cultural greeting (`NAMASTE`/`HELLO` -> `"Namaste,"` / `"Hello,"`), detects 3-token Subject-Object-Verb clauses (`Pronoun + (Pronoun | NOUN_OBJECTS{"WATER","HOME","HELP"}) + Verb`) and reorders them to English SVO (`"will <verb>"` helper tense when preceded by `NAMASTE`), falling back to ordered pronoun/verb formatting otherwise.
- **Formatting & Shortcuts**: `PHRASE_MAP` handles direct expressions (`"I LOVE YOU"` -> `"I love you."`, `"NAMASTE"` -> `"Namaste."`, etc.); `_format_sentence` capitalizes standalone `I` and ends with `?` when any `QUESTION_WORDS` (`WHAT`, `WHERE`, `WHEN`, `WHY`, `WHO`, `HOW`, `WHICH`) is present (otherwise `.`).

| Language | Input Token Sequence | Transformed Output Sentence | Rule Applied |
| :---: | :--- | :--- | :--- |
| ASL | `["YESTERDAY", "ME", "GO", "HOME"]` | `I went home yesterday.` | Topic-Time extraction -> past verb + pronoun + trailing time marker |
| ASL | `["TOMORROW", "I", "HELP", "YOU"]` | `I will help you tomorrow.` | Future time marker -> auxiliary `will help` |
| ASL | `["WHERE", "YOU", "GO"]` | `Where you go?` | `QUESTION_WORDS` terminal `?` formatting |
| ASL | `["HELLO", "THANK YOU"]` | `Hello, thank you.` | Greeting comma insertion before dynamic compound gloss |
| ISL | `["I", "WATER", "WANT"]` | `I want water.` | 3-token SOV -> SVO with `NOUN_OBJECTS["WATER"]` |
| ISL | `["NAMASTE", "I", "YOU", "HELP"]` | `Namaste, I will help you.` | Cultural greeting prefix + SOV -> SVO + future helper inflection |
| ISL | `["NAMASTE", "I", "WATER", "NEED"]` | `Namaste, I will need water.` | Cultural greeting prefix + SOV -> SVO (`WATER` object) |

---

## 7. Release Validation, Test Suite & Coverage Summary (Week 8)

### 7.1 Port `8505` Release Validation (`reports/release_validation_report.json`)
`python -m evaluation.release_validation` verified **`all_passed = true`** across all **`7`** end-to-end checks on live `127.0.0.1:8505`:
1. `launchers_and_port_8505`: `run.py`, `stop.py`, `start.bat`, `start.ps1` (`UNMUTE_PORT = 8505`, CLI `--help` exit `0`).
2. `frontend_assets_and_ui_hooks`: HTTP `200` on `/`, `/static/app.js`, `/static/styles.css`, `/static/three.min.js`, `/static/OrbitControls.js`.
3. `status_and_dictionary`: `asl_mlp`, `isl_mlp`, `asl_dynamic_lstm`, `isl_dynamic_lstm` loaded; `dictionary_size = 47`.
4. `rest_inference_and_nlp`: ASL `"I went home yesterday."`, ISL `"Namaste, I will need water."`, `isl_bimanual_verified = true`.
5. `websocket_live_stream`: Live `ws://127.0.0.1:8505/ws/live-stream` stream verified.
6. `video_upload_and_subtitles`: Both `ASL` and `ISL` uploads + `.srt`, `.vtt`, `.json`, `.txt` exports verified.
7. `custom_gesture_crud`: Save, list, and delete lifecycle verified.

### 7.2 Full Test Suite & Line Coverage (`reports/test_coverage_report.json`, `reports/week8_test_coverage.md`)
- **Full Pytest Suite**: **`151 passed, 0 failed`** (`unit`: **63**, `integration`: **41**, `model_eval`: **47**) enforced under `--strict-markers` in [`pytest.ini`](../pytest.ini) & [`tests/conftest.py`](../tests/conftest.py).
- **Stdlib `trace.Trace` + `co_lines()` Coverage**: **6728 / 8054 executable lines (`83.54%`)** across `51` source modules (`backend/` `91.3%`, `sign_engine/` `87.95%`, `nlp/` `95.87%`, `evaluation/` `77.99%`, `ml/` `78.75%`), collected with path-scoped filtering and `threading.settrace` without third-party dependencies.

---

## 8. Known Limitations & Remaining Pre-Production Work

1. **Static MLP Weights (`asl_static_mlp.pt`, `isl_static_mlp.pt`)**: Current saved `.pt` checkpoints were trained on `generate_benchmark_dataset` synthetic Gaussian data (`1.62%` ASL / `5.15%` ISL accuracy). Live recognition relies on `recognition_mode="hybrid"` (`ASLClassifier` + `TemporalGestureTracker`); real Kaggle *ASL Alphabet* + ISLRTC dataset ingestion & retraining is required before switching to `"mlp"`.
2. **Dynamic LSTM Domain Scope**: `DynamicSignLSTM` held-out evaluation (`100.00%` ASL / `97.96%` ISL) combines partial WLASL clips (`15` ASL / `20` ISL; `Z` has `0` entries in `WLASL_v0.3.json`) with articulated kinematic sequences; multi-signer live video retraining (full WLASL + AI4Bharat/INCLUDE) is required prior to disabling heuristic fallback.
3. **Controlled NLP Vocabulary & Grammar**: Grammar transformations cover the curated lexicons in [`nlp/vocabulary.py`](../nlp/vocabulary.py) and [`nlp/token_normalizer.py`](../nlp/token_normalizer.py); arbitrary open-ended sentences outside those parts of speech pass through cleanly in lowercase without semantic paraphrasing.
4. **Manual Interactive Hardware QA**: Automated release validation uses live TCP/WS on port `8505` with deterministic landmarks and synthetic video clips; end-to-end physical webcam sensor capture and physical audio playback through local speakers require manual human sign-off per deployment environment.

---

## 9. Contributor 3 + Track B Delivered Artifacts

- **NLP Package**: `nlp/__init__.py`, `nlp/token_schema.py`, `nlp/vocabulary.py`, `nlp/token_normalizer.py`, `nlp/sequence_buffer.py`, `nlp/grammar_rules.py`, `nlp/sentence_processor.py`, `nlp/mock_generator.py`
- **Track B Runtime & Integration**: `sign_engine/temporal_tracker.py` (+ `reports/dynamic_tracker_audit.md`), `sign_engine/dynamic_recognizer.py`, `sign_engine/sequence_buffer.py`, `sign_engine/video_processor.py`, `backend/main.py`, `static/app.js`, `architecture.puml`, `reports/contributor_2_split_handover.md`
- **Evaluation & Documentation**: `evaluation/__init__.py`, `evaluation/evaluation_plan.md`, `evaluation/system_metrics.py`, `evaluation/ws_benchmark.py`, `evaluation/robustness_suite.py`, `evaluation/semantic_fidelity.py`, `evaluation/release_validation.py`, `evaluation/coverage_report.py`, `reports/*`, `reports/operational_runbook.md`, `README.md`
- **Automated Test Suites**: `pytest.ini`, `tests/conftest.py`, `tests/test_nlp_week2.py`, `tests/test_nlp_week3.py`, `tests/test_mock_generator.py`, `tests/test_nlp_week4.py`, `tests/test_speech_alignment.py`, `tests/test_dynamic_integration.py`, `tests/test_software_correctness_vs_ml_eval.py`, `tests/test_system_metrics.py`, `tests/test_ws_benchmark.py`, `tests/test_robustness_suite.py`, `tests/test_semantic_fidelity.py`, `tests/test_release_and_coverage.py`
