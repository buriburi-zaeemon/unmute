# UNMUTE Contributor 2 — Track B Split Handover Report
**Branch:** `contributor-2-dynamic-nlp`  
**Scope:** Dynamic Runtime Recognition, Boundary Sequence Management, Deterministic NLP Extensions, Backend/Video Wiring, and Frontend Trajectory Visualization (Deliverables `#1`, `#12`–`#17`)  
**Sibling Track A Dependency (`main` / `contributor-1-ml-foundation`):** `ml/dynamic/*` and trained checkpoints (`asl_dynamic_lstm.pt`, `isl_dynamic_lstm.pt`) preserved untouched.

---

## 1. Delivered Components & File Inventory

### Track B Deliverable `#1` — Temporal Tracker Audit & Hardening
- **`reports/dynamic_tracker_audit.md`**: Audits coordinate assumptions, velocity/oscillation thresholds, `t = 0.0` cooldown edge case, static-pose collisions (`THUMBS UP` vs `YES`, `STOP` vs `HELLO`), and LSTM coexistence boundaries.
- **`sign_engine/temporal_tracker.py`**:
  - Validates 21-point landmarks (`ValueError` on wrong length or non-finite values).
  - Raised default `min_wrist_velocity` to `0.12`, fixed `t = 0.0` truthiness cooldown bug, and added orientation/curl collision guards between static holds and dynamic triggers.
  - Added `is_resting_pose()`, `get_wrist_velocity_stats()`, and optional bimanual `secondary_landmarks` support.

### Track B Deliverable `#12` — Runtime Dynamic Recognizer
- **`sign_engine/dynamic_recognizer.py`** (exported from `sign_engine/__init__.py`):
  - `RollingFeatureBuffer`: thread-safe sliding `T=30` window (`109`-dim ASL / `228`-dim ISL) with validation, language-change resets, and temporal resampling/padding via `ml/dynamic/sequence_preparation.py`.
  - `DynamicModelLoader`: startup loader and CPU/CUDA warmup wrapper for `asl_dynamic_lstm.pt` and `isl_dynamic_lstm.pt`.
  - `DynamicRecognizer`: lazy-imports `ml.dynamic` dependencies to avoid circular imports (`ml.data <-> sign_engine`), accepts `precomputed_features` and `precomputed_feature_vector` to preserve OPT-01 single-pass feature extraction per frame, gates inference on active wrist/fingertip motion, enforces `stability_frames=2` + `cooldown_seconds=0.9`, and falls back seamlessly to `TemporalGestureTracker` (`source="heuristic_fallback"`).

### Track B Deliverable `#13` & `#14` — Boundary Sequence Management & Dynamic NLP Rules
- **`sign_engine/sequence_buffer.py`** (exported from `sign_engine/__init__.py`):
  - `BoundarySequenceBuffer` and `BoundaryEvent`: wraps `nlp.sequence_buffer.SequenceBuffer` with thread-safe timing state (`pause_boundary_seconds=1.8`, `resting_boundary_seconds=0.75`, `missing_grace_seconds=0.60`), non-destructive sentence readiness telemetry (`ingest_frame()`), and strict candidate priority arbitration (**Custom Gesture > Dynamic LSTM > Static Classifier**).
  - Maintains drop-in compatibility (`add_token`, `clear`, `pop_last`, `get_tokens`, `get_token_texts`, `set_language`, `.language`) with live backend session management.
- **`nlp/token_normalizer.py`**, **`nlp/vocabulary.py`**, **`nlp/grammar_rules.py`**:
  - Added `"WATER"` to both `ASL_LEXICON` and `ISL_LEXICON`, mapped `"THANKYOU" -> "THANK YOU"` in `SYNONYM_MAP`, and preserved explicit non-letter `sign_type="dynamic"` across token normalization.
  - Added `NOUN_OBJECTS = {"WATER", "HOME", "HELP"}` in `nlp/vocabulary.py`, ASL greeting comma formatting (`["HELLO", "THANK YOU"]` -> `"Hello, thank you."`), and ISL SOV object reordering for noun objects (`["I", "WATER", "WANT"]` -> `"I want water."`; `["NAMASTE", "I", "WATER", "NEED"]` -> `"Namaste, I will need water."`).

### Track B Deliverable `#15` — Backend Live Pipeline & Bilingual Video Processing
- **`backend/main.py`**:
  - Instantiates `DynamicModelLoader(warmup=True)` at startup and exposes `"asl_dynamic_lstm"` / `"isl_dynamic_lstm"` in `GET /api/status` (`ml_models_loaded`).
  - Manages per-session `DynamicRecognizer` instances (`get_session_dynamic_recognizer`) alongside `BoundarySequenceBuffer` across both `/api/predict-frame` and `/ws/live-stream`, emitting `dynamic_prediction` and `sequence_tokens` telemetry while keeping OPT-01 single-pass ASL `FeatureEngineer.extract_features()` execution intact.
  - Clears session `DynamicRecognizer` state alongside `BoundarySequenceBuffer` in `POST /api/sequence/clear` and WebSocket `clear_sequence`.
  - Extends `POST /api/upload-video` (`language` parameter `"ASL"` | `"ISL"`, validated with `_normalize_language`) and `_async_process_video_job`.
- **`sign_engine/video_processor.py`**:
  - Accepts optional `dual_extractor`, `static_predictor`, and `dynamic_model_loader`, plus `language: str = "ASL"` on `process_video()`, enabling bilingual ISL dual-hand extraction and dynamic LSTM classification inside offline video jobs while preserving existing SRT/VTT outputs and single-arg defaults.

### Track B Deliverable `#16` — Frontend Trajectory Trails, Compound Inspector & Architecture Sync
- **`static/app.js`**:
  - Tracks `secondaryLandmarks`, `lastDynamicPrediction`, and up to 16 frames of per-finger fingertip history (`fingerTrailHistory`) in `handlePredictionResult()` (resetting cleanly on hand disappearance) and allows dynamic signs (`sign_type === "dynamic"`, `conf >= 0.80`) to upgrade transient single-letter entry detections.
  - Renders 5 color-coded fingertip motion trails (`thumb` `#ff9f1c`, `index` `#00f0ff`, `middle` `#20bf6b`, `ring` `#9b5de5`, `pinky` `#f72585`) plus secondary bimanual ISL skeletons in `drawLandmarks()` via `_drawFingerTrails()` and `_drawHandSkeleton()`.
  - Adds `DYNAMIC_COMPOUND_GUIDES` (`HELP`, `WATER`, `NAMASTE`, `WHAT`) outside `FALLBACK_SIGN_GUIDE` and upgrades `openInspectorModal()` for dynamic and compound glosses (e.g., `"HELLO THANK YOU"`) while maintaining strict 47-sign three-way parity across `ASL_DICTIONARY_DATA`, `FALLBACK_SIGN_GUIDE`, and `getCanonicalLandmarks`.
- **`architecture.puml`**:
  - Replaced `[Planned]` / `[Wiring Pending]` notes on `DynamicLSTM`, declared `DynRec` (`sign_engine/dynamic_recognizer.py`) and `BoundaryBuf` (`sign_engine/sequence_buffer.py`), and wired end-to-end runtime arrows using strictly unique hex colors.

### Track B Deliverable `#17` — Integration Test Suite
- **`tests/test_dynamic_integration.py`**:
  - Covers `RollingFeatureBuffer` validation & thread safety, `DynamicModelLoader` real checkpoint inference (`109`-dim ASL / `228`-dim ISL), motion/resting suppression, `TemporalGestureTracker` heuristic fallback, `stability=2` & cooldown gating, `BoundarySequenceBuffer` arbitration and boundary segmentation (`pause_boundary`, `resting_boundary`, `hand_disappeared`), deterministic dynamic NLP rules, `/api/status` & REST/WS dynamic integration & `/api/sequence/clear` & OPT-01 feature-extraction count, bilingual `VideoProcessor(language="ISL")`, and Node execution checks for `UnmuteApp` trails & `openInspectorModal()`.

---

## 2. Verification Scope & Known Limitations
- **Synthetic Dynamic Checkpoint Domain Note**: Per Track A handover (`reports/track_a_handover.md`), `asl_dynamic_lstm.pt` and `isl_dynamic_lstm.pt` were trained on synthetic kinematic landmark sequences with signer invariance benchmarks. End-to-end REST dynamic inference tests validate both real checkpoint loading (`DynamicModelLoader`) and full HTTP -> `DynamicRecognizer` -> `BoundarySequenceBuffer` -> `SentenceProcessor` state transitions (using a deterministic `predict_window` mock over synthetic 2D hand landmarks alongside real-checkpoint window inference tests). Live real-camera dynamic generalization should be evaluated before production release by fine-tuning Track A weights on recorded webcam sequences without altering the Track B `DynamicRecognizer` runtime interface.
- **Verification**: Executed via `node --check static/app.js` and full `pytest tests/ -v` across the integrated test suite after all final edits.
