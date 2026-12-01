# UNMUTE — Deep Blackbox, Whitebox, Bug-Hunt & Optimization Analysis Report

**Analysis Scope:** Entire active repository (`backend/`, `sign_engine/`, `ml/`, `ml/dynamic/`, `nlp/`, `static/`, `run.py`, `stop.py`, `architecture.puml`, `requirements.txt`)  
**Track B Boundary Status:** Contributor 3's Track B dynamic integration deliverables on `contributor-2-dynamic-nlp` were intentionally left empty/untouched.  

---

## 1. Bugs Found & Resolved (`BUG-01` – `BUG-08`)

| ID | Component & Location | Observed Failure / Fragility Before Fix | Fix Applied |
| :--- | :--- | :--- | :--- |
| **BUG-01** | `backend/main.py` (`predict_frame`) | Malformed non-base64 input (`"!!!not-base64!!!"`) raised `binascii.Error` and returned **HTTP `500`** | Enforced `base64.b64decode(raw_b64, validate=True)` catching `(binascii.Error, ValueError)` and returning **HTTP `400`** |
| **BUG-02** | `backend/main.py` (`save_custom_gesture`), `sign_engine/feature_engineering.py` | Sending `<21` landmarks or non-finite values raised uncaught `IndexError` (**HTTP `500`**) | Added strict `21 x 3` finite coordinate validation in `FeatureEngineer.extract_features()` (`ValueError`) and `save_custom_gesture()` (**HTTP `400`**) |
| **BUG-03** | `sign_engine/asl_classifier.py` (`classify_landmarks`) | Degenerate all-zero landmarks `[(0, 0, 0)] * 21` fell back to `palm_size=1.0`, matching `"O"` at **`0.96`** confidence | Added degenerate-palm guard (`palm_size < 1e-5` or non-finite $\to$ `"UNKNOWN"`, `0.0`, `[]`) |
| **BUG-04** | `sign_engine/video_processor.py` (`SubtitleSegment._format_timestamp`) | Negative input (`-0.5s`) emitted invalid timestamp `"-1:59:59,-500"` | Clamped seconds `>= 0.0` with integer-millisecond conversion eliminating negative & fractional rollover artifacts |
| **BUG-05** | `static/app.js` (`FALLBACK_SIGN_GUIDE`) | `"THUMBS DOWN"` existed in `ASL_DICTIONARY_DATA` (`47`) and `getCanonicalLandmarks()` (`47`), but was missing from `FALLBACK_SIGN_GUIDE` (`46`) | Added anatomical `"THUMBS DOWN"` entry restoring **47 / 47 (100%) 3-way parity** |
| **BUG-06** | `ml/evaluation/robustness_test.py` | `evaluate_noise_robustness` used a mutable list default `sigmas=[0.0, ...]` | Changed signature to `sigmas: Optional[Sequence[float]] = None` |
| **BUG-07** | `backend/main.py` (`video_jobs`) | Concurrent background thread updates and route reads mutated `video_jobs` unlocked | Added `video_jobs_lock = threading.Lock()` around all registry accesses |
| **BUG-08** | `nlp/token_normalizer.py` (`SYNONYM_MAP`) | `"LIKE": "THUMBS UP"` rewrote the verb `"LIKE"` before `ASLGrammarEngine` could reach `VERB_CONJUGATIONS["LIKE"]`, turning `["I", "LIKE", "YESTERDAY"]` into `"I thumbs up yesterday."` | Removed `"LIKE"` verb collision from `SYNONYM_MAP` (preserving `"THUMB UP": "THUMBS UP"`), restoring `"I liked yesterday."` |

---

## 2. Performance Optimizations & Measured CPU Micro-Benchmarks

### Applied Optimizations
- **OPT-01 (`precomputed_features` Fast Path)**: Eliminated 2× redundant per-frame `FeatureEngineer.extract_features()` execution across `backend/main.py::_infer_frame_sign()` and `sign_engine/video_processor.py::process_video()`. Verified via call-count spy inside `tests/test_deep_blackbox_whitebox.py` (`extract_features` called **1 time**, not 2, per frame).
- **OPT-02 (`@torch.inference_mode()`)**: Switched `StaticSignPredictor.predict` and `predict_proba` from `@torch.no_grad()` to `@torch.inference_mode()` to avoid autograd version tracking overhead.

### Measured CPU Latency (`500`–`1000` Iterations)
| Operation | Baseline / Reference | Post-Optimization |
| :--- | :---: | :---: |
| `ASLClassifier.classify_hand` (recomputing features vs **OPT-01 precomputed**) | `0.4226 ms/call` | **`0.1259 ms/call` (`~3.36×` faster)** |
| `FeatureEngineer.extract_features` (1-hand `109`-dim) | `0.3660–0.5097 ms/call` | `0.5097 ms/call` *(run once per frame now)* |
| `FeatureEngineer.extract_dual_features` (2-hand `228`-dim) | `0.5345–0.5766 ms/call` | `0.5766 ms/call` |
| `StaticSignPredictor.predict` (`ASL 109`, `@torch.inference_mode`) | `0.3515 ms/call` | **`0.3471 ms/call`** |
| `StaticSignPredictor.predict` (`ISL 228`, `@torch.inference_mode`) | `0.3117 ms/call` | **`0.2764 ms/call`** |
| `SentenceProcessor.process_tokens` (`4` tokens) | `0.0089 ms/call` | **`0.0088 ms/call`** |

---

## 3. Automated Deep Test Coverage (`tests/test_deep_blackbox_whitebox.py`)
All 8 exhaustive test suites verify:
- **Whitebox Geometry & Classifier**: 3D quadrant translation invariance, `0.04`–`0.42` isotropic scale invariance, `0°..315°` Z-rotation invariance, `228`-dim dual-hand/zero-pad fallback, `<21` & `NaN`/`Inf` rejections, degenerate zero-hand `"UNKNOWN"` rejection, `precomputed_features` parity, stability hysteresis (`N=3`), negative/hour SRT/VTT timestamps, and isolated `GestureTrainer` disk reload.
- **Whitebox Static & Dynamic ML**: Full `.npz` label continuity `[0..40]` / `[0..43]`, gradient finiteness across all `StaticASL_MLP` / `StaticISL_MLP` parameters, `StaticSignPredictor` edge bounds (`top_k=0/999`, `threshold=0.0/1.0`, `NaN`), `TemporalHysteresisSmoother` Schmitt bounds & missing-hand grace cleanup, and `ml/dynamic/` validation guards.
- **Whitebox NLP**: Exhaustive check of all `SYNONYM_MAP`, `PHRASE_MAP`, `QUESTION_WORDS`, `VERB_CONJUGATIONS` (`past`/`future`), ISL SOV reordering, and FIFO `max_buffer_size` trimming.
- **Blackbox API, WS, Concurrency & Structural Parity**: Malformed base64 (`400`), short custom landmarks (`400`), mocked 1-hand ASL (`hybrid`/`mlp`/`heuristic`) and 2-hand/1-hand ISL inference, `session_trackers`/`session_smoothers` 300s TTL eviction, multi-threaded video uploads, malformed JSON + corrupted binary WebSocket resilience, `47/47` 3-way dictionary parity, CSS brace balance, and PlantUML component/arrow completeness.

