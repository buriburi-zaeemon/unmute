# UNMUTE — Contributor 2 Track B Dynamic Recognition & Temporal Tracker Audit

**Author:** Contributor 3 (`AnanyaRana2312` — Track B Co-Owner, 50% Share)  
**Target Branch:** `contributor-2-dynamic-nlp`  
**Covered Deliverables:** Track B Weeks `1.1`, `1.2`, Week `3.1`–`3.2`, and Required Deliverable **`#1`**  
**Audited Module:** `sign_engine/temporal_tracker.py` (paired with `sign_engine/asl_classifier.py`, `sign_engine/video_processor.py`, `backend/main.py`, and Track A `ml/dynamic/`)

---

## 1. Executive Summary

Prior to Track B hardening, `sign_engine/temporal_tracker.py` operated solely as a heuristic single-hand trajectory scanner inside a 36-frame `collections.deque` sliding window. While functional as a lightweight fallback for isolated ASL motion cues, the pre-hardened implementation lacked velocity-based static/dynamic gating, static-pose collision guards against `ASLClassifier`'s hierarchical finger states, numeric/shape input validation, `t = 0.0` cooldown initialization safety, and dual-hand (`228`-dim ISL) frame awareness.

This audit fulfills Contributor 2 Responsibilities **§5 (Existing Temporal Tracker Audit)** and Week 1 Sub-tasks **`1.1` & `1.2`**, documenting the existing architecture, collision failure modes, dual-language vocabulary contract, and the incremental Track B migration path toward `DynamicSignLSTM`.

---

## 2. Current Implementation & Sliding-Window Mechanics (`temporal_tracker.py`)

### 2.1 Rolling Buffer & `FrameState` Representation
- **Buffer Container**: `self._history: deque[FrameState] = deque(maxlen=window_size)`.
  - Default `window_size = 36` (`backend/main.py` initializes `window_size=36, cooldown_seconds=0.8` per session; `sign_engine/video_processor.py` initializes `window_size=20`).
- **Captured Per-Frame Signals (`FrameState`)**:
  - `timestamp` (`float`)
  - 3D landmarks: `wrist_pos` (`[0]`), `index_tip_pos` (`[8]`), `middle_tip_pos` (`[12]`), `pinky_tip_pos` (`[20]`)
  - `palm_scale = ||pts[0] - pts[9]||`
  - `finger_extensions` (`[thumb, index, middle, ring, pinky]` normalized scores in `[0..1]`)
  - Inter-digit distances: `thumb_index_dist`, `thumb_middle_dist`
- **Minimum Burn-In**: Evaluates detectors once `len(self._history) >= 6` (with per-detector minimums of `8` or `12` frames).

### 2.2 Supported Dynamic Signs & Heuristic Priority Order
`TemporalGestureTracker.update(...)` evaluates 7 ASL dynamic classes in fixed priority order:

| Priority | Class | Signal Geometry & Pre-Hardened Heuristic Logic | Overlap Risk with Static `ASLClassifier` |
| :---: | :--- | :--- | :--- |
| 1 | `THANK YOU` | Extended ring/pinky (`>= 0.48`), `avg_ext >= 0.55`, chin/face origin (`y_start < 0.50`), downward `dy >= 0.08` or scale growth `>= 0.18` | `5`, `STOP`, `B`, `4`, `F`/`OKAY` |
| 2 | `HELLO` | Open fingers (`avg_ext >= 0.50`), horizontal wrist reversals (`sign_changes >= 1` & `x_span > 0.06`, or `>= 2` & `> 0.04`) | `STOP`, `5`, `B` slowly drifting horizontally |
| 3 | `YES` | Closed fingers (`avg_ext <= 0.42`), vertical wrist reversals (`y_span > 0.05` or `>= 2` & `> 0.035`) | `A`, `S`, `E`, `T`, `M`, `N`, `THUMBS UP`, `THUMBS DOWN` |
| 4 | `NO` | Mean `thumb_index_dist` drops from `> 0.28` in first half to `< 0.20` in second half (`delta > 0.08`) | `F`, `OKAY`, `O`, `D` transitioning from open hand |
| 5 | `PLEASE` | `len >= 12`, `avg_ext >= 0.50`, bounding-box aspect ratio `0.35 < x_span / y_span < 2.8`, both spans `> 0.04` | Slight circular sway while holding `STOP`/`B`/`5` |
| 6 | `J` | Pinky extended (`[4] >= 0.55`), index curled (`[1] <= 0.45`), pinky tip spans `y > 0.06` & `x > 0.04` | Static `I` shifting near frame edge or `Y` |
| 7 | `Z` | Index extended (`[1] >= 0.55`), middle curled (`[2] <= 0.45`), index tip reversals & `x_span > 0.06` | Static `1`, `D`, `L`, `X` shifting laterally |

In addition, `get_dynamic_likelihoods()` supplies continuous partial scores (`<= 0.82`) for `THANK YOU` and `HELLO` merged by `ASLClassifier.classify_hand()` (`sign_engine/asl_classifier.py:427-436`).

---

## 3. Audit Findings: Defects & Collision Risks Identified

1. **Cooldown `t = 0.0` Initial State Bug**:
   - `_is_available()` defaulted unseen timestamps to `0.0`: `now - self._last_detected_time.get(gesture, 0.0) > self.cooldown_seconds`. When offline video streams or deterministic tests begin at `timestamp = 0.0` with non-zero cooldown (e.g. `0.8s`), the first dynamic gesture in the first `0.8s` is silently suppressed even though it was never detected previously.
2. **Absence of Velocity Gating During Static Pose Holding / Fingerspelling**:
   - `_detect_waving()`, `_detect_nodding_fist()`, and `_detect_circular_motion()` checked spatial span (`max - min`) without measuring movement speed (`||Δp|| / Δt`) or sustained directionality. Slow postural drift of static `STOP`/`5`/`B` (`v ~ 0.03/s`) over 1.2s crosses `x_span > 0.04`, hijacking static recognition.
   - Similarly, `_detect_j_curve()` and `_detect_z_stroke()` did not check active fingertip speed or downward direction (`pinky_tip` moving downward for `J`) nor enforce curled adjacent digits cleanly (`Y` / `L` fingerspelling collisions).
3. **Static Fist Collisions (`YES` vs `THUMBS UP` / `A` / `S` / `E` / `T`)**:
   - `_detect_nodding_fist()` only inspected `finger_extensions[1:]` (index..pinky) while ignoring `finger_extensions[0]` (thumb). Holding `THUMBS UP` (`thumb_ext > 0.7`) and adjusting hand height could trigger `YES`.
4. **`NO` False Trigger on Wide-Open Transitions**:
   - `_detect_snapping_no()` did not verify closing direction on the most recent frame (`thumb_index_dist` decreased relative to opening half) or exclude wide-open static poses (`avg_ext >= 0.65`).
5. **Lack of Input Validation**:
   - Passing malformed landmark lists (`len != 21` or non-finite floats) caused raw NumPy indexing/NaN propagation rather than structured validation.
6. **Single-Hand Only (`109`-dim ASL Scope)**:
   - `update()` did not accept optional `secondary_landmarks` or `language`, preventing Track B dual-hand (`228`-dim ISL) buffering for `HELP` and `WATER`.

---

## 4. Reusable Components vs. Modules to Replace / Harden

| Component | Reuse vs. Replace Decision | Rationale |
| :--- | :--- | :--- |
| `collections.deque(maxlen=window_size)` (`window_size=36`) | **Retain** for heuristic fallback & velocity telemetry | Bounded $O(1)$ per-frame memory; works seamlessly alongside fixed `T=30` Track A LSTM window |
| `clear()` hook on hand disappearance | **Retain & Extend** | Reset both `_history` and cooldown state cleanly when hand leaves camera FOV |
| Per-gesture & cross-gesture cooldowns | **Fix & Retain** | Fix `None` initial state for `t = 0.0`; add inter-gesture refractory gap |
| Raw spatial-span heuristics | **Harden (Sub-task 1B)** | Gate by movement velocity (`min_wrist_velocity`), fingertip speed (`J`/`Z`), and `ASLClassifier` finger-extension hierarchy guards |
| Heuristic `THANK YOU`/`HELLO`/etc. as sole dynamic recognizer | **Supplement with Track A LSTM (Week 6 Track B)** | Keep `TemporalGestureTracker` permanently available as zero-checkpoint fallback when `DynamicSignLSTM` is disabled, unloaded, or warming up |

---

## 5. Controlled Dynamic Vocabulary Alignment (ASL & ISL)

Aligned strictly with Track A (`ml/dynamic/sequence_preparation.py`, `ml/data/labels.py`) and `nlp/`:
- **ASL (`7` classes, `109`-dim unimanual)**: `HELLO`, `THANK YOU`, `YES`, `NO`, `PLEASE`, `J`, `Z`
- **ISL (`7` classes, `228`-dim bimanual)**: `HELLO`, `THANK YOU`, `YES`, `NO`, `PLEASE`, `HELP`, `WATER`
- **NLP Sync Action Identified**: `nlp/token_normalizer.py` currently includes `HELLO`, `THANK YOU`, `YES`, `NO`, `PLEASE`, `HELP`, `J`, `Z`, and must add `"WATER"` to `ISL_LEXICON` / `ASL_LEXICON` in Deliverable `#15`.

---

## 6. Track B Integration Roadmap (`contributor-2-dynamic-nlp`)

1. **Immediate Hardening (`sign_engine/temporal_tracker.py` — Sub-task 1B)**: Add input validation, `t=0` cooldown fix, wrist/fingertip velocity computation, static-pose collision guards (`STOP`/`B`/`5`/`THUMBS UP`/`I`/`1`/`F`), resting-pose velocity helpers (`is_resting_pose`, `get_wrist_velocity_stats`), and optional secondary-hand metadata on `FrameState`.
2. **Runtime Dynamic Inference (`sign_engine/dynamic_recognizer.py` — Sub-task 1C)**: Maintain thread-safe rolling `(30, 109)` ASL and `(30, 228)` ISL `FeatureEngineer` buffers per session, load Track A checkpoints (`models/asl_dynamic_lstm.pt`, `models/isl_dynamic_lstm.pt`), apply confidence thresholding (`tau >= 0.65`) + consecutive stability, and co-exist cleanly with `TemporalGestureTracker` fallback.
3. **Boundary Sequence Buffer (`sign_engine/sequence_buffer.py` — Sub-task 1D)**: Bridge kinetic velocity rest states + hand disappearance boundaries into `nlp/sequence_buffer.py` alongside compound gloss support.
4. **Backend & 5-Finger Trajectory UI (`backend/main.py`, `static/app.js` — Sub-task 1E)**: Expose dynamic predictions & `sequence_tokens`, render 5-finger historical fingertip trails (`#ff9f1c`, `#00f0ff`, `#20bf6b`, `#9b5de5`, `#f72585`), and verify end-to-end in `tests/test_dynamic_integration.py`.
