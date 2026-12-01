# UNMUTE — Contributor 1 Final Handover Report

**Contributor:** Pranav Akshit (Contributor 1 — ML Foundation & Static Recognition)  
**Branch:** `contributor-1-ml-foundation` (merged into `main`)  
**Scope:** American Sign Language (ASL) & Indian Sign Language (ISL) ML Foundation, Static MLPs, Person-Invariant Classifier Engine, Inference Wrapper & FastAPI Dual-Language Integration

---

## 1. What Was Implemented (ASL & ISL)
1. **Reproducible Python & PyTorch Environment**:
   - Configured `.venv` on Python `3.11.9` with PyTorch (`2.14.0+cpu`), `fastapi>=0.115.0`, `pydantic>=2.0.0`, `mediapipe>=0.10.0`, `opencv-python>=4.10.0`, `scikit-learn>=1.4.0`, and `joblib>=1.3.0` tracked in `requirements.txt` and bootstrapped via `setup_env.bat` / `setup_env.ps1`.
2. **Legacy Random Forest Audit (`ml/legacy_rf_audit.py`)**:
   - Verified `models/asl_rf_model.joblib` (18.27 MB, 100 trees, 36 classes, 109 features) matches `FeatureEngineer` feature dimensionality, while documenting missing training provenance and retaining it solely as a comparative baseline.
3. **Dataset Strategy & Authoritative Label Contracts (`ml/dataset_recommendation.md`, `ml/data/labels.py`)**:
   - Specified `ASL` static vocabulary (**41 classes**: 24 letters `A–Y` excluding dynamic `J`/`Z`, numerals `0–9`, 6 static phrases, `SPACE`) and `ISL` ISLRTC-aligned vocabulary (**44 classes**: 26 letters `A–Z`, numerals `0–9`, 7 static phrases including `NAMASTE`, `SPACE`).
   - Reserved dynamic tokens (`ASL`: `HELLO`, `THANK YOU`, `YES`, `NO`, `PLEASE`, `J`, `Z`; `ISL`: adds `HELP`, `WATER`).
4. **Dual-Hand Feature Engineering & Data Pipeline (`sign_engine/feature_engineering.py`, `ml/data/prepare_dataset.py`, `ml/data/dataset.py`, `ml/data/augmentations.py`)**:
   - Implemented `DualHandFeatures` / `extract_dual_features()` producing **109-dim** single-hand ASL vectors and **228-dim** bimanual ISL vectors (`109 Primary + 109 Secondary + 10 Inter-hand spatial/contact metrics`), with zero-padded single-hand fallback.
   - Enforced zero-leakage stratified **70% / 15% / 15%** train/val/test splits exported as compressed `.npz` archives and JSON manifests (`data/`), plus PyTorch `StaticSignDataset`, `get_dataloaders()` (with trailing singleton BatchNorm guard `drop_last`), `compute_class_weights()`, and on-the-fly training augmentations.
5. **Person-Invariant Heuristic Classifier & 3D WebGL Guide (`sign_engine/asl_classifier.py`, `static/app.js`)**:
   - Overhauled `ASLClassifier` into a hierarchical finger-extension decision tree using self-phalange bone-chain normalization (`proj_tip / bone_chain`, `phalanx_align`), fixing scale-invariance across small/child (`0.65x`), broad, slender, and standard proportions.
   - Deployed Three.js r128 WebGL volumetric 3D hand visualizer with `OrbitControls`, camera presets, 5-finger color system, canonical poses, keyframed dynamic animations, and dedicated port `8505` (`run.py`, `stop.py`).
6. **PyTorch Static MLPs & Evaluation Suite (`ml/models/static_mlp.py`, `ml/training/train_static.py`, `ml/evaluation/`)**:
   - Implemented `StaticASL_MLP` (109 $\to$ 256 $\to$ 256 Residual $\to$ 128 $\to$ 41, `133,417` params) and `StaticISL_MLP` (228 $\to$ 512 $\to$ 512 Residual $\to$ 256 $\to$ 44, `525,100` params) with `AdamW`, `ReduceLROnPlateau`, early stopping, confusion matrix generation, noise robustness testing, and RF baseline comparison.
7. **Decoupled Runtime Inference & FastAPI Dual Routing (`ml/inference/`, `backend/main.py`)**:
   - Built `StaticSignPredictor` (auto `CPU`/`CUDA` device resolution, strict 109/228 validation, ISL 1-hand zero-pad fallback flag `is_fallback`, $\tau = 0.65$ `"UNKNOWN"` rejection, and `to_token_dict()` mapping `"static_phrase" -> "phrase"` for `nlp.token_schema.Token`).
   - Added `TemporalHysteresisSmoother` (`enter=0.65`, `exit=0.50`, `min_consecutive_frames=2`, `missing_grace_frames=3`) and wired `"language": "ASL" | "ISL"`, `"recognition_mode": "hybrid" | "mlp" | "heuristic"`, `dual_extractor`, and `ml_models_loaded` status into `/api/status`, `/api/predict-frame`, and `/ws/live-stream`.

---

## 2. What Was Tested Across Both Languages
All automated suites run via `.venv\Scripts\pytest.exe tests/ -v`:
- `tests/test_ml_data.py` (**11 tests**): ASL (41) and ISL (44) label mappings, dynamic reservations, 109-dim / 228-dim / 1-hand fallback shapes, zero-leakage 70/15/15 splits, `DataLoader` batches.
- `tests/test_static_mlp.py` (**7 tests**): MLP forward shapes, `predict_proba` sums, checkpoint save/load roundtrips, gradient updates.
- `tests/test_evaluation.py` (**7 tests**): Classification metric calculations, confusion matrix rendering, synthetic evaluation, `asl_evaluation_report.json` & `isl_evaluation_report.json` schema validation.
- `tests/test_robustness.py` (**9 tests**): Augmentations, smoothed class weights, Gaussian noise resilience, ISL single-hand fallback degradation, `model_comparison_report.json` schema.
- `tests/test_inference.py` (**7 tests**): Factory loaders, missing-checkpoint error handling, 109/228 validation errors, NaN/Inf rejection, ISL fallback, $\tau=0.65$ `"UNKNOWN"` rejection, landmark prediction & `nlp.token_schema.Token` roundtrip.
- `tests/test_integration_e2e.py` (**6 tests**): Live-vs-training feature parity, CPU latency $\le 10\text{ ms}$, diverse synthetic hand geometry invariance, `TemporalHysteresisSmoother` flicker & missing-hand grace handling, FastAPI `/api/status`, `/api/predict-frame`, and `/ws/live-stream` ASL/ISL routing.
- `tests/test_sign_engine.py` (**17 tests**), `tests/test_backend.py` (**4 tests**), and Contributor 3's `tests/test_nlp_week2.py` + `tests/test_nlp_week3.py` (**21 tests**).

---

## 3. Actual Observed Evaluation & Benchmark Results
All numbers below come directly from executed evaluation outputs (zero estimated or synthetic-inflation claims):

| Evaluation / Metric | ASL (`StaticASL_MLP`) | ISL (`StaticISL_MLP`) | Source Artifact |
| :--- | :--- | :--- | :--- |
| **Test Split Samples / Classes** | 308 samples / 41 classes | 330 samples / 44 classes | `reports/asl_evaluation_report.json`, `reports/isl_evaluation_report.json` |
| **Overall Accuracy (Benchmark `.npz`)** | **1.62%** (0.0162) | **5.15%** (0.0515) | Same (trained on random Gaussian placeholder data) |
| **Macro F1 / Weighted F1** | **0.0112** / **0.0113** | **0.0248** / **0.0245** | Same |
| **Legacy RF Comparison (ASL)** | Acc `1.95%`, Macro F1 `0.0010`, `0.037 ms/sample`, `18.27 MB` | — | `reports/model_comparison_report.json` |
| **PyTorch MLP Direct Tensor Latency** | `0.003 ms/sample` (`133,417` params) | — | `reports/model_comparison_report.json` |
| **ISL 1-Hand Fallback Retention** | — | **47.06%** relative accuracy retention (0.0515 $\to$ 0.0242) | `reports/model_comparison_report.json` |
| **Live-vs-Training Parity (`max_abs_diff`)** | `0.0` (25 samples) | `0.0` dual & fallback (25 samples) | `reports/week7_integration_benchmark.json` |
| **End-to-End CPU Latency (Landmarks + MLP)** | Mean **0.8276 ms**, P95 **1.2923 ms** (`~1,208 FPS`) | Dual Mean **1.4351 ms** (P95 **2.1427 ms**); Fallback Mean **0.7366 ms** | `reports/week7_integration_benchmark.json` |
| **Canonical Synthetic Proportion Accuracy (`ASLClassifier`)** | **1.00** (20/20 across Standard, Slender, Broad, Child `0.65x`) | — | `reports/week7_integration_benchmark.json` |

---

## 4. Datasets Used
- **Planned Real-World Image Datasets (Documented in `ml/dataset_recommendation.md`, Not Bundled in Repo)**:
  - **ASL**: Kaggle *ASL Alphabet Dataset* (87,000 RGB images, CC0).
  - **ISL**: ISLRTC-aligned *Indian Sign Language Dataset* (36,000 RGB images, 36 classes).
- **Local Preprocessed Benchmark Archives (`data/*.npz`)**:
  - Generated reproducibly by `ml/data/prepare_dataset.py` (`generate_benchmark_dataset`) using synthetic Gaussian perturbations around a base landmark configuration (`50 samples/class`: ASL `2,050` total samples $\to$ `1,435 / 307 / 308`; ISL `2,200` total samples $\to$ `1,540 / 330 / 330`).
  - Because `generate_benchmark_dataset()` samples all classes from the same base distribution (`N(0, 0.05)`), test accuracy sits near random chance (`1/41 ≈ 2.4%`), proving pipeline mechanics rather than real webcam visual generalization.

---

## 5. Train / Validation / Test Methodology
- Stratified sample-level partitioning via `partition_zero_leakage_splits()` in `ml/data/prepare_dataset.py`: **70% Train / 15% Validation / 15% Test** (`random_state=42`).
- On-the-fly augmentations (`GaussianLandmarkJitter`, `FeatureScalePerturbation`, `FeatureChannelDropout`) applied strictly to `train` DataLoader only.
- Training loop uses smoothed inverse-frequency class weights (`CrossEntropyLoss`), `AdamW` optimizer (`lr=1e-3`, `weight_decay=1e-4`), `ReduceLROnPlateau`, and early stopping (`patience=7`), checkpointing best validation loss weights without touching the held-out test set.

---

## 6. Final MLP Architectures
- **`StaticASL_MLP`** (`ml/models/static_mlp.py`): `109` $\to$ `Linear(256)+BN+ReLU+Dropout(0.3)` $\to$ `ResidualBlock(256)` $\to$ `Linear(128)+BN+ReLU+Dropout(0.2)` $\to$ `Linear(41)` (`133,417` parameters).
- **`StaticISL_MLP`** (`ml/models/static_mlp.py`): `228` $\to$ `Linear(512)+BN+ReLU+Dropout(0.3)` $\to$ `ResidualBlock(512)` $\to$ `Linear(256)+BN+ReLU+Dropout(0.2)` $\to$ `Linear(44)` (`525,100` parameters).

---

## 7. Final Model Checkpoint Locations
- `models/asl_static_mlp.pt` (+ training curve metadata `models/asl_training_history.json`)
- `models/isl_static_mlp.pt` (+ training curve metadata `models/isl_training_history.json`)
- Legacy Baseline: `models/asl_rf_model.joblib`
- MediaPipe Assets: `models/hand_landmarker.task`, `models/gesture_recognizer.task`

---

## 8. Label Mapping Locations
- Authoritative definitions and lookups (`ASL_CLASSES`, `ISL_CLASSES`, `label_to_id`, `id_to_label`, `get_classes`, `get_sign_type`, `is_bimanual_sign`, `is_dynamic_token`): [`ml/data/labels.py`](../ml/data/labels.py).
- Persisted split manifests: [`data/asl_manifest.json`](../data/asl_manifest.json) and [`data/isl_manifest.json`](../data/isl_manifest.json).

---

## 9. Exact Files Created or Modified by Contributor 1
- **Core Recognition & Features**: `sign_engine/asl_classifier.py`, `sign_engine/feature_engineering.py`, `sign_engine/temporal_tracker.py`
- **ML Data & Models**: `ml/data/__init__.py`, `ml/data/labels.py`, `ml/data/prepare_dataset.py`, `ml/data/dataset.py`, `ml/data/augmentations.py`, `ml/models/__init__.py`, `ml/models/static_mlp.py`, `ml/training/__init__.py`, `ml/training/train_static.py`, `ml/legacy_rf_audit.py`, `ml/dataset_recommendation.md`
- **Inference & Integration Contract**: `ml/inference/__init__.py`, `ml/inference/static_predictor.py`, `ml/inference/example_usage.py`, `ml/inference/CONTRACT.md`
- **Evaluation & Reports**: `ml/evaluation/__init__.py`, `ml/evaluation/evaluate_static.py`, `ml/evaluation/robustness_test.py`, `ml/evaluation/integration_benchmark.py`, `reports/*`
- **Backend, Frontend 3D & Config**: `backend/main.py`, `static/app.js`, `static/styles.css`, `static/index.html`, `static/three.min.js`, `static/OrbitControls.js`, `run.py`, `stop.py`, `requirements.txt`
- **Tests & Docs**: `tests/test_ml_data.py`, `tests/test_static_mlp.py`, `tests/test_evaluation.py`, `tests/test_robustness.py`, `tests/test_inference.py`, `tests/test_integration_e2e.py`, `tests/test_sign_engine.py`, `architecture.puml`, `README.md`, `agent/docs/UNMUTE Contributor 1 — ML Foundation and Static Recognition.md`

---

## 10. Backend Integration Instructions (Both Language Modes)
- Full JSON contract: [`ml/inference/CONTRACT.md`](../ml/inference/CONTRACT.md).
- **HTTP `POST /api/predict-frame`**: Pass `"language": "ASL" | "ISL"` and `"recognition_mode": "hybrid" | "mlp" | "heuristic"`.
  - Default `"hybrid"` on `"ASL"` keeps `ASLClassifier` as primary `predicted_sign` and returns neural predictions under `"ml_prediction"`.
  - `"language": "ISL"` uses `dual_extractor = LandmarkExtractor(max_num_hands=2)`, runs `StaticISL_MLP` on 228-dim features, sets `is_fallback=True` on single-hand fallback, and stabilizes via `TemporalHysteresisSmoother`.
- **WebSocket `WS /ws/live-stream`**: Send text JSON `{"type": "config", "language": "ISL", "recognition_mode": "hybrid"}` to switch languages mid-stream cleanly (`config_ack` response returned).
- **Contributor 3 `Token` Construction**: Call `Token.from_dict(ml_prediction_or_result.to_token_dict())` (or read `token_sign_type` so `"static_phrase"` maps safely to `"phrase"`).

---

## 11. Known Limitations
1. Saved `.pt` weights reflect the local synthetic benchmark dataset (`1.62%` ASL, `5.15%` ISL accuracy) rather than trained Kaggle ASL Alphabet / ISLRTC weights.
2. Live `ASLClassifier` heuristic covers ASL static/dynamic signs; `ISL` relies on `StaticISL_MLP` (which requires real bimanual dataset retraining for live webcam accuracy).
3. Diverse-geometry invariance tests validate synthetic canonical landmark proportions rather than real multi-signer webcam trials under varied skin tones and extreme camera lighting.
4. No dynamic PyTorch LSTM (`ml/dynamic/`) exists yet — dynamic signs still rely on `TemporalGestureTracker`.

---

## 12. Remaining Work (Team / Future Scope)
- **Dataset Ingestion & Retraining**: Extract landmarks from Kaggle *ASL Alphabet* and ISLRTC *ISL* image corpora into `data/asl_*.npz` and `data/isl_*.npz`, then re-run `ml/training/train_static.py` (`--use-residual --augment --weighted-loss`) and `evaluate_static.py`. Once validation accuracy meets deployment thresholds, switch backend default `recognition_mode` from `"hybrid"` to `"mlp"` / ensemble.
- **Contributor 2 Scope**: Implement dynamic PyTorch sequence LSTM (`HELLO`, `THANK YOU`, `YES`, `NO`, `PLEASE`, `J`, `Z`, `HELP`, `WATER`) replacing rule-based heuristics in `temporal_tracker.py`.
- **Contributor 3 Frontend Language Toggle**: Expose an interactive `ASL | ISL` selector button in `static/index.html` / `static/app.js` wired to the backend `language` parameter implemented in Week 7.

---

## 13. Honest Summary: Implemented vs Planned
- **Implemented & Verified**: Complete feature engineering (109-dim ASL & 228-dim ISL), zero-leakage `.npz` pipeline, PyTorch `StaticASL_MLP`/`StaticISL_MLP` training/eval/robustness scripts, decoupled `StaticSignPredictor`, `TemporalHysteresisSmoother`, dual-language FastAPI backend routing (`hybrid`/`mlp`/`heuristic`), Three.js 3D hand visualizer, person-invariant rule-based ASL engine, and full automated `pytest` coverage (**89/89 passing** prior to Week 8 doc commits).
- **Planned / Future Work**: Retraining `.pt` checkpoints on real Kaggle ASL + ISLRTC datasets and human multi-signer webcam benchmark collection.
