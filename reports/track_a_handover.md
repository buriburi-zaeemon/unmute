# UNMUTE — Contributor 2 Track A (50% Share) Handover & Implementation Report

**Assigned Owner (Track A — 50% / 20 of 40 Units):** Pranav Akshit (Contributor 1)  
**Target Branch:** `contributor-2-dynamic-nlp`  
**Co-Owner Reservation (Track B — 50% / 20 of 40 Units):** Left strictly untouched for Contributor 3 (`AnanyaRana2312`)  
**Covered Sub-Tasks & Deliverables:** Weeks `1.3–1.5`, `2.1–2.5`, `3.3–3.4`, `4.1–4.4`, `5.1–5.4`, `W3 Self-Phalange Dynamic Normalization`, `W7–8 Signer-Invariance Dynamic Benchmark`; Deliverables **`#2` – `#11`**.

---

## 1. Dynamic Vocabulary & Temporal Representation (`#2`, `#3`)

- **Fixed Sequence Length:** $T = 30$ frames per dynamic window (`resample_or_pad_sequence` linearly interpolates short/long detections cleanly and zero-pads empty sequences).
- **Self-Phalange Invariant Frame Vectors (`W3` Mandate):** Every frame uses `FeatureEngineer.extract_features()` (`109`-dim) for ASL and `FeatureEngineer.extract_dual_features()` (`228`-dim) for ISL without bounding-box pixel rescaling.
- **Canonical Dynamic Vocabularies (`ml/data/labels.py`):**
  - **ASL (`7` classes, `109`-dim):** `['HELLO', 'THANK YOU', 'YES', 'NO', 'PLEASE', 'J', 'Z']`
  - **ISL (`7` classes, `228`-dim):** `['HELLO', 'THANK YOU', 'YES', 'NO', 'PLEASE', 'HELP', 'WATER']`

---

## 2. Dataset Strategy, Provenance & Zero-Leakage Splits (`#4`, `#5`, `#10`)

Implemented in `ml/dynamic/sequence_preparation.py` and `ml/dynamic/prepare_dynamic_dataset.py`:
- **Direct Public WLASL Video Extraction:** Attempted HTTPS fetches from direct `.mp4` links in `WLASL_v0.3.json` into gitignored `data/dynamic_raw/`, extracting real MediaPipe sequences (`detected_frames >= 5`).
- **Actual Recorded Provenance:**
  - `data/asl_dynamic_manifest.json`: **`15`** real WLASL `.mp4` sequences (`HELLO`: 2, `THANK YOU`: 3, `YES`: 3, `NO`: 3, `PLEASE`: 3, `J`: 1, `Z`: 0) + **`336`** multi-profile kinematic trajectories $\to$ `train=245`, `val=55`, `test=51` across `127 / 28 / 28` **disjoint `video_id`s**.
  - `data/isl_dynamic_manifest.json`: **`20`** real WLASL overlapping-gloss `.mp4` sequences (`HELLO`: 2, `THANK YOU`: 3, `YES`: 3, `NO`: 3, `PLEASE`: 3, `HELP`: 3, `WATER`: 3) + **`336`** multi-profile bimanual kinematic trajectories $\to$ `train=252`, `val=55`, `test=49` across `132 / 28 / 28` **disjoint `video_id`s**.
- **Dataset Archives:** `data/asl_dynamic_{train,val,test}.npz` and `data/isl_dynamic_{train,val,test}.npz`.

---

## 3. PyTorch LSTM Architecture & Training (`#6`, `#7`, `#9`)

- **Model Class (`ml/dynamic/dynamic_lstm.py`):** `DynamicSignLSTM`
  - 2-layer bidirectional `nn.LSTM` (`hidden_dim=128`, `dropout=0.3`, `batch_first=True`)
  - Concatenated final forward+backward hidden states (`h_n[-2]`, `h_n[-1]`) and temporal mean-pooling over `T=30` $\to$ `LayerNorm` $\to$ `Dropout(0.3)` $\to$ `Linear(512, 7)`
  - Parameter counts: **ASL (`109`-dim)** = `644,615` params; **ISL (`228`-dim)** = `766,471` params.
- **Training Pipeline (`ml/dynamic/train_dynamic.py`):**
  - Training-only frame noise + slight scale jitter, smoothed inverse-frequency class weights (`compute_class_weights`), `AdamW` (`lr=1.5e-3`), gradient clipping (`max_norm=1.0`), `ReduceLROnPlateau`, and early stopping (`patience=8`).
- **Saved Checkpoints & Histories:**
  - `models/asl_dynamic_lstm.pt` (`best_epoch=40`, `best_val_acc=100.00%`) & `models/asl_dynamic_training_history.json`
  - `models/isl_dynamic_lstm.pt` (`best_epoch=13`, `best_val_acc=100.00%`, `9.96s` training) & `models/isl_dynamic_training_history.json`

---

## 4. Actual Held-Out & Signer-Invariance Evaluation Results (`#8`, `#11`, `W7–8`)

Reuses `compute_classification_metrics()` and `plot_confusion_matrix()` from `ml/evaluation/evaluate_static.py`:

| Metric / Benchmark | ASL `DynamicSignLSTM` (`109`-dim) | ISL `DynamicSignLSTM` (`228`-dim) |
| :--- | :---: | :---: |
| **Test Samples / Unique Videos** | `51` / `28` | `49` / `28` |
| **Held-Out Test Accuracy** | **`100.00%`** (`reports/asl_dynamic_evaluation_report.json`) | **`97.96%`** (`reports/isl_dynamic_evaluation_report.json`) |
| **Macro F1 / Weighted F1** | `100.00%` / `100.00%` | `97.80%` / `97.96%` (`HELLO` recall `85.71%`, `WATER` prec `85.71%`) |
| **4-Profile Cross-Geometry Acc** (`standard`, `slender`, `broad`, `child`, 84 trials/lang) | **`100.00%`** | **`100.00%`** |
| **Single-Sequence CPU Latency** (200 runs, `(1, 30, D)`) | **`1.1539 ms`** (`P95: 1.6477 ms`, `866.6 seq/s`) | **`1.3722 ms`** (`P95: 1.7665 ms`, `728.8 seq/s`) |
| **Confusion Matrix Image** | `reports/asl_dynamic_confusion_matrix.png` | `reports/isl_dynamic_confusion_matrix.png` |

> [!NOTE]
> **Honest Scope Limitation**: Both held-out evaluation splits combine real WLASL clips (`15` ASL / `20` ISL) with `336` multi-profile articulated kinematic trajectories (`Z` has `0` entries in `WLASL_v0.3.json`, and no full raw `AI4Bharat/INCLUDE` `.mp4` archive is local). Live human multi-signer dynamic webcam accuracy remains contingent on Contributor 3's Track B live stream integration and real user validation.

---

## 5. Integration Guide for Contributor 3 (`Track B`)

Contributor 3 can load Track A checkpoints directly inside `sign_engine/dynamic_recognizer.py` using:
```python
from ml.dynamic import DynamicSignLSTM, ASL_FEATURE_DIM, ISL_FEATURE_DIM, get_dynamic_classes

asl_lstm = DynamicSignLSTM.load_checkpoint("models/asl_dynamic_lstm.pt", map_location="cpu")
isl_lstm = DynamicSignLSTM.load_checkpoint("models/isl_dynamic_lstm.pt", map_location="cpu")

# Feed rolling (30, 109) or (30, 228) self-phalange FeatureEngineer buffer:
probs = asl_lstm.predict_proba(window_tensor)  # shape (7,)
classes = get_dynamic_classes("ASL")
```
- Feed `predict_proba` outputs through confidence gating ($\ge 0.65$) and consecutive stability checks alongside `TemporalGestureTracker` fallback.
- Emit NLP `Token(text=label, confidence=conf, language=mode, sign_type="dynamic")` directly into `nlp/sequence_buffer.py`.
