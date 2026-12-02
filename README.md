# 🖐️ Unmute - Real-Time AI Sign Language Translator (ASL + ISL)

A real-time bilingual **American Sign Language (ASL)** and **Indian Sign Language (ISL)** translator powered by **Google MediaPipe**, **PyTorch**, **OpenCV**, **Scikit-learn**, and **FastAPI**, featuring **Live Camera Stream** and **Video File Upload** translation capabilities, with interactive practice challenges, custom gesture training, and subtitle export.

---

## 🌟 Key Features

1. **Dual Sign Language Engines (ASL + ISL)**:
   - 🇺🇸 **American Sign Language (ASL)**: Unimanual 109-dimensional geometric feature pipeline supporting 24 static alphabets (A–Y excl. dynamic J/Z), complete numerals (0–9), static phrases (*I LOVE YOU, OKAY, PEACE, THUMBS UP, THUMBS DOWN, STOP*), and dynamic sequence gestures.
   - 🇮🇳 **Indian Sign Language (ISL)**: Bimanual two-handed 228-dimensional feature pipeline (109 Primary Hand + 109 Secondary Hand + 10 Inter-hand spatial/contact metrics) following **ISLRTC standards** (Ministry of Social Justice & Empowerment, Govt. of India) covering 26 bimanual alphabets (A–Z), single-handed numerals (0–9), cultural static phrases (*NAMASTE, I LOVE YOU, PEACE, OKAY, THUMBS UP, THUMBS DOWN, STOP*), and dynamic gesture sequences.
   - 🔄 **Real-Time Language Switcher**: Toggle seamlessly between ASL and ISL on the live feed and backend dispatch.
2. **Dual Input Translation**:
   - **Live Webcam Translation**: Ultra-low-latency real-time video stream over WebSocket with glowing HUD landmark skeleton overlay, live multimodal subtitle overlay, letter & token-sequence accumulator, sentence composer, and localized Text-To-Speech (`en-US` for ASL / `en-IN` for ISL) with Replay and Clear controls.
   - **Video File Translation**: Upload pre-recorded sign videos (MP4, WebM, MOV, AVI) for automated frame-by-frame analysis, timestamped interactive transcripts, synchronized subtitle playback, and `.srt`/`.vtt`/`.json`/`.txt` export.
3. **Universal Person-Invariant Recognition Engine & Temporal Stabilization**:
   - 📐 **Self-Phalange Bone Ratio Normalization**: Each finger's straightness and extension ratio is computed relative to its own cumulative phalange bone chain ($\text{extension} = \|\mathbf{p}_{\text{TIP}} - \mathbf{p}_{\text{MCP}}\| / \sum \text{phalange segments}$), replacing fragile palm-to-finger assumptions.
   - 🧬 **Directional Phalanx Collinearity**: Vector alignment check ($\mathbf{v}_{\text{prox}} \cdot \mathbf{v}_{\text{dist}} > 0.35$) cleanly disambiguates straight upright fingers (`U`, `V`, `B`, `R`, `L`) from curved arc fingers (`C`, `O`).
   - 🧭 **Orientation-Invariant Hand-Axis Projection**: Evaluates finger extension along the palm's longitudinal anatomical coordinate frame ($\vec{v}_{\text{wrist}\to\text{MCP}}$) combined with rotation-invariant continuous extension scores, eliminating classification dropouts when tilting or leaning the hand toward the camera.
   - 🛡️ **Trajectory-Gated Dynamic Disambiguation**: Restricts dynamic phrase activations (`HELLO`, `THANK YOU`) to deliberate directional hand trajectories ($dy \ge 0.08$), chin-origin constraints ($y_{\text{start}} < 0.50$), and lateral oscillation counts, preventing static signs from being hijacked by minor vertical drift.
   - 🎯 **Fine-Grained Static Disambiguation**: Resolves confusion across visually adjacent sign clusters: `I LOVE YOU` vs `Y`/fist, `V` vs `PEACE`, `U` (pressed together) vs `R` (crossed index-over-middle), and `D` vs `1` (thumb-middle contact loop detection).
   - 🖐️ **Universal Hand Proportion Invariance**: Validated across diverse hand geometries—slender long fingers, broad palms with short fingers, and child hands.
4. **True WebGL 3D Hand Model & Authentic Procedural Animation Engine (Three.js + OrbitControls)**:
   - 🌐 **WebGL Volumetric 3D Hand Mesh**: Powered by Three.js with lit joint spheres, metallic bone cylinders, and a cybernetic translucent palm plate.
   - 🔄 **Three.js OrbitControls (360° Drag & Zoom)**: Smooth mouse/touch drag orbit, scroll-wheel zoom (1.0x–5.5x), and pan with damping (`dampingFactor: 0.08`).
   - 📐 **Camera Preset Views**: Smooth camera transitions to `Front`, `Side`, `Top`, and `3D Orbit` vantage points.
   - 🎭 **Authentic Procedural Dynamic Gestures**: Authentic trajectory engines for dynamic ASL gestures:
     - `HELLO`: Lateral wrist oscillation with open-hand salute wave.
     - `THANK YOU`: Forward-downward sweeping arc originating from the chin.
     - `YES`: Repeated fist nodding pitch oscillation mimicking head nods.
     - `NO`: Rapid double-snap rhythmic pinch of index, middle, and thumb.
     - `PLEASE`: Circular frontal rub cycle over the chest plane.
     - `J` & `Z`: Spatial tip trajectory tracing (pinky hook for `J`, index zigzag for `Z`).
   - 🎬 **Organic Static Formation Transitions**: Real-time cubic/cosine-eased animations showcasing the organic progression from an open neutral hand into the target anatomical posture for all 26 letters (A–Z) and 10 numerals (0–9).
   - 🎨 **High-Contrast 5-Finger Color System**: Distinct neon colors for every finger (Thumb: Gold `#ff9f1c`, Index: Cyan `#00f0ff`, Middle: Emerald `#20bf6b`, Ring: Purple `#9b5de5`, Pinky: Hot Pink `#f72585`, Palm: Ice Silver) across all 3D visualizers and HUD overlays.
   - ⚡ **Ubiquitous Reference Availability**: Embedded across the 3D Inspector Modal, Practice Studio challenge card, and Live Camera Reference Widget.
   - 📚 **Instant Fallback Dictionary Catalog**: Pre-rendered anatomical instructions, memory tips, and color-coded keypoints for all 26 letters, numbers, and phrases so Practice Studio and Inspector never show blank/generic text.
5. **Modern Dual-Theme UI**:
   - Clean, sky-blue **Light Mode** by default, with a complementary **Dark Mode** toggle, persisting via localStorage.
6. **Custom Gesture Recorder & Trainer**:
   - Capture live samples of novel signs directly through the browser and train lightweight custom models in real-time.
7. **Bilingual Visual Dictionary**:
   - Comprehensive searchable reference library of ASL and ISL handshapes, fingerspelling cards, and gesture explanations.

---

## 📐 System Architecture

See [`architecture.puml`](architecture.puml) for the complete PlantUML architecture diagram.

```
Browser Client (Web UI) ───[WebSocket / REST]───> FastAPI Server (main.py)
                                                        │
                                           ┌────────────┴───────────┐
                                           ▼                        ▼
                                    Live Stream WS          Video Upload Pipeline
                                           │                        │
                                           └────────────┬───────────┘
                                                        ▼
                                       MediaPipe Hand Landmarker (1 or 2 Hands)
                                                        │
                                       Dual Feature Engineer (109-dim / 228-dim)
                                                        │
                                           ┌────────────┴───────────┐
                                           ▼                        ▼
                                Static MLP (ASL / ISL)     Dynamic Sequence LSTM
                                           │                        │
                                           └────────────┬───────────┘
                                                        ▼
                                       Stability & Temporal Jitter Filter
                                                        │
                                    Structured Tokens (text, type, lang, conf)
                                                        │
                                       NLP Sentence Processor & Grammar Engine
                                                        │
                                          Refined Sentence Output & TTS
```

---

## 🚀 Quick Start Guide

### 1. Prerequisites
- Python 3.11 or 3.12 (PyTorch-compatible environment; Python 3.11.9 tested and recommended)
- Modern Web Browser (Chrome, Edge, Firefox, Safari) with webcam access
- Optional: CUDA-compatible GPU (e.g. NVIDIA RTX) for accelerated PyTorch training

### 2. Environment Setup & Installation
We provide automated bootstrap scripts that configure a clean virtual environment with PyTorch, MediaPipe, OpenCV, and FastAPI:

**Option A — Automated Setup Script**:
- Windows Batch: `.\setup_env.bat`
- PowerShell: `.\setup_env.ps1`

**Option B — Manual Installation**:
```bash
# Create virtual environment with Python 3.11/3.12
python -m venv .venv

# Activate virtual environment
# On Windows PowerShell: .\.venv\Scripts\Activate.ps1
# On Windows Command Prompt: .\.venv\Scripts\activate.bat

# Install dependencies
pip install -r requirements.txt
```

### 3. Start the Server & Web Application

**Option A — Python Launcher (Recommended)**:
```bash
python run.py
```
*(Automatically starts on dedicated port `8505` to prevent clashes with 8080/8000/3000. Options: `--reload`, `--no-browser`)*

**Option B — Convenience Scripts**:
- Double-click `start.bat` (or run `.\start.ps1` in PowerShell).

**Option C — Direct Uvicorn**:
```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8505 --reload
```

Then open your browser to **`http://localhost:8505`**.

To stop any running server instance and free the port:
```bash
python stop.py
# or double-click stop.bat / run .\stop.ps1
```

---

## 📡 API Reference

- `GET /api/status` - System health check, loaded static MLP & dynamic LSTM checkpoints (`ml_models_loaded`), dictionary size (`47`), and supported languages (`["ASL", "ISL"]`).
- `POST /api/predict-frame` - Single-frame base64 image landmark extraction and sign prediction supporting `language: "ASL" | "ISL"`, `recognition_mode: "hybrid" | "mlp" | "heuristic"`, and optional `session_id` (returning `ml_prediction`, `dynamic_prediction`, `token_sequence`, `sequence_texts`, and `processed_sentence` telemetry).
- `WS /ws/live-stream` - Bi-directional real-time WebSocket for live camera streaming supporting runtime `{"type": "config", "language": "ASL" | "ISL", "recognition_mode": "..."}` updates, `{"type": "clear_sequence"}` resets, `dynamic_prediction`, and per-session `BoundarySequenceBuffer` + `SentenceProcessor` updates.
- `POST /api/process-sequence` - Normalizes raw ASL/ISL token sequences into grammatical English sentences (`language`, `token_count`, `normalized_tokens`, `token_texts`, `sentence`).
- `POST /api/sequence/clear` - Clears and resets the active session `BoundarySequenceBuffer` and `DynamicRecognizer` state for a REST prediction session.
- `GET /api/sequence/{session_id}` - Inspects current buffered NLP tokens and processed sentence for a session.
- `POST /api/upload-video?language=ASL|ISL` - Uploads a video file and triggers asynchronous bilingual static + dynamic processing.
- `GET /api/video-status/{job_id}` - Polls video processing progress (0% - 100%).
- `GET /api/video-result/{job_id}` - Retrieves timestamped translation segments, sentence transcripts, and subtitles.
- `GET /api/video-file/{job_id}` - Streams processed video file with HTTP Range support for synchronized playback.
- `GET /api/export-subtitles/{job_id}?format=srt` - Downloads `.srt`, `.vtt`, `.json`, or `.txt` subtitle files.
- `GET /api/dictionary` - Returns ASL/ISL dictionary vocabulary (`47` entries), anatomical descriptions, and tips.
- `POST /api/custom-gesture/save` - Records and persists custom gesture training samples to disk.
- `GET /api/custom-gesture/list` - Lists all registered custom gestures.
- `DELETE /api/custom-gesture/{gesture_name}` - Deletes a custom gesture.

---

## 📂 Project Structure

```text
unmute/
├── backend/                  # FastAPI web server and routing layer
│   └── main.py               # REST endpoints, WebSocket handler, dual ASL/ISL routing & static serving
├── sign_engine/              # Sign recognition core engine
│   ├── landmark_extractor.py # MediaPipe hand landmark extraction (1 or 2 hands)
│   ├── feature_engineering.py# Invariant feature extraction (109-dim ASL / 228-dim ISL)
│   ├── asl_classifier.py     # Person-invariant anatomical rule & decision-hierarchy classifier
│   ├── temporal_tracker.py   # Hardened 36-frame sliding window heuristic tracker & velocity gating
│   ├── dynamic_recognizer.py # Track B rolling T=30 DynamicSignLSTM runtime & fallback coordinator
│   ├── sequence_buffer.py    # Track B BoundarySequenceBuffer (pause/rest/disappear segmentation)
│   ├── gesture_trainer.py    # Live k-NN custom gesture recorder & trainer
│   └── video_processor.py    # Bilingual offline video processing & keyframe subtitle pipeline
├── nlp/                      # Structured sign token & sentence formation layer
│   ├── __init__.py           # Exported NLP contracts, normalizers, processor & mock harness
│   ├── token_schema.py       # Dual-language Token contract (ASL / ISL)
│   ├── token_normalizer.py   # Lexicon normalization & synonym mapping
│   ├── sequence_buffer.py    # Confidence filtering & duplicate token suppression
│   ├── grammar_rules.py      # Deterministic ASL Topic-Comment & ISL SOV rules
│   ├── sentence_processor.py # Capitalization, punctuation & phrase formatting
│   ├── mock_generator.py     # Deterministic ASL/ISL synthetic mock token stream test harness
│   └── vocabulary.py         # Controlled pronouns, time markers, nouns & verb conjugations
├── evaluation/               # System evaluation, robustness, validation & coverage harnesses (Week 7-8)
│   ├── __init__.py           # Lazy exports for system evaluation & release harnesses
│   ├── evaluation_plan.md    # Formal ASL/ISL evaluation methodology & actual benchmark findings
│   ├── system_metrics.py     # CPU stage/E2E latency, FPS & RSS memory benchmark collector
│   ├── ws_benchmark.py       # Live port 8505 WebSocket latency & Three.js WebGL lifecycle benchmark
│   ├── robustness_suite.py   # Multi-environment lighting, geometry, jitter & ISL occlusion suite
│   ├── semantic_fidelity.py  # Controlled ASL/ISL sentence-level fidelity & zero-hallucination eval
│   ├── release_validation.py # Port 8505 E2E release validation across HTTP, WS, video & CRUD
│   └── coverage_report.py    # Stdlib trace.Trace + co_lines() test suite coverage collector
├── ml/                       # Machine Learning foundation & static recognition
│   ├── data/                 # Data preparation, labels, and PyTorch datasets
│   │   ├── labels.py         # Canonical class definitions for ASL (41) and ISL (44)
│   │   ├── prepare_dataset.py# Feature extraction & stratified zero-leakage 70/15/15 splitting
│   │   ├── dataset.py        # PyTorch StaticSignDataset, get_dataloaders, and class weights
│   │   └── augmentations.py  # Geometric jitter, scale perturbation, and channel dropout
│   ├── models/               # PyTorch neural network architectures
│   │   └── static_mlp.py     # StaticASL_MLP and StaticISL_MLP with ResidualBlock skip connections
│   ├── dynamic/              # Track A dynamic sequence ML pipeline (Contributor 1 co-ownership)
│   │   ├── __init__.py       # Exported sequence prep, DynamicSignLSTM & DataLoader abstractions
│   │   ├── sequence_preparation.py # T=30 invariant feature extraction, WLASL filter & zero-leakage video splits
│   │   ├── prepare_dynamic_dataset.py # WLASL direct clip ingestion + multi-profile kinematic dataset generator
│   │   ├── dataset.py        # DynamicSequenceDataset & create_dynamic_dataloaders ((B, 30, 109/228))
│   │   ├── dynamic_lstm.py   # Bidirectional 2-layer DynamicSignLSTM for ASL (109) & ISL (228)
│   │   ├── train_dynamic.py  # Dynamic LSTM training CLI with temporal jitter, weighting & early stopping
│   │   └── evaluate_dynamic.py # Held-out evaluation, confusion matrices & 4-profile signer invariance benchmark
│   ├── training/             # Training & optimization pipelines
│   │   └── train_static.py   # Modular PyTorch training CLI with early stopping and augmentation
│   ├── inference/            # Decoupled runtime static inference & hysteresis stabilization
│   │   ├── static_predictor.py # StaticSignPredictor (109/228 validation, tau=0.65, TemporalHysteresisSmoother)
│   │   ├── example_usage.py  # Self-contained ASL/ISL landmark inference demo
│   │   └── CONTRACT.md       # FastAPI and Contributor 3 JSON integration contract
│   ├── evaluation/           # Model evaluation, robustness, and parity benchmarks
│   │   ├── evaluate_static.py# Classification metrics and confusion matrix generator
│   │   ├── robustness_test.py# Noise resilience, single-hand fallback, and RF comparative benchmark
│   │   └── integration_benchmark.py # Feature parity, CPU latency & diverse geometry benchmark
│   ├── legacy_rf_audit.py    # Audit suite for legacy Random Forest model
│   └── dataset_recommendation.md # Dataset strategy and anatomical sign catalogs
├── static/                   # Frontend single-page application
│   ├── index.html            # Web interface layout and modal templates
│   ├── app.js                # WebSocket streaming, Canvas HUD, Three.js visualizer & UI controller
│   ├── styles.css            # Responsive styling, light/dark theme variables
│   ├── three.min.js          # Three.js r128 WebGL 3D library
│   └── OrbitControls.js      # Three.js interactive camera orbit controls
├── models/                   # Serialized machine learning models and baselines
│   ├── asl_rf_model.joblib   # Legacy Random Forest baseline model (109 features)
│   ├── asl_static_mlp.pt     # Trained PyTorch ASL Static MLP checkpoint (133,417 params)
│   ├── isl_static_mlp.pt     # Trained PyTorch ISL Static MLP checkpoint (525,100 params)
│   ├── asl_training_history.json # ASL static optimization history log
│   ├── isl_training_history.json # ISL static optimization history log
│   ├── asl_dynamic_lstm.pt   # Trained PyTorch ASL Dynamic LSTM checkpoint (644,615 params)
│   ├── isl_dynamic_lstm.pt   # Trained PyTorch ISL Dynamic LSTM checkpoint (766,471 params)
│   ├── asl_dynamic_training_history.json # ASL dynamic LSTM optimization history
│   ├── isl_dynamic_training_history.json # ISL dynamic LSTM optimization history
│   ├── hand_landmarker.task  # MediaPipe HandLandmarker model asset
│   └── gesture_recognizer.task # MediaPipe GestureRecognizer asset
├── reports/                  # Generated evaluation reports, benchmarks & handover docs
│   ├── asl_evaluation_report.json   # ASL static classification metrics breakdown
│   ├── asl_confusion_matrix.png     # High-resolution ASL static confusion matrix heatmap
│   ├── isl_evaluation_report.json   # ISL static classification metrics breakdown
│   ├── isl_confusion_matrix.png     # High-resolution ISL static confusion matrix heatmap
│   ├── asl_dynamic_evaluation_report.json # ASL DynamicSignLSTM test metrics
│   ├── asl_dynamic_confusion_matrix.png   # ASL DynamicSignLSTM confusion matrix heatmap
│   ├── isl_dynamic_evaluation_report.json # ISL DynamicSignLSTM test metrics
│   ├── isl_dynamic_confusion_matrix.png   # ISL DynamicSignLSTM confusion matrix heatmap
│   ├── dynamic_signer_invariance_report.json # 4-profile signer-invariance & CPU latency results
│   ├── model_comparison_report.json # Robustness testing and legacy baseline comparison
│   ├── week7_integration_benchmark.json # Live parity, CPU latency & diverse geometry results
│   ├── system_metrics_report.json   # Week 7 CPU stage & E2E multimodal throughput/memory
│   ├── ws_latency_report.json       # Week 7 live port 8505 WebSocket & WebGL lifecycle results
│   ├── robustness_suite_report.json # Week 7 multi-environment & ISL occlusion robustness results
│   ├── semantic_fidelity_report.json# Week 7 controlled-vocabulary sentence fidelity report
│   ├── release_validation_report.json # Week 8 port 8505 E2E release validation checklist
│   ├── test_coverage_report.json    # Week 8 stdlib trace line coverage JSON report
│   ├── dynamic_dataset_strategy.md  # Track A dynamic vocabulary, WLASL survey & T=30 split spec
│   ├── dynamic_tracker_audit.md     # Track B TemporalGestureTracker audit & collision guard spec
│   ├── track_a_handover.md          # Contributor 1 Track A handover & Track B checkpoint interface guide
│   ├── contributor_2_split_handover.md # Track B dynamic runtime, boundary buffer & UI trails handover
│   ├── deep_code_analysis_report.md # Whitebox/blackbox bug-hunt, fixes & CPU optimization report
│   ├── contributor_1_handover.md    # Formal 13-point Contributor 1 final handover report
│   ├── week6_test_separation.md     # Software correctness vs. ML evaluation separation spec
│   ├── week8_test_coverage.md       # Week 8 Markdown test & package coverage breakdown
│   ├── final_evaluation_report.md   # Project-wide final evaluation report (Week 8 Sub-task 8.3)
│   └── operational_runbook.md       # Installation, port 8505 ops & troubleshooting runbook (Sub-task 8.4)
├── tests/                    # Automated pytest test suite
│   ├── conftest.py           # Marker auto-assignment (`unit`, `integration`, `model_eval`)
│   ├── test_backend.py       # REST endpoint integration tests
│   ├── test_sign_engine.py   # Landmark, feature engineering, and classifier tests
│   ├── test_ml_data.py       # Label mappings, dual features, zero-leakage splits tests
│   ├── test_dynamic_ml.py    # Track A dynamic T=30 prep, video splits & DataLoader tests
│   ├── test_static_mlp.py    # PyTorch Static MLP architectures and training tests
│   ├── test_evaluation.py    # Evaluation metrics, confusion matrix, and schema tests
│   ├── test_robustness.py    # Augmentation transforms, class weights, and fallback tests
│   ├── test_inference.py     # StaticSignPredictor validation, fallback & thresholding tests
│   ├── test_integration_e2e.py # Parity, CPU latency, hysteresis smoother & WS E2E tests
│   ├── test_dynamic_integration.py # Track B runtime recognizer, boundary buffer & UI trails tests
│   ├── test_nlp_week2.py     # Structured Token & SequenceBuffer unit tests
│   ├── test_nlp_week3.py     # ASL/ISL grammar engine & subtitle export tests
│   ├── test_mock_generator.py # Synthetic ASL/ISL mock token generator tests
│   ├── test_nlp_week4.py     # /api/process-sequence & session SequenceBuffer integration tests
│   ├── test_speech_alignment.py # Frontend speech synthesis, subtitle, replay & locale tests
│   ├── test_software_correctness_vs_ml_eval.py # Marker separation & pipeline-vs-weight tests
│   ├── test_system_metrics.py # CPU latency/FPS/memory harness tests
│   ├── test_ws_benchmark.py  # Port 8505 WebSocket & WebGL lifecycle benchmark tests
│   ├── test_robustness_suite.py # Multi-environment robustness & ISL occlusion suite tests
│   ├── test_semantic_fidelity.py # Controlled NLP semantic fidelity suite tests
│   ├── test_release_and_coverage.py # Port 8505 release validation & stdlib coverage tests
│   ├── test_full_system_audit.py # Exhaustive 10-domain full-system audit suite
│   └── test_deep_blackbox_whitebox.py # Deep blackbox, whitebox, fuzz, concurrency & OPT suite
├── agent/                    # Contributor documentation, master plans, and audit reports
│   └── docs/                 # Contributor prompts, weekly roadmaps, and audit files
├── architecture.puml         # Authoritative PlantUML system architecture diagram
├── pytest.ini                # Strict category marker rules (`unit`, `integration`, `model_eval`)
├── requirements.txt          # Python dependencies
├── run.py                    # Dedicated port 8505 launcher & dependency check
├── stop.py                   # Port 8505 clean shutdown & port recovery CLI
├── setup_env.bat / .ps1      # Automated Python 3.11 + PyTorch virtual environment bootstrap
├── start.bat / .ps1          # One-click port 8505 startup wrappers
├── stop.bat / .ps1           # One-click port 8505 shutdown wrappers
└── README.md                 # Project overview and developer documentation
```

---

## 🧠 Machine Learning Foundation (Contributor 1)

UNMUTE supports a Dual-Language Static Recognition Engine for both **American Sign Language (ASL)** and **Indian Sign Language (ISL)**:
- **ASL Pipeline**: 21 single-hand MediaPipe landmarks $\rightarrow$ 109-dimensional rotation- and scale-invariant geometric feature vector $\rightarrow$ `StaticASL_MLP` $\rightarrow$ 41 static classes.
- **ISL Pipeline**: 42 bimanual MediaPipe landmarks (Primary Hand 109 + Secondary Hand 109 + 10 Inter-hand spatial/contact metrics) $\rightarrow$ 228-dimensional feature vector $\rightarrow$ `StaticISL_MLP` $\rightarrow$ 44 static classes aligned with ISLRTC standards.

### Audit Legacy Baseline Model
To verify compatibility and profile the legacy comparative baseline model:
```bash
python -m ml.legacy_rf_audit
```

### Dataset Preparation Pipeline
To extract features, enforce zero sample leakage (70% Train / 15% Val / 15% Test), and export compressed `.npz` archives:
```bash
# ASL Dataset Pipeline (109-dim features, 41 classes)
python ml/data/prepare_dataset.py --language ASL --output-dir data

# ISL Dataset Pipeline (228-dim features, 44 classes)
python ml/data/prepare_dataset.py --language ISL --output-dir data
```

### Train Static Recognition Models
To train the PyTorch Multi-Layer Perceptrons with learning rate scheduling, early stopping, residual skip blocks, data augmentation, and class weighting:
```bash
# Train Improved Static ASL MLP (saves models/asl_static_mlp.pt)
python -m ml.training.train_static --language ASL --epochs 30 --patience 7 --use-residual --augment --weighted-loss

# Train Improved Static ISL MLP (saves models/isl_static_mlp.pt)
python -m ml.training.train_static --language ISL --epochs 30 --patience 7 --use-residual --augment --weighted-loss
```

### Static Runtime Inference & Integration Contract
To run standalone ASL/ISL inference (with confidence threshold $\tau = 0.65$, single-hand ISL fallback, and `TemporalHysteresisSmoother`):
```bash
python ml/inference/example_usage.py
```
See [`ml/inference/CONTRACT.md`](ml/inference/CONTRACT.md) and [`reports/contributor_1_handover.md`](reports/contributor_1_handover.md) for JSON schemas, NLP `Token` adaptation, and integration instructions.

### Evaluate Static Recognition Models
To run standalone evaluation on held-out test splits, compute classification metrics, and export high-resolution confusion matrix heatmaps:
```bash
# Evaluate ASL Model on Held-Out Test Split
python -m ml.evaluation.evaluate_static --language ASL --output-dir reports

# Evaluate ISL Model on Held-Out Test Split
python -m ml.evaluation.evaluate_static --language ISL --output-dir reports
```
Generated reports are stored in `reports/`:
- `reports/asl_evaluation_report.json` and `reports/asl_confusion_matrix.png`
- `reports/isl_evaluation_report.json` and `reports/isl_confusion_matrix.png`

### Robustness Testing & Integration Parity Benchmarks
To evaluate noise resilience, ISL single-hand fallback retention, legacy RF comparison, live-vs-training feature parity, and CPU end-to-end latency:
```bash
python -m ml.evaluation.robustness_test --output reports/model_comparison_report.json
python -m ml.evaluation.integration_benchmark --output reports/week7_integration_benchmark.json
```
Findings are exported to `reports/model_comparison_report.json` and `reports/week7_integration_benchmark.json` *(note: current static `.pt` checkpoints reflect synthetic benchmark splits; see `reports/contributor_1_handover.md` for full honest status vs real Kaggle/ISLRTC retraining)*.

### Dynamic Sequence ML Pipeline (Track A — `ml/dynamic/`)
To prepare T=30 zero-leakage dynamic splits (real WLASL `.mp4` clips + kinematic sequences), train bidirectional `DynamicSignLSTM` models (`ASL` 109-dim / `ISL` 228-dim), and run held-out + 4-profile signer-invariance evaluation:
```bash
python -m ml.dynamic.prepare_dynamic_dataset --language ALL --fetch-wlasl --output-dir data
python -m ml.dynamic.train_dynamic --language ALL --epochs 40 --patience 8
python -m ml.dynamic.evaluate_dynamic --language ALL --with-signer-benchmark
```
See [`reports/track_a_handover.md`](reports/track_a_handover.md) for Track A evaluation metrics and [`reports/contributor_2_split_handover.md`](reports/contributor_2_split_handover.md) for Track B runtime recognition, `BoundarySequenceBuffer`, bilingual video processing, and frontend trajectory trail integration.

---

## 📊 System Evaluation, Validation & Handover Documentation

To reproduce the Week 7–8 evaluation benchmarks, port `8505` E2E release validation, and stdlib test coverage reports:
```bash
# CPU Latency, FPS & Memory Profile
python -m evaluation.system_metrics --output reports/system_metrics_report.json

# Live Port 8505 WebSocket Latency & Three.js WebGL Lifecycle
python -m evaluation.ws_benchmark --output reports/ws_latency_report.json

# Multi-Environment Robustness & ISL Inter-Hand Occlusion
python -m evaluation.robustness_suite --output reports/robustness_suite_report.json

# Controlled-Vocabulary ASL/ISL Semantic Fidelity
python -m evaluation.semantic_fidelity --output reports/semantic_fidelity_report.json

# Port 8505 End-to-End Release Validation Checklist
python -m evaluation.release_validation --output reports/release_validation_report.json

# Stdlib trace.Trace + co_lines() Test Suite Coverage
python -m evaluation.coverage_report --json-output reports/test_coverage_report.json --md-output reports/week8_test_coverage.md
```

Key documentation & handover artifacts:
- [`reports/final_evaluation_report.md`](reports/final_evaluation_report.md): Complete project-wide throughput, ML, robustness, semantic fidelity, coverage, and honest limitation summary.
- [`reports/operational_runbook.md`](reports/operational_runbook.md): Installation, port `8505` deployment/recovery, verification, and troubleshooting runbook.
- [`evaluation/evaluation_plan.md`](evaluation/evaluation_plan.md): Formal ASL/ISL evaluation plan and benchmark methodology.
- [`reports/week8_test_coverage.md`](reports/week8_test_coverage.md): Per-package and per-module line coverage breakdown (`trace.Trace`).

---

## 🧪 Running Automated Tests

UNMUTE enforces category separation under `--strict-markers` (`pytest.ini` & `tests/conftest.py`):
```bash
# Pure software unit tests (NLP rules, geometry, schemas, contracts)
pytest -m unit -v

# End-to-end backend, API, WebSocket, frontend DOM & speech integration tests
pytest -m integration -v

# All software correctness & integration suites (independent of ML weights)
pytest -m "not model_eval" -v

# ML model, dataset split, training & robustness suites
pytest -m model_eval -v

# Full unified suite
pytest tests/ -v
```

