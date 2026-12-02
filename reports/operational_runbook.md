# UNMUTE — Operational Runbook (Installation, Testing & Deployment)

**Service URL:** `http://127.0.0.1:8505` (`ws://127.0.0.1:8505/ws/live-stream`)  
**Supported Python:** `3.11.x` (`3.11.9` verified) | **Dedicated Port:** `8505`

---

## 1. Environment Setup & Dependency Verification

### Option A — Automated Windows Setup
```powershell
.\setup_env.ps1
# or Command Prompt: setup_env.bat
```
Creates `.venv`, installs PyTorch (CUDA 12.1 wheel with automatic CPU fallback), installs `requirements.txt`, and verifies `torch`, `cv2`, `mediapipe`, and `sklearn`.

### Option B — Manual Virtual Environment Setup
```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# Linux/macOS:        source .venv/bin/activate
pip install -r requirements.txt
```

### Offline / Model Assets Preflight
Verify required checkpoints & MediaPipe tasks under `models/`:
- `models/hand_landmarker.task` (auto-downloaded by `run.py` if absent or `< 1000` bytes; for air-gapped hosts, pre-stage this file before launch)
- `models/gesture_recognizer.task`
- `models/asl_static_mlp.pt`, `models/isl_static_mlp.pt`
- `models/asl_dynamic_lstm.pt`, `models/isl_dynamic_lstm.pt`
- `models/asl_rf_model.joblib` (legacy baseline audit asset)

---

## 2. Launching, Stopping & Port `8505` Recovery

### Standard Launch
```bash
python run.py                # Re-execs .venv if available, checks models, stops stale 8505 proc, opens browser
python run.py --no-browser   # Headless/CI/server start on http://127.0.0.1:8505
python run.py --host 0.0.0.0 --port 8505  # Bind LAN interface (HTTPS/localhost required for browser getUserMedia)
python run.py --reload       # Development auto-reload
```
Convenience wrappers: `start.bat` (Windows CMD) and `.\start.ps1` (PowerShell), forwarding any CLI flags to `run.py`.

Direct Uvicorn launch (skipping `run.py` port cleanup):
```bash
uvicorn backend.main:app --host 127.0.0.1 --port 8505
```

### Clean Shutdown & Port Recovery
```bash
python stop.py               # Frees port 8505 (plus legacy 8090/8000 checks)
python stop.py --all         # Explicitly sweeps 8505, 8090, 8000
# Windows wrappers: stop.bat or .\stop.ps1
```

---

## 3. Verification, Evaluation & Coverage Runbook

### Pytest Categories (`pytest.ini` + `tests/conftest.py`)
```bash
# Deterministic software unit tests (NLP, geometry, schemas, contracts)
pytest -m unit -v

# End-to-end backend, API, WebSocket, frontend DOM & speech alignment tests
pytest -m integration -v

# Combined software correctness suite (independent of ML checkpoint accuracy)
pytest -m "not model_eval" -v

# ML datasets, PyTorch MLP/LSTM evaluation & robustness tests
pytest -m model_eval -v

# Full unified suite
pytest tests/ -v
```

### Week 7–8 Evaluation & Release Validation CLI Commands
```bash
# 1. CPU stage + multimodal E2E latency, FPS & RSS memory benchmark
python -m evaluation.system_metrics --output reports/system_metrics_report.json

# 2. Live port 8505 WebSocket load & Three.js WebGL tab lifecycle benchmark
python -m evaluation.ws_benchmark --output reports/ws_latency_report.json

# 3. Multi-environment lighting, geometry, jitter & ISL occlusion robustness suite
python -m evaluation.robustness_suite --output reports/robustness_suite_report.json

# 4. Controlled ASL/ISL sentence-level semantic fidelity evaluation
python -m evaluation.semantic_fidelity --output reports/semantic_fidelity_report.json

# 5. Live port 8505 E2E release validation across REST, WS, bilingual video upload & CRUD
python -m evaluation.release_validation --output reports/release_validation_report.json

# 6. Stdlib trace.Trace + co_lines() test suite coverage report (zero external deps)
python -m evaluation.coverage_report --json-output reports/test_coverage_report.json --md-output reports/week8_test_coverage.md
```

---

## 4. Operational Configuration & Troubleshooting

- **Language & Recognition Modes**:
  - Live streaming defaults to `language="ASL"` and `recognition_mode="hybrid"`. Switch per-request via `POST /api/predict-frame` (`language`: `"ASL"` | `"ISL"`, `recognition_mode`: `"hybrid"` | `"mlp"` | `"heuristic"`) or mid-stream over `WS /ws/live-stream` using `{"type": "config", "language": "ISL", "recognition_mode": "hybrid"}`.
  - Video uploads accept `POST /api/upload-video?language=ASL` or `?language=ISL`.
  - Until real Kaggle *ASL Alphabet* + ISLRTC datasets are used to retrain `models/*_static_mlp.pt`, keep `recognition_mode="hybrid"` in interactive camera sessions.
- **Session & Custom Gesture State**:
  - Active session `DynamicRecognizer` + `BoundarySequenceBuffer` states are evicted after `300s` TTL or reset immediately via `POST /api/sequence/clear` / WS `{"type": "clear_sequence"}`.
  - Custom k-NN gestures persist locally via `POST /api/custom-gesture/save` and can be inspected/removed via `GET /api/custom-gesture/list` and `DELETE /api/custom-gesture/{gesture_name}`.
- **Common Failure Modes**:
  - *Webcam permission denied in browser*: Ensure access via `http://127.0.0.1:8505` or `http://localhost:8505` (browsers block `getUserMedia` on insecure non-localhost origins).
  - *Port `8505` already bound*: Run `python stop.py --port 8505` or rely on `python run.py` automatic pre-flight termination.
  - *Air-gapped MediaPipe failure*: Pre-populate `models/hand_landmarker.task` (>= 1 KB) so `run.py` skips HTTPS fetch.
  - *Latency regression under debugger/trace*: Python `sys.settrace` instrumentation slows CPU micro-benchmarks; measure SLA latency uninstrumented via `evaluation.system_metrics` and `evaluation.ws_benchmark`.
