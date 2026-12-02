# UNMUTE Week 6 — Software Correctness vs. Model Accuracy Separation & Checkpoint

**Sub-task:** `6.4 — Software Correctness vs Model Accuracy Separation` (Branch: `contributor-3-nlp-integration`)  
**Enforced By:** [`pytest.ini`](../pytest.ini), [`tests/conftest.py`](../tests/conftest.py), [`tests/test_software_correctness_vs_ml_eval.py`](../tests/test_software_correctness_vs_ml_eval.py)

---

## 1. Separation Principle

UNMUTE enforces a strict boundary between **software pipeline correctness** and **ML recognition accuracy**:

- **Software Correctness (`unit` & `integration`)**: Validates deterministic token normalization, ASL Topic-Comment & ISL SOV grammar rules, `SequenceBuffer` / `BoundarySequenceBuffer` state machines, geometric invariances, REST/WebSocket schemas, error handling (`HTTP 400`), concurrency/TTL eviction, and frontend DOM/TTS alignment. These tests pass **without** assuming high `.pt` checkpoint accuracy or real-world webcam generalization.
- **ML Model Evaluation (`model_eval`)**: Evaluates PyTorch dataset splits (`ASL 41` / `ISL 44` static, `ASL 7` / `ISL 7` dynamic), gradient flow, checkpoint serialization, confusion matrices, noise robustness, and held-out classification metrics (owned by Contributor 1 and Track A).

---

## 2. Pytest Marker Partition (`142` Collected Tests)

`pytest.ini` configures `--strict-markers`, and `tests/conftest.py` (`pytest_collection_modifyitems`) guarantees every collected test receives one category marker:

| Marker | Role | Count | Primary Test Modules & Scopes |
| :--- | :--- | :---: | :--- |
| **`unit`** | Pure software contracts, NLP rules, geometry & state machines | **61** | `test_nlp_week2.py`, `test_nlp_week3.py`, `test_mock_generator.py`, `test_sign_engine.py`, `test_inference.py`, `test_software_correctness_vs_ml_eval.py` (unit checks), pure whitebox/buffer rules in `test_deep_blackbox_whitebox.py` & `test_dynamic_integration.py` |
| **`integration`** | End-to-end token -> buffer -> NLP -> FastAPI -> frontend/TTS wiring | **34** | `test_backend.py`, `test_nlp_week4.py`, `test_speech_alignment.py`, `test_integration_e2e.py`, backend/JS E2E checks in `test_dynamic_integration.py`, API fuzzing/OPT-01 & system audits in `test_deep_blackbox_whitebox.py` & `test_full_system_audit.py` |
| **`model_eval`** | ML datasets, PyTorch training/checkpoints, robustness & eval reports | **47** | `test_ml_data.py`, `test_static_mlp.py`, `test_evaluation.py`, `test_robustness.py`, `test_dynamic_ml.py`, plus checkpoint/report checks (`test_dynamic_model_loader_*`, `test_whitebox_ml_datasets_*`, `test_audit_05_*`, `test_audit_10_*`) |

### Filtered Execution Commands

```bash
# Run only deterministic unit tests (no ML evaluation)
pytest -m unit -v

# Run only software E2E integration tests
pytest -m integration -v

# Run ALL software correctness & pipeline integration tests (exclude ML eval)
pytest -m "not model_eval" -v

# Run only ML model & evaluation suites (Contributor 1 / Track A)
pytest -m model_eval -v

# Run the full combined test suite
pytest tests/ -v
```

---

## 3. Pause-and-Report Checkpoint — End of Week 6

1. **Tests added (ASL & ISL):**
   - NLP & Sequence Interfaces (`tests/test_nlp_week2.py`, `tests/test_nlp_week3.py`, `tests/test_mock_generator.py`, `tests/test_nlp_week4.py`)
   - Frontend Speech & Dual-Language Locale Alignment (`tests/test_speech_alignment.py`)
   - Dynamic Runtime, Boundary Segmentation & Backend/JS Wiring (`tests/test_dynamic_integration.py`)
   - Software vs. ML Evaluation Separation Suite (`tests/test_software_correctness_vs_ml_eval.py`)
2. **Tests passing:** Verified across filtered (`pytest -m "not model_eval"`) and full (`pytest tests/ -v`) runs with 0 failures.
3. **Tests failing:** `0`.
4. **Integration status with Contributor 1 (ASL & ISL static models):** **Integrated** — `StaticSignPredictor` (109-dim ASL / 228-dim ISL), `TemporalHysteresisSmoother`, dual-hand `LandmarkExtractor(max_num_hands=2)`, and single-pass `precomputed_features` (OPT-01) are live in `backend/main.py` and `sign_engine/video_processor.py`.
5. **Integration status with Contributor 2 (ASL & ISL dynamic models):** **Integrated** — Track A `DynamicSignLSTM` checkpoints (`asl_dynamic_lstm.pt`, `isl_dynamic_lstm.pt`) and Track B `DynamicRecognizer`, `BoundarySequenceBuffer`, compound NLP rules, 5-finger frontend trails, and `DYNAMIC_COMPOUND_GUIDES` are live on `main` (`ced2153`) and synced to `contributor-3-nlp-integration`.
6. **Current blockers / caveats affecting the system:**
   - Current `.pt` weights (`static_mlp` and `dynamic_lstm`) were trained on synthetic/kinematic benchmark splits (plus 15 ASL / 20 ISL WLASL clips for dynamic), so `recognition_mode="hybrid"` relies on `ASLClassifier` and `TemporalGestureTracker` heuristics for live camera stability until full real-world dataset retraining is performed.
   - Controlled NLP lexicon/grammar patterns (`TIME_MARKERS`, `PRONOUN_MAP`, `VERB_CONJUGATIONS`, `NOUN_OBJECTS`) do not claim unrestricted open-ended sign translation.
7. **Work remaining for Weeks 7 & 8:**
   - **Week 7 (`7.1–7.4`)**: Implement `evaluation/system_metrics.py` & `evaluation/evaluation_plan.md`, run ASL vs. ISL live WebSocket latency benchmarks on port `8505` (target <= 25–30 ms), verify multi-environment robustness & WebGL 3D FPS stability, and evaluate sentence-level semantic fidelity.
   - **Week 8 (`8.1–8.4`)**: Run final E2E release validation, compile full suite & coverage metrics, author `reports/final_evaluation_report.md`, and update `README.md` with Week 6–8 evaluation modules and runbooks.
