# UNMUTE Week 8 — Final Test Suite & Coverage Report

- **Collection Breakdown (`pytest.ini`):** `unit`: **62** | `integration`: **41** | `model_eval`: **47**
- **Line Execution Coverage (`stdlib trace.Trace` + `co_lines()`):** **6728 / 8054 executable lines (83.54%)** across `51` modules.

## Package Coverage Breakdown

| Package | Files | Executed Lines | Executable Lines | Coverage |
| :--- | :---: | :---: | :---: | :---: |
| `backend/` | 2 | 777 | 851 | **91.3%** |
| `sign_engine/` | 9 | 1789 | 2034 | **87.95%** |
| `nlp/` | 8 | 581 | 606 | **95.87%** |
| `evaluation/` | 7 | 1254 | 1608 | **77.99%** |
| `ml/` | 25 | 2327 | 2955 | **78.75%** |

## Module Coverage Details

| Module | Executed | Executable | Coverage |
| :--- | :---: | :---: | :---: |
| `backend/__init__.py` | 1 | 1 | 100.0% |
| `backend/main.py` | 776 | 850 | 91.29% |
| `evaluation/__init__.py` | 15 | 34 | 44.12% |
| `evaluation/coverage_report.py` | 0 | 206 | 0.0% |
| `evaluation/release_validation.py` | 201 | 216 | 93.06% |
| `evaluation/robustness_suite.py` | 233 | 255 | 91.37% |
| `evaluation/semantic_fidelity.py` | 223 | 237 | 94.09% |
| `evaluation/system_metrics.py` | 390 | 432 | 90.28% |
| `evaluation/ws_benchmark.py` | 192 | 228 | 84.21% |
| `ml/__init__.py` | 1 | 1 | 100.0% |
| `ml/data/__init__.py` | 5 | 5 | 100.0% |
| `ml/data/augmentations.py` | 45 | 46 | 97.83% |
| `ml/data/dataset.py` | 96 | 109 | 88.07% |
| `ml/data/labels.py` | 77 | 96 | 80.21% |
| `ml/data/prepare_dataset.py` | 124 | 138 | 89.86% |
| `ml/dynamic/__init__.py` | 5 | 5 | 100.0% |
| `ml/dynamic/dataset.py` | 51 | 52 | 98.08% |
| `ml/dynamic/dynamic_lstm.py` | 112 | 115 | 97.39% |
| `ml/dynamic/evaluate_dynamic.py` | 147 | 174 | 84.48% |
| `ml/dynamic/prepare_dynamic_dataset.py` | 295 | 428 | 68.93% |
| `ml/dynamic/sequence_preparation.py` | 200 | 224 | 89.29% |
| `ml/dynamic/train_dynamic.py` | 145 | 179 | 81.01% |
| `ml/evaluation/__init__.py` | 3 | 3 | 100.0% |
| `ml/evaluation/evaluate_static.py` | 108 | 164 | 65.85% |
| `ml/evaluation/integration_benchmark.py` | 204 | 229 | 89.08% |
| `ml/evaluation/robustness_test.py` | 73 | 144 | 50.69% |
| `ml/inference/__init__.py` | 3 | 3 | 100.0% |
| `ml/inference/example_usage.py` | 0 | 46 | 0.0% |
| `ml/inference/static_predictor.py` | 302 | 311 | 97.11% |
| `ml/legacy_rf_audit.py` | 96 | 99 | 96.97% |
| `ml/models/__init__.py` | 3 | 3 | 100.0% |
| `ml/models/static_mlp.py` | 179 | 188 | 95.21% |
| `ml/training/__init__.py` | 3 | 3 | 100.0% |
| `ml/training/train_static.py` | 50 | 190 | 26.32% |
| `nlp/__init__.py` | 8 | 8 | 100.0% |
| `nlp/grammar_rules.py` | 65 | 71 | 91.55% |
| `nlp/mock_generator.py` | 220 | 224 | 98.21% |
| `nlp/sentence_processor.py` | 54 | 62 | 87.1% |
| `nlp/sequence_buffer.py` | 80 | 85 | 94.12% |
| `nlp/token_normalizer.py` | 63 | 65 | 96.92% |
| `nlp/token_schema.py` | 33 | 33 | 100.0% |
| `nlp/vocabulary.py` | 58 | 58 | 100.0% |
| `sign_engine/__init__.py` | 10 | 10 | 100.0% |
| `sign_engine/asl_classifier.py` | 273 | 331 | 82.48% |
| `sign_engine/dynamic_recognizer.py` | 395 | 454 | 87.0% |
| `sign_engine/feature_engineering.py` | 220 | 221 | 99.55% |
| `sign_engine/gesture_trainer.py` | 99 | 108 | 91.67% |
| `sign_engine/landmark_extractor.py` | 57 | 122 | 46.72% |
| `sign_engine/sequence_buffer.py` | 176 | 182 | 96.7% |
| `sign_engine/temporal_tracker.py` | 326 | 342 | 95.32% |
| `sign_engine/video_processor.py` | 233 | 264 | 88.26% |
