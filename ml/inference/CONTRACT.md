# UNMUTE Static Sign Inference Integration Contract (Contributor 1)

**Package:** `ml/inference/`  
**Primary Class:** `ml.inference.StaticSignPredictor`  
**Model Checkpoints:** `models/asl_static_mlp.pt` (ASL, 109 dims -> 41 classes), `models/isl_static_mlp.pt` (ISL, 228 dims -> 44 classes)  
**Target Consumers:** Contributor 3 (`backend/main.py`, `nlp/token_schema.py`, `nlp/sequence_buffer.py`)

---

## 1. Python Quick Start

```python
from ml.inference import StaticSignPredictor

predictor = StaticSignPredictor(
    asl_checkpoint="models/asl_static_mlp.pt",
    isl_checkpoint="models/isl_static_mlp.pt",
    default_mode="ASL",
    confidence_threshold=0.65,
)

# Direct landmark inference
result = predictor.predict_from_landmarks(primary_landmarks, mode="ASL", top_k=5)
# Bimanual ISL inference (gracefully falls back to zero-padded 1-hand if secondary_landmarks is None)
isl_result = predictor.predict_from_landmarks(primary_landmarks, secondary_landmarks, mode="ISL")
```

---

## 2. Input Contracts & Dimension Rules

| Mode (`language`) | Expected Feature Shape | Source Pipeline | Missing 2nd Hand Behavior |
| :--- | :--- | :--- | :--- |
| `"ASL"` | `(109,)` or `(N, 109)` | `FeatureEngineer.extract_features(pts_21)` | N/A (raises `ValueError` if not 109) |
| `"ISL"` | `(228,)` or `(N, 228)` | `FeatureEngineer.extract_dual_features(p1_21, p2_21)` | Accepts `(109,)` via `adapt_single_hand_to_dual()` (zero-padded secondary + inter-hand dims) and sets `is_fallback=True` |

- Any non-finite values (`NaN`, `Inf`), empty batches, unsupported modes, or invalid feature counts raise `ValueError`.

---

## 3. Output Payload Schema (`StaticPredictionResult.to_dict()`)

```json
{
  "predicted_sign": "A",
  "raw_predicted_sign": "A",
  "confidence": 0.9124,
  "is_confident": true,
  "language": "ASL",
  "sign_type": "letter",
  "token_sign_type": "letter",
  "top_predictions": [
    { "label": "A", "confidence": 0.9124 },
    { "label": "S", "confidence": 0.0412 }
  ],
  "is_fallback": false,
  "threshold": 0.65,
  "inference_ms": 0.4215
}
```

### Confidence Thresholding Behavior ($\tau = 0.65$)
- When `confidence < threshold`:
  - `predicted_sign` is set to `"UNKNOWN"`
  - `raw_predicted_sign` still exposes the raw argmax class for diagnostic telemetry
  - `is_confident` is `false`
  - `sign_type` becomes `"unknown"` and `token_sign_type` becomes `"control"`

---

## 4. NLP `Token` Mapping (`result.to_token_dict()`)

Contributor 3's `nlp.token_schema.Token` accepts `sign_type` in `{"letter", "number", "phrase", "dynamic", "control"}`, whereas `ml.data.labels.SignType` uses `"static_phrase"` for phrase signs. `StaticPredictionResult.token_sign_type` maps `"static_phrase" -> "phrase"` and `"unknown" -> "control"` automatically:

```python
from nlp.token_schema import Token

token = Token.from_dict(result.to_token_dict())
```

---

## 5. Recommended FastAPI Endpoints (`POST /api/predict-frame`, `WS /ws/live-stream`)
- Request adds optional `language: "ASL" | "ISL"` (default `"ASL"`) and `recognition_mode: "hybrid" | "mlp" | "heuristic"` (default `"hybrid"`).
- Responses add `language`, `is_bimanual`, `is_fallback`, and `ml_prediction` (serialized `StaticPredictionResult`) while retaining existing `predicted_sign`, `confidence`, `is_stable`, `sign_type`, `top_predictions`, `landmarks`, and `bbox` fields.
