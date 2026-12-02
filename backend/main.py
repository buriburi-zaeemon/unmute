"""
FastAPI Backend Application for Sign Language Translator.
Provides REST and WebSocket endpoints for real-time webcam inference,
asynchronous video file processing, subtitle export, custom gesture training, and dictionary access.
"""

from typing import Dict, Any, List, Optional, Tuple, Union
import os
import sys
import uuid
import base64
import binascii
import math
import asyncio
import threading
import json
import cv2
import numpy as np
import time

# Ensure sign_language_translator root is on sys.path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from fastapi import FastAPI, File, UploadFile, WebSocket, WebSocketDisconnect, Query, HTTPException, BackgroundTasks
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from sign_engine.landmark_extractor import LandmarkExtractor, HandResult
from sign_engine.feature_engineering import FeatureEngineer
from sign_engine.asl_classifier import ASLClassifier, RecognitionResult
from sign_engine.temporal_tracker import TemporalGestureTracker
from sign_engine.gesture_trainer import GestureTrainer
from sign_engine.video_processor import VideoProcessor, VideoProcessingResult
from ml.inference import StaticSignPredictor, TemporalHysteresisSmoother
from nlp import Token, SequenceBuffer, SentenceProcessor

# Initialize FastAPI App
app = FastAPI(
    title="Sign Language Translator API",
    description="Real-time ASL fingerspelling & dynamic gesture recognition API with dual camera/video input.",
    version="1.0.0",
)

# Enable CORS for development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Directories
UPLOADS_DIR = os.path.join(BASE_DIR, "uploads")
STATIC_DIR = os.path.join(BASE_DIR, "static")
os.makedirs(UPLOADS_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)

# Mount static folder
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# Core Engine Instances
extractor = LandmarkExtractor()
dual_extractor = LandmarkExtractor(max_num_hands=2)
classifier = ASLClassifier()
gesture_trainer = GestureTrainer()
feature_engineer = FeatureEngineer()
sentence_processor = SentenceProcessor()
try:
    static_predictor: Optional[StaticSignPredictor] = StaticSignPredictor()
except Exception:
    static_predictor = None

try:
    from sign_engine import BoundarySequenceBuffer, DynamicModelLoader, DynamicRecognizer
    dynamic_model_loader: Optional[DynamicModelLoader] = DynamicModelLoader(warmup=True)
except Exception:
    BoundarySequenceBuffer = None  # type: ignore[assignment,misc]
    DynamicModelLoader = None  # type: ignore[assignment,misc]
    DynamicRecognizer = None  # type: ignore[assignment,misc]
    dynamic_model_loader = None

video_processor = VideoProcessor(
    landmark_extractor=extractor,
    classifier=classifier,
    gesture_trainer=gesture_trainer,
    dual_extractor=dual_extractor,
    static_predictor=static_predictor,
    dynamic_model_loader=dynamic_model_loader,
)

# Video Processing Jobs in-memory registry
video_jobs: Dict[str, Dict[str, Any]] = {}
video_jobs_lock = threading.Lock()


# Pydantic Request Models
class FramePredictRequest(BaseModel):
    image_base64: str
    include_landmarks: bool = True
    session_id: Optional[str] = None
    language: str = "ASL"
    recognition_mode: str = "hybrid"


VALID_RECOGNITION_MODES = ("hybrid", "mlp", "heuristic")


def _normalize_language(language: Optional[str]) -> str:
    lang = (language or "ASL").strip().upper()
    if lang not in ("ASL", "ISL"):
        raise ValueError(f"Unsupported language '{language}'. Expected 'ASL' or 'ISL'.")
    return lang


def _normalize_recognition_mode(recognition_mode: Optional[str]) -> str:
    mode = (recognition_mode or "hybrid").strip().lower()
    if mode not in VALID_RECOGNITION_MODES:
        raise ValueError(
            f"Unsupported recognition_mode '{recognition_mode}'. Expected one of {VALID_RECOGNITION_MODES}."
        )
    return mode


class CustomGestureRequest(BaseModel):
    gesture_name: str
    landmarks_batch: List[List[List[float]]]


class ProcessSequenceRequest(BaseModel):
    tokens: List[Union[str, Dict[str, Any]]]
    language: str = "ASL"


class SessionSequenceClearRequest(BaseModel):
    session_id: Optional[str] = None
    language: Optional[str] = None


_SEQUENCE_SIGN_TYPE_ALIASES: Dict[str, str] = {
    "alphabet": "letter",
    "static_phrase": "phrase",
    "custom": "phrase",
    "unknown": "control",
}


def _coerce_sequence_token(item: Union[str, Token, Dict[str, Any]], language: str) -> Optional[Token]:
    """Convert raw string, Token, or predictor token dict into a normalized NLP Token."""
    if isinstance(item, Token):
        raw_token = Token(
            text=item.text,
            confidence=item.confidence,
            language=language,
            sign_type=item.sign_type,
            timestamp=item.timestamp,
        )
    elif isinstance(item, dict):
        raw_text = item.get("text")
        if raw_text is None:
            raw_text = item.get("predicted_sign", "")
        text = str(raw_text).strip().upper()
        if not text or text == "UNKNOWN":
            return None

        raw_conf = item.get("confidence")
        if raw_conf is None:
            raw_conf = 1.0
        try:
            confidence = float(raw_conf)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid token confidence '{raw_conf}'.") from exc
        if not math.isfinite(confidence):
            raise ValueError("Token confidence must be a finite number.")

        raw_sign_type = item.get("sign_type")
        if raw_sign_type is None:
            raw_sign_type = item.get("token_sign_type", "letter")
        sign_type_clean = str(raw_sign_type).strip().lower()
        sign_type = _SEQUENCE_SIGN_TYPE_ALIASES.get(sign_type_clean, sign_type_clean)

        raw_ts = item.get("timestamp")
        if raw_ts is None:
            raw_ts = time.time()
        try:
            timestamp = float(raw_ts)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid token timestamp '{raw_ts}'.") from exc
        if not math.isfinite(timestamp):
            raise ValueError("Token timestamp must be a finite number.")

        raw_token = Token(
            text=text,
            confidence=confidence,
            language=language,
            sign_type=sign_type,
            timestamp=timestamp,
        )
    elif isinstance(item, str):
        text = item.strip().upper()
        if not text or text == "UNKNOWN":
            return None
        raw_token = Token(text=text, confidence=1.0, language=language)
    else:
        raise ValueError(f"Unsupported token payload type: {type(item).__name__}")

    if raw_token.text in ("", "UNKNOWN"):
        return None
    return sentence_processor.normalizer.normalize_token(raw_token)


# Complete ASL Dictionary Data with authoritative anatomical guidance
ASL_DICTIONARY_DATA = [
    # Alphabets A - Z
    {"sign": "A", "category": "Alphabet", "description": "Form a closed fist with all four fingers curled tightly into the palm, with the thumb extended straight upright alongside the index finger's outer knuckle.", "tips": "Keep thumb vertical along the side of the fist; do not tuck it over the front."},
    {"sign": "B", "category": "Alphabet", "description": "Extend all four fingers straight upward pressed firmly together, with the thumb folded flat across the center of the palm.", "tips": "Keep all four fingers upright and touching; thumb rests horizontally across palm."},
    {"sign": "C", "category": "Alphabet", "description": "Curve all four fingers and thumb into a smooth semi-circular 'C' shape with an open aperture, resembling holding a round cup.", "tips": "Maintain a clear curved arc between thumb and fingers."},
    {"sign": "D", "category": "Alphabet", "description": "Extend the index finger straight upward while the middle, ring, and pinky fingers curl downward to touch the tip of the thumb, forming a circular base loop.", "tips": "Only index points straight up; other 3 fingers touch thumb tip."},
    {"sign": "E", "category": "Alphabet", "description": "Curl all four fingers downward tightly so the fingertip pads rest directly on top of the tucked thumb pad, with knuckles bent.", "tips": "Thumb is held flat underneath the curled fingertip pads."},
    {"sign": "F", "category": "Alphabet", "description": "Touch the tips of the index finger and thumb together in a circular pinch, while extending the middle, ring, and pinky fingers straight upward spread apart.", "tips": "Thumb and index form a circle; remaining 3 fingers point up."},
    {"sign": "G", "category": "Alphabet", "description": "Extend the index finger and thumb parallel pointing horizontally sideways with knuckles facing outward, while the middle, ring, and pinky fingers are curled into the palm.", "tips": "Index and thumb point sideways horizontally like a parallel gauge."},
    {"sign": "H", "category": "Alphabet", "description": "Extend the index and middle fingers together pointing horizontally sideways pressed against each other, with thumb tucked and remaining fingers curled.", "tips": "Two parallel fingers pointing sideways horizontally."},
    {"sign": "I", "category": "Alphabet", "description": "Extend the pinky finger straight upward from a closed fist, with the thumb folded across the middle joints of the curled fingers.", "tips": "Only pinky extended upright; other four digits folded tight."},
    {"sign": "J", "category": "Alphabet", "description": "Extend the pinky finger upright from a closed fist, then trace a curving 'J' hook motion downward and upward in the air using a wrist pivot.", "tips": "Dynamic motion: trace the shape of letter J in the air with pinky."},
    {"sign": "K", "category": "Alphabet", "description": "Extend the index finger straight up and middle finger angled forward at 45°, with the thumb extended upward so its pad rests directly between the index and middle knuckles.", "tips": "Thumb pad rests against the first knuckle of the middle finger."},
    {"sign": "L", "category": "Alphabet", "description": "Extend the thumb and index finger fully at a perpendicular 90-degree right angle, while the middle, ring, and pinky fingers remain curled into the palm.", "tips": "Forms an unmistakable 'L' right angle with thumb and index."},
    {"sign": "M", "category": "Alphabet", "description": "Fold the index, middle, and ring fingers over the thumb so the thumb tip protrudes beneath the pinky knuckle, forming three visible knuckle mounds.", "tips": "Three fingers drape over top of the tucked thumb."},
    {"sign": "N", "category": "Alphabet", "description": "Fold the index and middle fingers over the thumb so the thumb tip protrudes between the middle and ring fingers, forming two visible knuckle mounds.", "tips": "Two fingers drape over top of the tucked thumb."},
    {"sign": "O", "category": "Alphabet", "description": "Curve all four fingers and thumb inward so all five fingertips meet touching in a closed round 'O' circle.", "tips": "All fingertips touch thumb tip forming a complete circle."},
    {"sign": "P", "category": "Alphabet", "description": "Extend the index finger forward horizontally and middle finger straight downward at a 90-degree angle, with the thumb tip placed against the middle finger's first knuckle joint.", "tips": "Hand oriented downward with index pointing forward and middle pointing down."},
    {"sign": "Q", "category": "Alphabet", "description": "Extend the index finger and thumb parallel pointing straight downward toward the ground, with the middle, ring, and pinky fingers curled tightly into the palm.", "tips": "Downward-pointing parallel pinch shape with fingers facing the ground."},
    {"sign": "R", "category": "Alphabet", "description": "Extend the index and middle fingers straight upward and cross the index finger over the front of the middle finger.", "tips": "Index and middle fingers crossed tightly upright."},
    {"sign": "S", "category": "Alphabet", "description": "Form a tight fist with all four fingers curled into the palm, folding the thumb horizontally across the front of the middle finger knuckles.", "tips": "Thumb wraps horizontally over the front of the clenched fingers."},
    {"sign": "T", "category": "Alphabet", "description": "Form a fist with the thumb tucked between the index and middle fingers, so the thumb tip pokes upward between the first two knuckles.", "tips": "Thumb pokes up between index and middle fingers."},
    {"sign": "U", "category": "Alphabet", "description": "Extend the index and middle fingers straight upward pressed firmly together side-by-side, with thumb folded across the ring and pinky fingers.", "tips": "Two fingers upright and touching; thumb holds remaining fingers closed."},
    {"sign": "V", "category": "Alphabet", "description": "Extend the index and middle fingers straight upward spread apart in a symmetrical open 'V' shape, with thumb holding ring and pinky fingers curled.", "tips": "Index and middle fingers spread apart forming a 'V' shape."},
    {"sign": "W", "category": "Alphabet", "description": "Extend the index, middle, and ring fingers straight upward spread evenly apart, with the thumb holding down the pinky tip across the palm.", "tips": "Three upright spread fingers; thumb clasps pinky."},
    {"sign": "X", "category": "Alphabet", "description": "Curl the middle, ring, and pinky fingers into a fist, while bending the index finger at its middle joint into a distinct curved hook shape.", "tips": "Hooked index finger pointing upward."},
    {"sign": "Y", "category": "Alphabet", "description": "Extend the thumb and pinky finger fully outward in opposite directions, while curling the index, middle, and ring fingers tightly into the palm.", "tips": "Thumb and pinky spread wide horizontally; middle three fingers curled."},
    {"sign": "Z", "category": "Alphabet", "description": "Extend the index finger from a closed fist, then draw the three-stroke 'Z' zigzag pattern in the air from left to right.", "tips": "Dynamic motion: trace letter Z in the air with index fingertip."},

    # Numbers 0 - 9
    {"sign": "0", "category": "Number", "description": "Curve all fingers and thumb into a closed oval shape where all fingertips touch the thumb pad.", "tips": "Identical to letter O."},
    {"sign": "1", "category": "Number", "description": "Extend index finger straight up with palm facing inward/forward, other fingers held down by thumb.", "tips": "Single index finger pointing up."},
    {"sign": "2", "category": "Number", "description": "Extend index and middle fingers spread apart in a 'V' with palm facing inward.", "tips": "Two fingers extended upright."},
    {"sign": "3", "category": "Number", "description": "Extend thumb, index, and middle fingers spread apart, with ring and pinky curled into palm.", "tips": "Thumb, index, and middle extended."},
    {"sign": "4", "category": "Number", "description": "Extend index, middle, ring, and pinky fingers upright spread apart, with thumb tucked across palm.", "tips": "Four upright fingers spread."},
    {"sign": "5", "category": "Number", "description": "Extend all five fingers and thumb fully upright and spread wide apart facing outward.", "tips": "Open 5-finger spread hand."},
    {"sign": "6", "category": "Number", "description": "Touch the tip of the pinky finger to the tip of the thumb, with index, middle, and ring fingers extended upward.", "tips": "Thumb and pinky touch; other 3 fingers up."},
    {"sign": "7", "category": "Number", "description": "Touch the tip of the ring finger to the tip of the thumb, with index, middle, and pinky fingers extended upward.", "tips": "Thumb and ring finger touch."},
    {"sign": "8", "category": "Number", "description": "Touch the tip of the middle finger to the tip of the thumb, with index, ring, and pinky fingers extended upward.", "tips": "Thumb and middle finger touch."},
    {"sign": "9", "category": "Number", "description": "Touch the tip of the index finger to the tip of the thumb, with middle, ring, and pinky fingers extended upward.", "tips": "Thumb and index touch (resembles 'F')."},

    # Common Phrases
    {"sign": "HELLO", "category": "Phrase", "description": "Open flat hand starts with fingertips near the temple and moves outward in a graceful salute or wave.", "tips": "Dynamic motion: salute/wave outward from forehead."},
    {"sign": "THANK YOU", "category": "Phrase", "description": "Flat open hand starts with fingertips touching the chin/lips, then extends forward and downward toward the recipient.", "tips": "Dynamic motion: fingertips move from chin outward toward person."},
    {"sign": "YES", "category": "Phrase", "description": "Form a closed fist and tilt it forward and back at the wrist twice, mimicking a nodding head.", "tips": "Dynamic motion: nod fist up and down twice."},
    {"sign": "NO", "category": "Phrase", "description": "Snap the index and middle fingertips together against the thumb pad in a quick pinching closure.", "tips": "Dynamic motion: quick snap of index+middle onto thumb."},
    {"sign": "PLEASE", "category": "Phrase", "description": "Place the flat open palm over the center of the chest and rotate in a smooth, clockwise circle.", "tips": "Dynamic motion: gentle circular motion on chest."},
    {"sign": "I LOVE YOU", "category": "Phrase", "description": "Simultaneously extend the thumb, index finger, and pinky finger while curling the middle and ring fingers into the palm.", "tips": "Universal ASL symbol combining the handshapes for letters I, L, and Y."},
    {"sign": "PEACE", "category": "Phrase", "description": "Extend index and middle fingers straight upward spread apart in an open 'V' shape.", "tips": "Victory / Peace shape with palm facing forward."},
    {"sign": "OKAY", "category": "Phrase", "description": "Touch index fingertip and thumb tip in a circle, with middle, ring, and pinky fingers extended straight upward.", "tips": "Standard OK handshape."},
    {"sign": "THUMBS UP", "category": "Phrase", "description": "Form a closed fist with the thumb extended straight upward above the knuckles.", "tips": "Thumb pointing straight up; signifies approval, good, or agreement."},
    {"sign": "THUMBS DOWN", "category": "Phrase", "description": "Form a closed fist with the thumb extended straight downward toward the ground.", "tips": "Thumb pointing straight down; signifies disapproval or bad."},
    {"sign": "STOP", "category": "Phrase", "description": "Hold the flat open hand upright with fingers straight and palm facing directly outward toward the viewer.", "tips": "Flat palm facing forward signaling halt."},
]


# Root route - Serves Web UI
@app.get("/")
async def root():
    index_file = os.path.join(STATIC_DIR, "index.html")
    if os.path.exists(index_file):
        return FileResponse(index_file)
    return {"status": "ok", "message": "Sign Language Translator API is running. UI located at /static/index.html"}


# System Health & Info
@app.get("/api/status")
async def get_status():
    return {
        "status": "online",
        "service": "Sign Language Translator",
        "version": "1.0.0",
        "supported_languages": ["ASL", "ISL"],
        "ml_models_loaded": {
            "asl_mlp": bool(static_predictor and static_predictor.is_loaded("ASL")),
            "isl_mlp": bool(static_predictor and static_predictor.is_loaded("ISL")),
            "asl_dynamic_lstm": bool(dynamic_model_loader and dynamic_model_loader.is_loaded("ASL")),
            "isl_dynamic_lstm": bool(dynamic_model_loader and dynamic_model_loader.is_loaded("ISL")),
        },
        "custom_gestures_count": len(gesture_trainer.get_registered_gestures()),
        "dictionary_size": len(ASL_DICTIONARY_DATA),
        "supported_video_formats": ["mp4", "webm", "mov", "avi"],
    }


# Session temporal trackers, hysteresis smoothers, dynamic recognizers & NLP sequence buffers
session_state_lock = threading.Lock()
session_trackers: Dict[str, Tuple[TemporalGestureTracker, float]] = {}
session_smoothers: Dict[str, Tuple[TemporalHysteresisSmoother, float]] = {}
session_dynamic_recognizers: Dict[str, Tuple[Any, float]] = {}
session_sequence_buffers: Dict[str, Tuple[Any, float]] = {}


def _prune_expired_sessions(registry: Dict[str, Tuple[Any, float]], now: float, ttl_seconds: float = 300.0) -> None:
    expired = [s for s, (_, last_seen) in registry.items() if now - last_seen > ttl_seconds]
    for s in expired:
        registry.pop(s, None)


def get_session_tracker(session_id: str) -> TemporalGestureTracker:
    now = time.time()
    with session_state_lock:
        _prune_expired_sessions(session_trackers, now)
        if session_id not in session_trackers:
            session_trackers[session_id] = (TemporalGestureTracker(window_size=36, cooldown_seconds=0.8), now)
        tracker, _ = session_trackers[session_id]
        session_trackers[session_id] = (tracker, now)
        return tracker


def get_session_smoother(session_id: str) -> TemporalHysteresisSmoother:
    now = time.time()
    with session_state_lock:
        _prune_expired_sessions(session_smoothers, now)
        if session_id not in session_smoothers:
            session_smoothers[session_id] = (TemporalHysteresisSmoother(), now)
        smoother, _ = session_smoothers[session_id]
        session_smoothers[session_id] = (smoother, now)
        return smoother


def get_session_dynamic_recognizer(
    session_id: str,
    language: str = "ASL",
    temporal_tracker: Optional[TemporalGestureTracker] = None,
) -> Optional[Any]:
    if DynamicRecognizer is None or dynamic_model_loader is None:
        return None
    now = time.time()
    tracker = temporal_tracker or get_session_tracker(session_id)
    with session_state_lock:
        _prune_expired_sessions(session_dynamic_recognizers, now)
        if session_id not in session_dynamic_recognizers:
            recognizer = DynamicRecognizer(
                model_loader=dynamic_model_loader,
                language=language,
                temporal_tracker=tracker,
                feature_engineer=feature_engineer,
            )
            session_dynamic_recognizers[session_id] = (recognizer, now)
        recognizer, _ = session_dynamic_recognizers[session_id]
        if recognizer.language != language:
            recognizer.set_language(language)
        session_dynamic_recognizers[session_id] = (recognizer, now)
        return recognizer


def _create_live_sequence_buffer(language: str = "ASL") -> Any:
    if BoundarySequenceBuffer is not None:
        return BoundarySequenceBuffer(
            language=language,
            confidence_threshold=0.50,
            deduplication_window=1.0,
            strict_lexicon_check=False,
        )
    return SequenceBuffer(
        language=language,
        confidence_threshold=0.50,
        deduplication_window=1.0,
        strict_lexicon_check=False,
    )


def get_session_sequence_buffer(session_id: str, language: str = "ASL") -> Any:
    now = time.time()
    with session_state_lock:
        _prune_expired_sessions(session_sequence_buffers, now)
        if session_id not in session_sequence_buffers:
            session_sequence_buffers[session_id] = (_create_live_sequence_buffer(language), now)
        seq_buf, _ = session_sequence_buffers[session_id]
        if seq_buf.language != language:
            seq_buf.set_language(language)
        session_sequence_buffers[session_id] = (seq_buf, now)
        return seq_buf


def _sync_sequence_buffer(
    sequence_buffer: Optional[Any],
    rec_result: Optional[RecognitionResult],
    language: str,
) -> Dict[str, Any]:
    """Update sequence buffer with stable recognition output and return NLP sentence state."""
    if sequence_buffer is None:
        return {}

    with session_state_lock:
        if sequence_buffer.language != language:
            sequence_buffer.set_language(language)

        if rec_result is not None and rec_result.is_stable:
            sign = str(rec_result.predicted_sign or "").strip().upper()
            if sign == "CLEAR":
                sequence_buffer.clear()
            elif sign == "BACKSPACE":
                sequence_buffer.pop_last()
            elif sign not in ("", "UNKNOWN", "SPACE"):
                raw_type = str(rec_result.sign_type or "letter").strip().lower()
                mapped_type = _SEQUENCE_SIGN_TYPE_ALIASES.get(raw_type, raw_type)
                token = Token(
                    text=sign,
                    confidence=float(rec_result.confidence),
                    language=language,
                    sign_type=mapped_type,
                )
                sequence_buffer.add_token(token)

        serialized_tokens = [tok.to_dict() for tok in sequence_buffer.get_tokens()]
        return {
            "token_sequence": serialized_tokens,
            "sequence_tokens": serialized_tokens,
            "sequence_texts": sequence_buffer.get_token_texts(),
            "processed_sentence": sentence_processor.process_buffer(sequence_buffer),
        }


def _infer_frame_sign(
    img: np.ndarray,
    temporal_tracker: TemporalGestureTracker,
    frame_classifier: ASLClassifier,
    language: str = "ASL",
    recognition_mode: str = "hybrid",
    include_landmarks: bool = True,
    smoother: Optional[TemporalHysteresisSmoother] = None,
    sequence_buffer: Optional[Any] = None,
    dynamic_recognizer: Optional[Any] = None,
) -> Dict[str, Any]:
    """Unified single-frame and dual-hand inference pipeline shared by REST and WebSocket endpoints."""
    active_extractor = dual_extractor if language == "ISL" else extractor
    hand_result = active_extractor.extract(img)

    if not hand_result.has_hands:
        if dynamic_recognizer is not None:
            dynamic_recognizer.reset()
        else:
            temporal_tracker.clear()
        frame_classifier.reset_buffer()
        state_cleared = smoother.record_missing_hand() if smoother is not None else True
        no_hand_payload: Dict[str, Any] = {
            "has_hands": False,
            "predicted_sign": None,
            "confidence": 0.0,
            "is_stable": False,
            "language": language,
            "recognition_mode": recognition_mode,
            "is_bimanual": False,
            "is_fallback": False,
            "hands_count": 0,
            "smoother_reset": state_cleared,
            "dynamic_prediction": None,
            "hands": [],
        }
        no_hand_payload.update(_sync_sequence_buffer(sequence_buffer, None, language))
        return no_hand_payload

    primary_hand = hand_result.hands[0]
    secondary_hand = hand_result.hands[1] if len(hand_result.hands) > 1 else None
    feats = feature_engineer.extract_features(primary_hand.landmarks)

    ml_prediction: Optional[Dict[str, Any]] = None
    is_bimanual = False
    is_fallback = False
    inference_ms = 0.0
    dual_feats = None

    if language == "ISL":
        dual_feats = feature_engineer.extract_dual_features(
            primary_hand.landmarks,
            secondary_hand.landmarks if secondary_hand else None,
        )
        is_bimanual = dual_feats.is_bimanual
        is_fallback = not is_bimanual
        if recognition_mode != "heuristic" and static_predictor and static_predictor.is_loaded("ISL"):
            ml_res = static_predictor.predict(dual_feats.feature_vector, mode="ISL")
            ml_res.is_fallback = is_fallback
            ml_prediction = ml_res.to_dict()
            inference_ms = ml_res.inference_ms
    elif recognition_mode != "heuristic" and static_predictor and static_predictor.is_loaded("ASL"):
        ml_res = static_predictor.predict(feats.feature_vector, mode="ASL")
        ml_prediction = ml_res.to_dict()
        inference_ms = ml_res.inference_ms

    dyn_res = None
    if dynamic_recognizer is not None:
        dyn_res = dynamic_recognizer.update(
            primary_hand.landmarks,
            secondary_landmarks=secondary_hand.landmarks if secondary_hand else None,
            language=language,
            precomputed_features=feats,
            precomputed_feature_vector=(
                dual_feats.feature_vector if dual_feats is not None else feats.feature_vector
            ),
        )
        dyn_sign = dyn_res.predicted_sign if (dyn_res.is_stable and dyn_res.source == "heuristic_fallback") else None
    else:
        dyn_sign = temporal_tracker.update(
            primary_hand.landmarks,
            feats.finger_extensions,
            feats.fingertip_distances["thumb_index"],
        )
    dyn_likelihoods = temporal_tracker.get_dynamic_likelihoods()
    dynamic_prediction = dyn_res.to_dict() if dyn_res is not None else None

    custom_pred = gesture_trainer.predict_custom(feats)
    if custom_pred:
        pred_sign, conf = custom_pred
        rec_result = RecognitionResult(
            predicted_sign=pred_sign,
            confidence=conf,
            is_stable=True,
            top_predictions=[{"label": pred_sign, "confidence": conf}],
            sign_type="custom",
            handedness=primary_hand.handedness,
        )
    elif (
        recognition_mode != "heuristic"
        and dyn_res is not None
        and dyn_res.is_stable
        and dyn_res.source == "lstm"
        and dyn_res.predicted_sign
    ):
        rec_result = RecognitionResult(
            predicted_sign=dyn_res.predicted_sign,
            confidence=float(dyn_res.confidence),
            is_stable=True,
            top_predictions=dyn_res.top_predictions,
            sign_type="dynamic",
            handedness=primary_hand.handedness,
        )
        inference_ms = max(inference_ms, float(dyn_res.inference_ms))
    elif (language == "ISL" or recognition_mode == "mlp") and ml_prediction is not None:
        raw_ml_label = ml_prediction["raw_predicted_sign"]
        raw_ml_conf = float(ml_prediction["confidence"])
        if smoother is not None:
            smooth_label, smooth_conf, smooth_stable = smoother.update(raw_ml_label, raw_ml_conf)
        else:
            smooth_label = ml_prediction["predicted_sign"]
            smooth_conf = raw_ml_conf
            smooth_stable = bool(ml_prediction["is_confident"])

        rec_result = RecognitionResult(
            predicted_sign=smooth_label,
            confidence=smooth_conf,
            is_stable=smooth_stable,
            top_predictions=ml_prediction["top_predictions"],
            sign_type="control" if smooth_label == "UNKNOWN" else ml_prediction["token_sign_type"],
            handedness=primary_hand.handedness,
        )
    else:
        rec_result = frame_classifier.classify_hand(
            primary_hand,
            dynamic_sign=dyn_sign,
            dynamic_likelihoods=dyn_likelihoods,
            precomputed_features=feats,
        )

    response_data: Dict[str, Any] = {
        "has_hands": True,
        "predicted_sign": rec_result.predicted_sign,
        "confidence": rec_result.confidence,
        "is_stable": rec_result.is_stable,
        "sign_type": rec_result.sign_type,
        "handedness": rec_result.handedness,
        "language": language,
        "recognition_mode": recognition_mode,
        "is_bimanual": is_bimanual,
        "is_fallback": is_fallback,
        "hands_count": len(hand_result.hands),
        "inference_ms": inference_ms,
        "ml_prediction": ml_prediction,
        "dynamic_prediction": dynamic_prediction,
        "top_predictions": [
            {
                "label": p.label if hasattr(p, "label") else p["label"],
                "confidence": p.confidence if hasattr(p, "confidence") else p["confidence"],
            }
            for p in rec_result.top_predictions
        ],
        "finger_extensions": feats.finger_extensions,
        "bbox": primary_hand.bbox,
        "landmarks": primary_hand.landmarks if include_landmarks else [],
    }
    if include_landmarks and secondary_hand is not None:
        response_data["secondary_landmarks"] = secondary_hand.landmarks

    response_data.update(_sync_sequence_buffer(sequence_buffer, rec_result, language))
    return response_data


# REST Frame Inference Endpoint
@app.post("/api/predict-frame")
async def predict_frame(payload: FramePredictRequest):
    try:
        try:
            lang = _normalize_language(payload.language)
            rec_mode = _normalize_recognition_mode(payload.recognition_mode)
        except ValueError as val_err:
            raise HTTPException(status_code=400, detail=str(val_err))

        # Decode base64 image with strict format validation
        raw_b64 = payload.image_base64.strip()
        if "," in raw_b64:
            raw_b64 = raw_b64.split(",", 1)[1]
        if not raw_b64:
            raise HTTPException(status_code=400, detail="Empty base64 image payload")
        try:
            img_bytes = base64.b64decode(raw_b64, validate=True)
        except (binascii.Error, ValueError):
            raise HTTPException(status_code=400, detail="Invalid base64 image payload")
        np_arr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        if img is None:
            raise HTTPException(status_code=400, detail="Invalid image payload")

        sess_id = payload.session_id or "default_rest_session"
        temporal_tracker = get_session_tracker(sess_id)
        session_smoother = get_session_smoother(sess_id)
        session_seq_buf = get_session_sequence_buffer(sess_id, language=lang)
        session_dyn_rec = get_session_dynamic_recognizer(
            sess_id,
            language=lang,
            temporal_tracker=temporal_tracker,
        )
        return _infer_frame_sign(
            img=img,
            temporal_tracker=temporal_tracker,
            frame_classifier=classifier,
            language=lang,
            recognition_mode=rec_mode,
            include_landmarks=payload.include_landmarks,
            smoother=session_smoother,
            sequence_buffer=session_seq_buf,
            dynamic_recognizer=session_dyn_rec,
        )

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# WebSocket Live Stream for ultra-low latency webcam translation
@app.websocket("/ws/live-stream")
async def websocket_live_stream(websocket: WebSocket):
    await websocket.accept()
    temporal_tracker = TemporalGestureTracker(window_size=36, cooldown_seconds=0.8)
    session_classifier = ASLClassifier(stability_threshold=2)
    session_smoother = TemporalHysteresisSmoother()
    session_language = "ASL"
    session_mode = "hybrid"
    session_sequence_buffer = _create_live_sequence_buffer(language=session_language)
    session_dynamic_recognizer = (
        DynamicRecognizer(
            model_loader=dynamic_model_loader,
            language=session_language,
            temporal_tracker=temporal_tracker,
            feature_engineer=feature_engineer,
        )
        if DynamicRecognizer is not None and dynamic_model_loader is not None
        else None
    )

    try:
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break

            img_bytes = message.get("bytes")
            if not img_bytes:
                text_data = message.get("text")
                if text_data:
                    try:
                        req = json.loads(text_data)
                        if "language" in req:
                            new_lang = _normalize_language(req.get("language"))
                            if new_lang != session_language:
                                session_smoother.reset()
                                session_sequence_buffer.set_language(new_lang)
                                if session_dynamic_recognizer is not None:
                                    session_dynamic_recognizer.set_language(new_lang)
                            session_language = new_lang
                        if "recognition_mode" in req:
                            session_mode = _normalize_recognition_mode(req.get("recognition_mode"))
                        if req.get("type") == "clear_sequence" or req.get("action") == "clear_sequence":
                            session_sequence_buffer.clear()
                            if session_dynamic_recognizer is not None:
                                session_dynamic_recognizer.reset()
                            await websocket.send_json({
                                "type": "sequence_cleared",
                                "language": session_language,
                                "token_sequence": [],
                                "sequence_tokens": [],
                                "sequence_texts": [],
                                "processed_sentence": "",
                            })
                            continue
                        raw_b64 = req.get("image_base64", "")
                        if raw_b64:
                            if "," in raw_b64:
                                raw_b64 = raw_b64.split(",")[1]
                            img_bytes = base64.b64decode(raw_b64)
                        elif req.get("type") == "config" or "language" in req or "recognition_mode" in req:
                            await websocket.send_json({
                                "type": "config_ack",
                                "language": session_language,
                                "recognition_mode": session_mode,
                            })
                            continue
                    except ValueError as val_err:
                        await websocket.send_json({"has_hands": False, "error": str(val_err)})
                        continue
                    except Exception:
                        continue

            if not img_bytes:
                continue

            np_arr = np.frombuffer(img_bytes, np.uint8)
            img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            if img is None:
                await websocket.send_json({"has_hands": False, "error": "Invalid frame"})
                continue

            # Run in worker thread so event loop remains unblocked
            res_payload = await asyncio.to_thread(
                _infer_frame_sign,
                img,
                temporal_tracker,
                session_classifier,
                session_language,
                session_mode,
                True,
                session_smoother,
                session_sequence_buffer,
                session_dynamic_recognizer,
            )
            await websocket.send_json(res_payload)

    except WebSocketDisconnect:
        pass
    except Exception as e:
        try:
            await websocket.send_json({"error": str(e)})
        except Exception:
            pass


# Video File Upload and Processing Endpoints
def _async_process_video_job(job_id: str, file_path: str, language: str = "ASL"):
    """Background worker for video translation job."""
    try:
        def on_progress(pct: float, msg: str):
            with video_jobs_lock:
                if job_id in video_jobs:
                    video_jobs[job_id]["progress"] = round(pct, 1)
                    video_jobs[job_id]["status_message"] = msg

        result = video_processor.process_video(
            file_path,
            output_annotated_video=False,
            progress_callback=on_progress,
            language=language,
        )

        segments_data = [
            {
                "index": s.index,
                "start_time": s.start_time,
                "end_time": s.end_time,
                "start_time_srt": s.start_time_srt,
                "end_time_srt": s.end_time_srt,
                "text": s.text,
                "confidence": s.confidence,
                "sign_type": s.sign_type,
            }
            for s in result.segments
        ]

        with video_jobs_lock:
            video_jobs[job_id]["status"] = "completed"
            video_jobs[job_id]["progress"] = 100.0
            video_jobs[job_id]["status_message"] = "Processing complete!"
            video_jobs[job_id]["result"] = {
                "video_id": result.video_id,
                "language": language,
                "duration_seconds": result.duration_seconds,
                "total_frames": result.total_frames,
                "fps": result.fps,
                "segments": segments_data,
                "full_transcript": result.full_transcript,
                "srt_content": result.srt_content,
                "vtt_content": result.vtt_content,
            }

    except Exception as e:
        with video_jobs_lock:
            if job_id in video_jobs:
                video_jobs[job_id]["status"] = "failed"
                video_jobs[job_id]["error"] = str(e)
                video_jobs[job_id]["status_message"] = f"Error: {str(e)}"


@app.post("/api/upload-video")
async def upload_video(file: UploadFile = File(...), language: str = "ASL"):
    try:
        lang = _normalize_language(language)
    except ValueError as val_err:
        raise HTTPException(status_code=400, detail=str(val_err))

    filename = file.filename or "uploaded_video.mp4"
    ext = filename.split(".")[-1].lower()
    if ext not in ("mp4", "webm", "mov", "avi", "mkv"):
        raise HTTPException(status_code=400, detail=f"Unsupported format .{ext}. Supported: mp4, webm, mov, avi")

    job_id = str(uuid.uuid4())
    saved_filename = f"{job_id}_{filename}"
    saved_path = os.path.join(UPLOADS_DIR, saved_filename)

    # Save uploaded file asynchronously
    contents = await file.read()
    with open(saved_path, "wb") as f:
        f.write(contents)

    # Register job thread-safely
    with video_jobs_lock:
        video_jobs[job_id] = {
            "job_id": job_id,
            "original_filename": filename,
            "saved_path": saved_path,
            "language": lang,
            "status": "processing",
            "progress": 0.0,
            "status_message": "Queued for processing...",
            "created_at": time.time(),
            "result": None,
        }

    # Start background processing thread
    t = threading.Thread(target=_async_process_video_job, args=(job_id, saved_path, lang), daemon=True)
    t.start()

    return {
        "job_id": job_id,
        "filename": filename,
        "language": lang,
        "status": "processing",
        "message": "Video successfully uploaded and processing started.",
    }


@app.get("/api/video-status/{job_id}")
async def get_video_status(job_id: str):
    with video_jobs_lock:
        job = video_jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        return {
            "job_id": job_id,
            "status": job["status"],
            "progress": job["progress"],
            "status_message": job["status_message"],
            "error": job.get("error"),
        }


@app.get("/api/video-result/{job_id}")
async def get_video_result(job_id: str):
    with video_jobs_lock:
        job = video_jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        if job["status"] == "processing":
            return {"job_id": job_id, "status": "processing", "progress": job["progress"]}
        if job["status"] == "failed":
            raise HTTPException(status_code=500, detail=job.get("error", "Processing failed"))
        return job["result"]


@app.get("/api/video-file/{job_id}")
async def stream_video_file(job_id: str):
    with video_jobs_lock:
        job = video_jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="Job not found")
        file_path = job["saved_path"]

    if not os.path.exists(file_path):
        raise HTTPException(status_code=404, detail="Video file not found on disk")

    ext = os.path.splitext(file_path)[1].lower().replace(".", "")
    media_type = f"video/{ext}" if ext in ("mp4", "webm") else "application/octet-stream"
    return FileResponse(file_path, media_type=media_type)


@app.get("/api/export-subtitles/{job_id}")
async def export_subtitles(job_id: str, format: str = Query("srt", pattern="^(srt|vtt|json|txt)$")):
    with video_jobs_lock:
        job = video_jobs.get(job_id)
        if job is None or job["status"] != "completed":
            raise HTTPException(status_code=404, detail="Completed video job not found")
        res = job["result"]

    if format == "srt":
        return PlainTextResponse(
            content=res["srt_content"],
            media_type="application/x-subrip",
            headers={"Content-Disposition": f'attachment; filename="transcript_{job_id[:8]}.srt"'},
        )
    elif format == "vtt":
        return PlainTextResponse(
            content=res["vtt_content"],
            media_type="text/vtt",
            headers={"Content-Disposition": f'attachment; filename="transcript_{job_id[:8]}.vtt"'},
        )
    elif format == "json":
        return JSONResponse(
            content=res["segments"],
            headers={"Content-Disposition": f'attachment; filename="transcript_{job_id[:8]}.json"'},
        )
    else:
        return PlainTextResponse(
            content=res["full_transcript"],
            media_type="text/plain",
            headers={"Content-Disposition": f'attachment; filename="transcript_{job_id[:8]}.txt"'},
        )


# ASL Dictionary Endpoint
@app.get("/api/dictionary")
async def get_dictionary():
    return {
        "total": len(ASL_DICTIONARY_DATA),
        "dictionary": ASL_DICTIONARY_DATA,
    }


# Custom Gesture Endpoints
@app.post("/api/custom-gesture/save")
async def save_custom_gesture(payload: CustomGestureRequest):
    name = payload.gesture_name.strip().upper()
    if not name or len(name) < 2:
        raise HTTPException(status_code=400, detail="Invalid gesture name")

    if not payload.landmarks_batch:
        raise HTTPException(status_code=400, detail="No landmark frames provided")

    # Format and strictly validate 21 finite (x, y, z) landmarks per frame
    formatted_batch: List[List[Tuple[float, float, float]]] = []
    for frame_idx, raw_lms in enumerate(payload.landmarks_batch):
        if len(raw_lms) != 21:
            raise HTTPException(
                status_code=400,
                detail=f"Frame {frame_idx} must contain exactly 21 hand landmarks, got {len(raw_lms)}.",
            )
        formatted: List[Tuple[float, float, float]] = []
        for pt in raw_lms:
            if len(pt) < 2:
                raise HTTPException(status_code=400, detail=f"Frame {frame_idx} contains malformed landmark point.")
            x = float(pt[0])
            y = float(pt[1])
            z = float(pt[2]) if len(pt) > 2 else 0.0
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
                raise HTTPException(status_code=400, detail=f"Frame {frame_idx} contains non-finite landmark coordinates.")
            formatted.append((x, y, z))
        formatted_batch.append(formatted)

    total_samples = gesture_trainer.add_batch_samples(name, formatted_batch)

    return {
        "status": "success",
        "gesture_name": name,
        "total_samples": total_samples,
        "message": f"Custom gesture '{name}' trained and registered with {total_samples} samples.",
    }


@app.get("/api/custom-gesture/list")
async def list_custom_gestures():
    return {"gestures": gesture_trainer.get_registered_gestures()}


@app.delete("/api/custom-gesture/{gesture_name}")
async def delete_custom_gesture(gesture_name: str):
    success = gesture_trainer.delete_gesture(gesture_name)
    if not success:
        raise HTTPException(status_code=404, detail="Gesture not found")
    return {"status": "success", "message": f"Deleted '{gesture_name}'"}


# NLP Sequence-to-Sentence Formation Endpoint (Week 4 - Contributor 3)
@app.post("/api/process-sequence")
async def process_sequence(payload: ProcessSequenceRequest):
    """Normalize raw ASL/ISL sign tokens and format a grammatical English sentence."""
    try:
        lang = _normalize_language(payload.language)
        normalized_tokens: List[Token] = []
        for item in payload.tokens:
            coerced = _coerce_sequence_token(item, language=lang)
            if coerced is not None:
                normalized_tokens.append(coerced)
    except ValueError as val_err:
        raise HTTPException(status_code=400, detail=str(val_err))

    sentence = sentence_processor.process_tokens(normalized_tokens, language=lang)
    return {
        "status": "success",
        "language": lang,
        "token_count": len(normalized_tokens),
        "normalized_tokens": [tok.to_dict() for tok in normalized_tokens],
        "token_texts": [tok.text for tok in normalized_tokens],
        "sentence": sentence,
    }


@app.post("/api/sequence/clear")
async def clear_session_sequence(payload: Optional[SessionSequenceClearRequest] = None):
    """Clear the active NLP SequenceBuffer and dynamic recognizer for a REST prediction session."""
    req = payload or SessionSequenceClearRequest()
    sess_id = req.session_id or "default_rest_session"
    try:
        target_lang = _normalize_language(req.language) if req.language is not None else None
    except ValueError as val_err:
        raise HTTPException(status_code=400, detail=str(val_err))

    with session_state_lock:
        if sess_id in session_sequence_buffers:
            seq_buf, _ = session_sequence_buffers[sess_id]
            seq_buf.clear()
            if target_lang is not None and seq_buf.language != target_lang:
                seq_buf.set_language(target_lang)
            session_sequence_buffers[sess_id] = (seq_buf, time.time())
        else:
            seq_buf = _create_live_sequence_buffer(language=target_lang or "ASL")
            session_sequence_buffers[sess_id] = (seq_buf, time.time())

        if sess_id in session_dynamic_recognizers:
            dyn_rec, _ = session_dynamic_recognizers[sess_id]
            dyn_rec.reset()
            if target_lang is not None and dyn_rec.language != target_lang:
                dyn_rec.set_language(target_lang)
            session_dynamic_recognizers[sess_id] = (dyn_rec, time.time())

    return {
        "status": "success",
        "session_id": sess_id,
        "language": seq_buf.language,
        "token_sequence": [],
        "sequence_tokens": [],
        "sequence_texts": [],
        "processed_sentence": "",
    }


@app.get("/api/sequence/{session_id}")
async def get_session_sequence(session_id: str):
    """Inspect current buffered NLP tokens and processed sentence for a session."""
    with session_state_lock:
        entry = session_sequence_buffers.get(session_id)
        if entry is None:
            return {
                "session_id": session_id,
                "language": "ASL",
                "token_sequence": [],
                "sequence_tokens": [],
                "sequence_texts": [],
                "processed_sentence": "",
            }
        seq_buf, _ = entry
        serialized_tokens = [tok.to_dict() for tok in seq_buf.get_tokens()]
        return {
            "session_id": session_id,
            "language": seq_buf.language,
            "token_sequence": serialized_tokens,
            "sequence_tokens": serialized_tokens,
            "sequence_texts": seq_buf.get_token_texts(),
            "processed_sentence": sentence_processor.process_buffer(seq_buf),
        }
