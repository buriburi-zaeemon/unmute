"""
Sign Language Recognition Engine package.
Provides landmark extraction, geometric feature engineering, hybrid ASL classification,
dynamic temporal gesture tracking, custom gesture training, and video file processing.
"""

from .landmark_extractor import LandmarkExtractor, HandResult, SingleHandData
from .feature_engineering import FeatureEngineer, HandFeatures, DualHandFeatures
from .asl_classifier import ASLClassifier, RecognitionResult
from .temporal_tracker import TemporalGestureTracker
from .dynamic_recognizer import DynamicModelLoader, DynamicPredictionResult, DynamicRecognizer
from .sequence_buffer import BoundaryEvent, BoundarySequenceBuffer
from .gesture_trainer import GestureTrainer
from .video_processor import VideoProcessor

__all__ = [
    "LandmarkExtractor",
    "HandResult",
    "SingleHandData",
    "FeatureEngineer",
    "HandFeatures",
    "DualHandFeatures",
    "ASLClassifier",
    "RecognitionResult",
    "TemporalGestureTracker",
    "DynamicModelLoader",
    "DynamicPredictionResult",
    "DynamicRecognizer",
    "BoundaryEvent",
    "BoundarySequenceBuffer",
    "GestureTrainer",
    "VideoProcessor",
]
