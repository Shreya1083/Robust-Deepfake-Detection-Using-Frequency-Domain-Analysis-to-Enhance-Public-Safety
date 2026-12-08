"""
Model Service — Singleton wrapper around SpatialDetector.
Loaded once at startup; all routes share the same instance.
"""

import logging
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.detector import SpatialDetector
from src.video_processor import video_processor

logger = logging.getLogger(__name__)


class ModelService:
    """Singleton that initialises SpatialDetector once and exposes it."""

    def __init__(self):
        logger.info("Initializing ModelService …")
        self._detector = SpatialDetector()
        logger.info("ModelService ready=%s", self._detector.is_ready)

    # Proxy commonly-needed attributes so callers can inspect without
    # reaching into the private detector object.
    @property
    def is_ready(self) -> bool:
        return self._detector.is_ready

    @property
    def checkpoint_path(self) -> Path:
        return self._detector.checkpoint_path

    @property
    def device(self):
        return self._detector.device

    @property
    def checkpoint_meta(self):
        return self._detector.checkpoint_meta

    @property
    def is_fusion(self) -> bool:
        return getattr(self._detector, "is_fusion", False)

    @property
    def model_type(self) -> str:
        return getattr(self._detector, "model_type", "unknown")

    def reload_model(self) -> None:
        """Reload SpatialDetector instance to pick up new checkpoints."""
        logger.info("Reloading SpatialDetector in ModelService...")
        self._detector = SpatialDetector()
        logger.info("ModelService reloaded: ready=%s, type=%s", self._detector.is_ready, self._detector.model_type)

    def predict_image(self, image_input) -> dict:
        return self._detector.predict_image(image_input)

    def predict_video(self, video_path, num_frames: int = 12) -> dict:
        return video_processor.analyze_video(video_path, detector=self._detector, num_frames=num_frames)


# Single module-level instance — imported by all routes.
model_service = ModelService()
