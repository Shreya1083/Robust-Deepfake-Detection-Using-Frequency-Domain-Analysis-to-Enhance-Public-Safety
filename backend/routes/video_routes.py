"""
Video Detection Routes
======================
POST /api/detect/video — receives an uploaded video, extracts uniform keyframes,
detects facial regions across frames, runs ResNet18 CNN inference across frames,
aggregates temporal deepfake probabilities, and computes Grad-CAM, FFT, and DWT
forensic visuals on the representative frame. Persists results to MongoDB history
for authenticated users.
"""

import logging
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from backend.database import db_manager
from backend.routes.auth_routes import get_current_user_optional
from backend.services.model_service import model_service

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/detect", tags=["Video Detection"])

ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov", ".webm", ".mkv"}
ALLOWED_CONTENT_TYPES = {
    "video/mp4",
    "video/avi",
    "video/x-msvideo",
    "video/quicktime",
    "video/webm",
    "video/x-matroska",
    "application/octet-stream",
}
MAX_SIZE_BYTES = 100 * 1024 * 1024  # 100 MB


@router.post("/video")
async def detect_video(
    file: UploadFile = File(...),
    current_user: Optional[dict] = Depends(get_current_user_optional),
):
    """Upload a video and run multi-frame spatial & frequency deepfake detection."""
    filename = file.filename or "uploaded_video.mp4"
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS and file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported video format '{file.content_type or suffix}'. Use MP4, AVI, MOV, WebM, or MKV.",
        )

    raw_bytes = await file.read()
    if len(raw_bytes) == 0:
        raise HTTPException(status_code=400, detail="Uploaded video file is empty.")
    if len(raw_bytes) > MAX_SIZE_BYTES:
        raise HTTPException(status_code=413, detail="Video exceeds 100 MB limit.")

    tmp_path: Optional[Path] = None
    try:
        fd, tmp_name = tempfile.mkstemp(suffix=suffix or ".mp4")
        os.close(fd)
        tmp_path = Path(tmp_name)
        tmp_path.write_bytes(raw_bytes)

        logger.info("Running multi-frame video forensic inference on '%s' (%d bytes)", filename, len(raw_bytes))
        result = model_service.predict_video(tmp_path, num_frames=12)
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    if result.get("error"):
        raise HTTPException(status_code=422, detail=result["error"])

    # Persist to MongoDB history if authenticated
    history_id = None
    if current_user and result.get("prediction"):
        try:
            connected, _ = await db_manager.check_connection()
            if connected:
                db = await db_manager.get_db()
                meta = result.get("video_metadata") or {}
                spatial = result.get("spatial_analysis") or {}
                freq = result.get("frequency_analysis") or {}
                doc = {
                    "user_id": current_user["id"],
                    "filename": filename,
                    "media_type": "video",
                    "prediction": result.get("prediction"),
                    "confidence": result.get("confidence"),
                    "real_prob": result.get("real_prob"),
                    "deepfake_prob": result.get("deepfake_prob"),
                    "face_detected": result.get("face_detected"),
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "file_size_bytes": len(raw_bytes),
                    "details": {
                        "model_ready": result.get("model_ready", False),
                        "model_type": result.get("model_type", "spatial_resnet18_trained"),
                        "device": str(result.get("device")),
                        "label": result.get("label"),
                        "frames_sampled": meta.get("frames_sampled"),
                        "faces_detected": meta.get("faces_detected"),
                        "fake_frames": meta.get("fake_frames"),
                        "duration_sec": meta.get("duration_sec"),
                        "salient_regions": spatial.get("salient_regions"),
                        "fft_high_energy_ratio": (
                            freq.get("metrics", {}).get("high_energy_ratio")
                            if freq.get("metrics")
                            else None
                        ),
                        "analysis_summary": result.get("analysis_summary"),
                    },
                }
                insert_res = await db["detection_history"].insert_one(doc)
                history_id = str(insert_res.inserted_id)
                logger.info("Saved video detection record %s for user %s", history_id, current_user["id"])
        except Exception as exc:
            logger.warning("Could not persist video detection history: %s", exc)

    return {
        **result,
        "filename": filename,
        "history_id": history_id,
    }
