"""
Video Processor
===============
Multi-frame video analysis and temporal deepfake detection pipeline.

Pipeline:
1. Uniformly samples keyframes across the video stream via OpenCV.
2. Detects and crops facial regions per keyframe using FaceExtractor.
3. Evaluates each detected face with the trained SpatialResNet18 checkpoint
   using the exact same preprocessing and calibrated threshold as image inference.
4. Aggregates frame-level probabilities and temporal consistency metrics to
   produce a video-level REAL vs DEEPFAKE determination.
5. Extracts full Grad-CAM, 2D FFT, and 2D Haar DWT forensic analyses on the
   most representative face frame for interpretability.
"""

import base64
import io
import logging
from pathlib import Path
from typing import Dict, List, Optional, Union

import cv2
import numpy as np
from PIL import Image
import torch

from src.config import CLASS_LABELS
from src.detector import SpatialDetector

logger = logging.getLogger(__name__)


def _encode_rgb_thumbnail(rgb_img: np.ndarray, size: int = 128) -> str:
    """Encode a compact RGB thumbnail as base64 JPEG for timeline display."""
    pil = Image.fromarray(rgb_img).resize((size, size), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=82)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


class VideoProcessor:
    """Runs frame-level CNN + representative-frame Grad-CAM/FFT/DWT video detection."""

    def __init__(self, detector: Optional[SpatialDetector] = None, max_frames: int = 12):
        self.detector = detector
        self.max_frames = max_frames

    def analyze_video(
        self,
        video_path: Union[str, Path],
        detector: Optional[SpatialDetector] = None,
        num_frames: Optional[int] = None,
    ) -> Dict:
        det = detector or self.detector
        if det is None or not det.is_ready or det.model is None:
            return {"model_ready": False, "error": "Detection model is not initialized."}

        path = Path(video_path)
        if not path.exists():
            return {"model_ready": True, "error": f"Video file not found: {path}"}

        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            return {"model_ready": True, "error": "Could not decode video stream."}

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        if total_frames <= 0:
            # Fallback: count readable frames if container lacks frame count header
            frames_cache = []
            while len(frames_cache) < 300:
                ok, frm = cap.read()
                if not ok:
                    break
                frames_cache.append(frm)
            cap.release()
            total_frames = len(frames_cache)
            if total_frames == 0:
                return {"model_ready": True, "error": "Video contains zero readable frames."}
        else:
            frames_cache = None

        sample_count = min(num_frames or self.max_frames, max(total_frames, 1))
        if total_frames <= sample_count:
            indices = list(range(total_frames))
        else:
            start_idx = int(total_frames * 0.05)
            end_idx = max(start_idx + 1, int(total_frames * 0.95))
            indices = sorted(set(int(i) for i in np.linspace(start_idx, end_idx, sample_count)))

        duration_sec = round(total_frames / fps, 2) if fps > 0 else 0.0

        threshold = 0.50
        if det.checkpoint_meta and isinstance(det.checkpoint_meta, dict):
            threshold = float(det.checkpoint_meta.get("optimal_threshold", 0.50))

        timeline: List[Dict] = []
        face_records: List[Dict] = []
        all_sampled_records: List[Dict] = []

        for f_idx in indices:
            if frames_cache is not None:
                frame = frames_cache[f_idx]
            else:
                cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                ok, frame = cap.read()
                if not ok or frame is None or frame.size == 0:
                    continue

            face_res = det.face_extractor.extract_face(frame, strategy="largest")
            face_detected = bool(face_res.success and face_res.face_image is not None)

            if face_detected:
                face_bgr = face_res.face_image
                face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
            else:
                face_bgr = frame
                face_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            pil_img = Image.fromarray(face_rgb)
            tensor = det.transform(pil_img).unsqueeze(0).to(det.device)
            with torch.no_grad():
                logits = det.model(tensor)
                probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

            real_p = float(probs[0])
            fake_p = float(probs[1])
            frame_pred = "DEEPFAKE" if fake_p >= threshold else "REAL"
            ts_sec = round(f_idx / fps, 2) if fps > 0 else 0.0

            rec = {
                "frame_idx": int(f_idx),
                "timestamp_sec": ts_sec,
                "face_detected": face_detected,
                "prediction": frame_pred,
                "real_prob": round(real_p, 4),
                "deepfake_prob": round(fake_p, 4),
                "thumbnail_b64": _encode_rgb_thumbnail(face_rgb, size=112),
                "_face_bgr": face_bgr,
            }
            all_sampled_records.append(rec)
            if face_detected:
                face_records.append(rec)

        if frames_cache is None:
            cap.release()

        if not all_sampled_records:
            return {"model_ready": True, "error": "Unable to read frames from video."}

        active_records = face_records if face_records else all_sampled_records
        fake_probs = np.array([r["deepfake_prob"] for r in active_records], dtype=np.float32)

        mean_fake_prob = float(np.mean(fake_probs))
        median_fake_prob = float(np.median(fake_probs))
        max_fake_prob = float(np.max(fake_probs))
        temporal_std = float(np.std(fake_probs))
        fake_frame_count = int(np.sum(fake_probs >= threshold))
        fake_frame_ratio = float(fake_frame_count / len(active_records))

        # Calibrated multi-frame aggregation:
        # Classify as DEEPFAKE if average or majority of face frames exceed threshold
        is_deepfake = (mean_fake_prob >= threshold) or (fake_frame_ratio >= 0.5)
        pred_label = 1 if is_deepfake else 0
        prediction = CLASS_LABELS.get(pred_label, "UNKNOWN")

        agg_fake_prob = round(mean_fake_prob, 4)
        agg_real_prob = round(1.0 - agg_fake_prob, 4)
        confidence = agg_fake_prob if is_deepfake else agg_real_prob

        # Representative frame for full Grad-CAM + FFT + DWT forensic visualization
        if is_deepfake:
            rep_rec = max(active_records, key=lambda r: r["deepfake_prob"])
        else:
            # Pick the face frame closest to the median score
            rep_rec = min(active_records, key=lambda r: abs(r["deepfake_prob"] - median_fake_prob))

        rep_forensics = det.predict_image(rep_rec["_face_bgr"])

        # Strip raw arrays before building JSON timeline
        for r in all_sampled_records:
            timeline.append({
                "frame_idx": r["frame_idx"],
                "timestamp_sec": r["timestamp_sec"],
                "face_detected": r["face_detected"],
                "prediction": r["prediction"],
                "real_prob": r["real_prob"],
                "deepfake_prob": r["deepfake_prob"],
                "thumbnail_b64": r["thumbnail_b64"],
            })

        video_meta = {
            "duration_sec": duration_sec,
            "fps": round(fps, 2),
            "total_frames": total_frames,
            "width": width,
            "height": height,
            "frames_sampled": len(all_sampled_records),
            "faces_detected": len(face_records),
            "fake_frames": fake_frame_count,
            "fake_frame_ratio": round(fake_frame_ratio, 4),
            "mean_deepfake_prob": round(mean_fake_prob, 4),
            "max_deepfake_prob": round(max_fake_prob, 4),
            "temporal_std": round(temporal_std, 4),
            "threshold_used": threshold,
            "representative_frame_idx": rep_rec["frame_idx"],
            "representative_timestamp_sec": rep_rec["timestamp_sec"],
        }

        summary = (
            f"Video Determination: Classified as {prediction} ({confidence * 100:.1f}% confidence) across "
            f"{len(active_records)} analyzed face keyframes (sampled {len(all_sampled_records)} frames over {duration_sec:.1f}s). "
            f"{fake_frame_count}/{len(active_records)} keyframes exceeded the calibrated manipulation threshold ({threshold:.2f}), "
            f"with temporal probability variance σ={temporal_std:.3f}. "
            f"Representative keyframe #{rep_rec['frame_idx']} ({rep_rec['timestamp_sec']}s) spatial, FFT, and DWT findings: "
            f"{rep_forensics.get('analysis_summary', '')}"
        )

        return {
            "model_ready": True,
            "status": "completed",
            "model_type": det.model_type,
            "prediction": prediction,
            "label": pred_label,
            "confidence": round(confidence, 4),
            "real_prob": agg_real_prob,
            "deepfake_prob": agg_fake_prob,
            "face_detected": len(face_records) > 0,
            "video_metadata": video_meta,
            "frame_timeline": timeline,
            "spatial_analysis": rep_forensics.get("spatial_analysis"),
            "frequency_analysis": rep_forensics.get("frequency_analysis"),
            "dwt_analysis": rep_forensics.get("dwt_analysis"),
            "analysis_summary": summary,
            "device": str(det.device),
            "error": None,
        }


video_processor = VideoProcessor()
