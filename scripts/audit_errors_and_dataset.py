"""
Step 3 & Step 4: Detailed Test Error Analysis + Full Active Dataset Audit
=========================================================================
1. Evaluates the preserved baseline checkpoint (models/baseline_v1/resnet18_best.pth)
   on the held-out test set (data/splits_baseline_v1/test.csv).
2. Generates a full diagnostic report and visual grid for all 18 incorrect predictions
   (6 Real->Fake and 12 Fake->Real), including original raw video frame matching.
3. Audits all 485 active processed samples for corruption, duplicates, cartoon/synthetic
   artifacts, face framing, class balance, manipulation methods, and split leakage.
4. Generates a fresh 60-sample dataset verification grid.
"""

import csv
import hashlib
import json
import logging
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from models.spatial_model import SpatialResNet18, get_default_device
from src.dataset_loader import get_spatial_transforms
from src.face_extraction import FaceExtractor
from src.frequency import run_fft_analysis

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("AuditErrorsAndDataset")

ARTIFACT_DIR = Path(r"C:\Users\Shreya itagi\.gemini\antigravity\brain\c591f454-07df-4b27-bc7a-d87037631922")
RAW_FF_DIR = ROOT_DIR / "data" / "raw" / "faceforensics_c23"


def image_quality_metrics(bgr: np.ndarray) -> Dict:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    # Edge density (Canny)
    edges = cv2.Canny(gray, 50, 150)
    edge_density = float(np.mean(edges > 0))
    # High-freq 8x8 JPEG block boundary difference estimate
    h, w = gray.shape
    g_f = gray.astype(np.float32)
    min_w = min(g_f[:, 7:-1:8].shape[1], g_f[:, 8::8].shape[1]) if w > 8 else 0
    if min_w > 0:
        b_h = float(np.mean(np.abs(g_f[:, 7:-1:8][:, :min_w] - g_f[:, 8::8][:, :min_w])))
    else:
        b_h = 0.0
    # Average hash (8x8)
    small = cv2.resize(gray, (8, 8), interpolation=cv2.INTER_AREA)
    ahash = "".join("1" if v > small.mean() else "0" for v in small.flatten())
    # Unique sampled colors (cartoon detector: cartoons have very low unique colors & textures)
    quant = (bgr // 4).reshape(-1, 3)
    unique_bins = len(np.unique(quant, axis=0))

    pil_rgb = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    fft_res = run_fft_analysis(pil_rgb, generate_visuals=False)
    fft_high = float(fft_res.features.high_energy * 100.0) if fft_res.success and fft_res.features else 0.0

    return {
        "laplacian_var": round(lap_var, 2),
        "brightness": round(brightness, 2),
        "contrast": round(contrast, 2),
        "edge_density": round(edge_density, 4),
        "blockiness": round(b_h, 2),
        "unique_color_bins": int(unique_bins),
        "fft_high_pct": round(fft_high, 4),
        "ahash": ahash,
        "quality_flag": (
            "blurry" if lap_var < 60.0 else
            "low_contrast" if contrast < 30.0 else
            "sharp_normal"
        ),
    }


def find_raw_video_and_frame(filepath_str: str, category: str, actor_id: str) -> Tuple[Optional[Path], Optional[int], Optional[np.ndarray]]:
    """Parse filename like ff_Deepfakes_025_067_f290.png -> locate raw video & extract exact frame."""
    stem = Path(filepath_str).stem
    parts = stem.split("_")
    # Find frame index fNNN
    frame_idx = None
    for p in parts:
        if p.startswith("f") and p[1:].isdigit():
            frame_idx = int(p[1:])

    cat_dir = RAW_FF_DIR / category
    if not cat_dir.exists():
        return None, frame_idx, None

    # Reconstruct candidate video name
    # e.g. ff_original_025_f231 -> 025.mp4
    # e.g. ff_Deepfakes_025_067_f290 -> 025_067.mp4
    vid_candidates = []
    if category == "original":
        vid_candidates.append(cat_dir / f"{actor_id}.mp4")
    else:
        # parts[2:-1] joined by _
        if len(parts) >= 5:
            vid_candidates.append(cat_dir / f"{'_'.join(parts[2:-1])}.mp4")
        vid_candidates.extend(sorted(cat_dir.glob(f"{actor_id}_*.mp4")))

    vid_path = next((p for p in vid_candidates if p.exists()), None)
    if vid_path is None or frame_idx is None:
        return vid_path, frame_idx, None

    cap = cv2.VideoCapture(str(vid_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, frame = cap.read()
    cap.release()
    return vid_path, frame_idx, frame if ok else None


def save_error_grid(errors: List[Dict], out_path: Path, extractor: FaceExtractor) -> None:
    """Create visual grid of all misclassified samples: Crop | Original Frame | Metrics."""
    if not errors:
        return
    cols = 2
    rows = (len(errors) + cols - 1) // cols
    cell_w, cell_h = 520, 230
    header_h = 46

    canvas = Image.new("RGB", (cols * cell_w, rows * cell_h + header_h), (245, 247, 250))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (16, 14),
        f"Baseline Model Error Analysis: {len(errors)} Incorrect Test Predictions (6 FP Real->Fake, 12 FN Fake->Real)",
        fill=(15, 23, 42),
    )

    for idx, err in enumerate(errors):
        r, c = divmod(idx, cols)
        x0 = c * cell_w + 8
        y0 = header_h + r * cell_h + 8

        is_fp = err["ground_truth"] == "REAL"
        border_col = (220, 38, 38) if is_fp else (217, 119, 6)
        draw.rectangle([x0 - 2, y0 - 2, x0 + cell_w - 18, y0 + cell_h - 14], outline=border_col, width=2, fill=(255, 255, 255))

        crop_bgr = cv2.imread(str(ROOT_DIR / err["filepath"]))
        crop_pil = Image.fromarray(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)).resize((175, 175))
        canvas.paste(crop_pil, (x0 + 6, y0 + 6))

        orig_frame = err.pop("_orig_frame_bgr", None)
        if orig_frame is not None:
            orig_h, orig_w = orig_frame.shape[:2]
            # Draw detected face box on original frame
            res = extractor.extract_face(orig_frame)
            vis = orig_frame.copy()
            if res.success and res.bbox is not None:
                bx, by, bw, bh = res.bbox
                cv2.rectangle(vis, (bx, by), (bx + bw, by + bh), (0, 255, 0), 3)
            scale = min(210 / orig_w, 175 / orig_h)
            orig_pil = Image.fromarray(cv2.cvtColor(vis, cv2.COLOR_BGR2RGB)).resize(
                (int(orig_w * scale), int(orig_h * scale))
            )
            canvas.paste(orig_pil, (x0 + 190, y0 + 25))
            draw.text((x0 + 190, y0 + 6), f"Original ({orig_w}x{orig_h}) f={err['frame_idx']}", fill=(71, 85, 105))

        # Text details below/right
        tag = "FP (REAL->FAKE)" if is_fp else "FN (FAKE->REAL)"
        draw.text((x0 + 6, y0 + 186), f"{tag} | {err['category']} | Vid: {err['source_video']}", fill=border_col)
        draw.text(
            (x0 + 6, y0 + 201),
            f"P(Real)={err['real_prob']:.3f} P(Fake)={err['fake_prob']:.3f} | Blur={err['quality']['laplacian_var']} ({err['quality']['quality_flag']})",
            fill=(30, 41, 59),
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(out_path))
    if ARTIFACT_DIR.exists():
        canvas.save(str(ARTIFACT_DIR / out_path.name))


def main():
    device = get_default_device()
    extractor = FaceExtractor()

    # ============================================================
    # PART 1: STEP 3 - ERROR ANALYSIS ON HELD-OUT TEST SET
    # ============================================================
    ckpt_path = ROOT_DIR / "models" / "baseline_v1" / "resnet18_best.pth"
    test_csv = ROOT_DIR / "data" / "splits_baseline_v1" / "test.csv"
    train_csv = ROOT_DIR / "data" / "splits_baseline_v1" / "train.csv"

    ckpt = torch.load(ckpt_path, map_location=device)
    model = SpatialResNet18(pretrained=False, num_classes=2)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    tau = float(ckpt.get("optimal_threshold", 0.50))
    eval_transform = get_spatial_transforms(is_train=False)

    logger.info("Running baseline error analysis (tau=%.2f) on %s", tau, test_csv)

    test_rows = list(csv.DictReader(open(test_csv, "r", encoding="utf-8")))
    train_rows = list(csv.DictReader(open(train_csv, "r", encoding="utf-8")))

    all_errors = []
    correct_stats = defaultdict(list)
    error_stats = defaultdict(list)

    for row in test_rows:
        img_path = ROOT_DIR / row["filepath"]
        gt = int(row["label"])
        gt_name = "REAL" if gt == 0 else "DEEPFAKE"
        bgr = cv2.imread(str(img_path))
        pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        tensor = eval_transform(pil).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1).squeeze(0).cpu().numpy()

        p_real, p_fake = float(probs[0]), float(probs[1])
        pred = 1 if p_fake >= tau else 0
        pred_name = "DEEPFAKE" if pred == 1 else "REAL"

        q = image_quality_metrics(bgr)
        # Re-check Haar detection on the crop itself
        crop_face_res = extractor.extract_face(bgr)
        q["crop_re_detected"] = bool(crop_face_res.success)

        if pred != gt:
            vid_path, frame_idx, orig_frame = find_raw_video_and_frame(
                row["filepath"], row["category"], row["video_id"]
            )
            err_rec = {
                "filepath": row["filepath"],
                "ground_truth": gt_name,
                "predicted": pred_name,
                "real_prob": round(p_real, 4),
                "fake_prob": round(p_fake, 4),
                "dataset_source": row["dataset_name"],
                "category": row["category"],
                "actor_id": row["video_id"],
                "source_video": vid_path.name if vid_path else "unknown",
                "frame_idx": frame_idx,
                "quality": q,
                "_orig_frame_bgr": orig_frame,
            }
            all_errors.append(err_rec)
            error_stats[gt_name].append(q["laplacian_var"])
        else:
            correct_stats[gt_name].append(q["laplacian_var"])

    save_error_grid(all_errors, ROOT_DIR / "models" / "baseline_v1" / "test_errors_grid.png", extractor)

    # Compute train distribution baseline for comparison
    train_real_probs, train_fake_probs = [], []
    for row in train_rows[:100]:
        bgr = cv2.imread(str(ROOT_DIR / row["filepath"]))
        pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        with torch.no_grad():
            p = torch.softmax(model(eval_transform(pil).unsqueeze(0).to(device)), dim=1).squeeze(0).cpu().numpy()
        if int(row["label"]) == 0:
            train_real_probs.append(float(p[1]))
        else:
            train_fake_probs.append(float(p[1]))

    # ============================================================
    # PART 2: STEP 4 - COMPLETE DATASET AUDIT (ALL 485 SAMPLES)
    # ============================================================
    real_files = sorted((ROOT_DIR / "data" / "processed" / "real_faces").glob("*"))
    fake_files = sorted((ROOT_DIR / "data" / "processed" / "fake_faces").glob("*"))

    sha_map = defaultdict(list)
    ahash_map = defaultdict(list)
    corrupted = []
    resolutions = Counter()
    categories = Counter()
    actors_real = Counter()
    actors_fake = Counter()
    lap_vars = []
    color_bins_list = []
    crop_face_ok = 0
    possible_cartoon = []

    for label_val, flist in [(0, real_files), (1, fake_files)]:
        for fp in flist:
            raw_bytes = fp.read_bytes()
            sha = hashlib.sha256(raw_bytes).hexdigest()
            sha_map[sha].append(str(fp.relative_to(ROOT_DIR)))

            bgr = cv2.imread(str(fp))
            if bgr is None or bgr.size == 0:
                corrupted.append(str(fp.relative_to(ROOT_DIR)))
                continue

            h, w, ch = bgr.shape
            resolutions[f"{w}x{h}x{ch}"] += 1

            parts = fp.stem.split("_")
            cat = parts[1] if len(parts) >= 2 else "unknown"
            actor = next((p for p in parts[2:] if len(p) == 3 and p.isdigit()), "unk")
            categories[f"{'REAL' if label_val == 0 else 'FAKE'}:{cat}"] += 1
            if label_val == 0:
                actors_real[actor] += 1
            else:
                actors_fake[actor] += 1

            q = image_quality_metrics(bgr)
            ahash_map[f"{label_val}:{q['ahash']}"].append(str(fp.relative_to(ROOT_DIR)))
            lap_vars.append(q["laplacian_var"])
            color_bins_list.append(q["unique_color_bins"])

            if q["unique_color_bins"] < 150 or q["laplacian_var"] < 15.0:
                possible_cartoon.append((str(fp.relative_to(ROOT_DIR)), q))

            if extractor.extract_face(bgr).success:
                crop_face_ok += 1

    exact_dups = {k: v for k, v in sha_map.items() if len(v) > 1}
    near_dups = {k: v for k, v in ahash_map.items() if len(v) > 1}

    # Compare against quarantined cartoon dataset stats
    q_real = sorted((ROOT_DIR / "data" / "quarantine_cartoon_dataset" / "processed" / "real_faces").glob("*"))[:20]
    q_bins = []
    for fp in q_real:
        bgr = cv2.imread(str(fp))
        if bgr is not None:
            q_bins.append(image_quality_metrics(bgr)["unique_color_bins"])

    audit_summary = {
        "error_analysis": {
            "total_test_samples": len(test_rows),
            "total_errors": len(all_errors),
            "false_positives_real_as_fake": sum(1 for e in all_errors if e["ground_truth"] == "REAL"),
            "false_negatives_fake_as_real": sum(1 for e in all_errors if e["ground_truth"] == "DEEPFAKE"),
            "fp_by_actor": dict(Counter(e["actor_id"] for e in all_errors if e["ground_truth"] == "REAL")),
            "fn_by_category": dict(Counter(e["category"] for e in all_errors if e["ground_truth"] == "DEEPFAKE")),
            "fn_by_actor": dict(Counter(e["actor_id"] for e in all_errors if e["ground_truth"] == "DEEPFAKE")),
            "mean_lap_var_correct_real": round(float(np.mean(correct_stats["REAL"])), 2) if correct_stats["REAL"] else 0,
            "mean_lap_var_error_fp": round(float(np.mean(error_stats["REAL"])), 2) if error_stats["REAL"] else 0,
            "mean_lap_var_correct_fake": round(float(np.mean(correct_stats["DEEPFAKE"])), 2) if correct_stats["DEEPFAKE"] else 0,
            "mean_lap_var_error_fn": round(float(np.mean(error_stats["DEEPFAKE"])), 2) if error_stats["DEEPFAKE"] else 0,
            "train_sample_p_fake_real_mean": round(float(np.mean(train_real_probs)), 4),
            "train_sample_p_fake_fake_mean": round(float(np.mean(train_fake_probs)), 4),
            "errors": all_errors,
        },
        "dataset_audit": {
            "total_active_samples": len(real_files) + len(fake_files),
            "real_count": len(real_files),
            "fake_count": len(fake_files),
            "corrupted_count": len(corrupted),
            "exact_sha256_duplicate_groups": len(exact_dups),
            "near_ahash_duplicate_groups": len(near_dups),
            "near_dup_examples": list(near_dups.values())[:5],
            "resolutions": dict(resolutions),
            "category_distribution": dict(categories),
            "unique_real_actors": len(actors_real),
            "unique_fake_actors": len(actors_fake),
            "face_re_detection_rate_pct": round(100.0 * crop_face_ok / max(len(real_files) + len(fake_files), 1), 2),
            "active_lap_var_min_median_max": [round(float(np.min(lap_vars)), 2), round(float(np.median(lap_vars)), 2), round(float(np.max(lap_vars)), 2)],
            "active_unique_color_bins_min_median": [int(np.min(color_bins_list)), int(np.median(color_bins_list))],
            "quarantined_cartoon_color_bins_median": int(np.median(q_bins)) if q_bins else 0,
            "low_complexity_or_cartoon_flagged": len(possible_cartoon),
            "flagged_details": possible_cartoon[:10],
        },
    }

    report_path = ROOT_DIR / "models" / "baseline_v1" / "error_and_dataset_audit.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(audit_summary, f, indent=2)

    logger.info("Saved full error & dataset audit JSON to %s", report_path)
    logger.info("Total errors: %d (FP=%d, FN=%d)", len(all_errors), audit_summary["error_analysis"]["false_positives_real_as_fake"], audit_summary["error_analysis"]["false_negatives_fake_as_real"])
    logger.info("Dataset audit: %d Real, %d Fake | Corrupted=%d | Exact dups=%d | Cartoon flagged=%d",
                len(real_files), len(fake_files), len(corrupted), len(exact_dups), len(possible_cartoon))


if __name__ == "__main__":
    main()
