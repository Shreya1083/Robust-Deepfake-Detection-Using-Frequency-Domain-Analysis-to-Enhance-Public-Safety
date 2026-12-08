"""
Step 5: Paired FaceForensics++ C23 Dataset Expansion (Zero Test/Actor Leakage)
==============================================================================
Downloads and extracts paired REAL & FAKE face crops from FaceForensics++ C23
across actors 000-164 (excluding test actors 025-029 which stay strictly frozen).

Partition Plan (strictly actor-grouped):
- Train actors:      000-019 and 045-144 (120 unique actors, 12 Real + 12 Fake frames/actor)
- Validation actors: 020-024, 030-044, 145-149 (25 unique actors, 8 Real + 8 Fake frames/actor)
- Baseline Test:     025-029 (UNCHANGED data/splits_baseline_v1/test.csv, 50 samples)
- Multi-Method Test: 150-164 (15 unseen actors across all 4 forgery methods, 8 Real + 8 Fake/actor)

Preserves all existing files in data/processed/ and data/splits_baseline_v1/.
Writes new crops to data/processed_expanded/ and new manifests to data/splits_v2/.
"""

import concurrent.futures
import csv
import json
import logging
import sys
import time
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.face_extraction import FaceExtractor

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ExpandDataset")

BASE_HF_URL = "https://huggingface.co/datasets/gonnerthetooner/FaceForensics/resolve/main/faceforensics_c23/FaceForensics++_C23"
CATALOG_PATH = ROOT_DIR / "data" / "ff_c23_catalog.json"
RAW_DIR = ROOT_DIR / "data" / "raw" / "faceforensics_c23"
EXP_REAL_DIR = ROOT_DIR / "data" / "processed_expanded" / "real_faces"
EXP_FAKE_DIR = ROOT_DIR / "data" / "processed_expanded" / "fake_faces"
SPLITS_V2_DIR = ROOT_DIR / "data" / "splits_v2"
ARTIFACT_DIR = Path(r"C:\Users\Shreya itagi\.gemini\antigravity\brain\c591f454-07df-4b27-bc7a-d87037631922")

CATEGORIES = ["original", "Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]
FAKE_METHODS = ["Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"]


def download_one(task: Tuple[str, str]) -> Tuple[str, str, Optional[Path]]:
    category, filename = task
    cat_dir = RAW_DIR / category
    cat_dir.mkdir(parents=True, exist_ok=True)
    dest = cat_dir / filename

    if dest.exists() and dest.stat().st_size > 40_000:
        return category, filename, dest

    url = f"{BASE_HF_URL}/{category}/{filename}"
    for attempt in range(4):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"},
            )
            with urllib.request.urlopen(req, timeout=45) as resp:
                data = resp.read()
            if len(data) < 20_000:
                raise ValueError(f"Suspiciously small download: {len(data)} bytes")
            dest.write_bytes(data)
            return category, filename, dest
        except Exception as e:
            if attempt == 3:
                logger.warning("Failed %s/%s: %s", category, filename, e)
                return category, filename, None
            time.sleep(1.5 * (attempt + 1))
    return category, filename, None


def extract_even_frames(
    video_path: Path,
    category: str,
    actor_id: str,
    target_count: int,
    out_dir: Path,
    extractor: FaceExtractor,
) -> List[Dict]:
    """Extract target_count evenly spaced face crops from a video."""
    out_dir.mkdir(parents=True, exist_ok=True)
    # Check if already extracted
    prefix = f"ff_{category}_{video_path.stem}_f"
    existing = sorted(out_dir.glob(f"{prefix}*.png"))
    if len(existing) >= target_count:
        records = []
        for fp in existing[:target_count]:
            records.append({
                "filepath": str(fp.relative_to(ROOT_DIR)),
                "label": 0 if category == "original" else 1,
                "class_name": "REAL" if category == "original" else "DEEPFAKE",
                "video_id": actor_id,
                "category": category,
                "dataset_name": "FaceForensics++ C23",
                "width": 224,
                "height": 224,
            })
        return records

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames < 10:
        cap.release()
        return []

    # Candidate indices avoiding very first/last 5% of video
    candidate_count = min(total_frames, max(target_count * 3, 18))
    indices = np.linspace(int(total_frames * 0.06), int(total_frames * 0.94), candidate_count, dtype=int)
    indices = sorted(set(int(i) for i in indices))

    saved_records = []
    for f_idx in indices:
        if len(saved_records) >= target_count:
            break
        cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
        ok, frame = cap.read()
        if not ok or frame is None or frame.size == 0:
            continue

        res = extractor.extract_face(frame, strategy="largest")
        if not res.success or res.face_image is None:
            continue

        resized = cv2.resize(res.face_image, (224, 224), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        if float(cv2.Laplacian(gray, cv2.CV_64F).var()) < 10.0:
            continue

        out_file = out_dir / f"ff_{category}_{video_path.stem}_f{f_idx}.png"
        cv2.imwrite(str(out_file), resized)
        saved_records.append({
            "filepath": str(out_file.relative_to(ROOT_DIR)),
            "label": 0 if category == "original" else 1,
            "class_name": "REAL" if category == "original" else "DEEPFAKE",
            "video_id": actor_id,
            "category": category,
            "dataset_name": "FaceForensics++ C23",
            "width": 224,
            "height": 224,
        })

    cap.release()
    return saved_records


def build_verification_grid(train_recs: List[Dict], out_path: Path) -> None:
    real_recs = [r for r in train_recs if r["label"] == 0]
    fake_recs = [r for r in train_recs if r["label"] == 1]

    # Pick 30 diverse actors for real and 30 across all 4 fake methods
    seen_r, sel_r = set(), []
    for r in real_recs:
        if r["video_id"] not in seen_r:
            seen_r.add(r["video_id"])
            sel_r.append(r)
        if len(sel_r) == 30:
            break

    sel_f = []
    for method in FAKE_METHODS:
        m_recs = [r for r in fake_recs if r["category"] == method]
        seen_m = set()
        for r in m_recs:
            if r["video_id"] not in seen_m:
                seen_m.add(r["video_id"])
                sel_f.append(r)
            if len([x for x in sel_f if x["category"] == method]) >= 8:
                break
    sel_f = sel_f[:30]

    cols_half, rows, cell, pad = 6, 5, 130, 8
    header_h = 54
    w_total = cols_half * 2 * (cell + pad) + pad + 16
    h_total = rows * (cell + 22 + pad) + header_h + pad

    canvas = Image.new("RGB", (w_total, h_total), (248, 250, 252))
    draw = ImageDraw.Draw(canvas)
    draw.text((16, 10), "VeriFrame Expanded Dataset Audit Grid (60 New/Paired Authentic FaceForensics++ C23 Samples)", fill=(15, 23, 42))
    draw.text((16, 28), "Left: 30 REAL Human Faces | Right: 30 FAKE Faces (Deepfakes, Face2Face, FaceSwap, NeuralTextures)", fill=(71, 85, 105))

    for i, rec in enumerate(sel_r):
        r_idx, c_idx = divmod(i, cols_half)
        x = pad + c_idx * (cell + pad)
        y = header_h + r_idx * (cell + 22 + pad)
        img = Image.open(ROOT_DIR / rec["filepath"]).convert("RGB").resize((cell, cell))
        canvas.paste(img, (x, y))
        draw.rectangle([x, y, x + cell - 1, y + cell - 1], outline=(22, 163, 74), width=2)
        draw.text((x + 2, y + cell + 2), f"REAL | {rec['video_id']}", fill=(21, 128, 61))

    offset_x = cols_half * (cell + pad) + 16
    for i, rec in enumerate(sel_f):
        r_idx, c_idx = divmod(i, cols_half)
        x = offset_x + c_idx * (cell + pad)
        y = header_h + r_idx * (cell + 22 + pad)
        img = Image.open(ROOT_DIR / rec["filepath"]).convert("RGB").resize((cell, cell))
        canvas.paste(img, (x, y))
        draw.rectangle([x, y, x + cell - 1, y + cell - 1], outline=(220, 38, 38), width=2)
        draw.text((x + 2, y + cell + 2), f"{rec['category'][:9]}|{rec['video_id']}", fill=(185, 28, 28))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(out_path))
    if ARTIFACT_DIR.exists():
        canvas.save(str(ARTIFACT_DIR / out_path.name))


def write_split_csv(path: Path, recs: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["filepath", "label", "class_name", "video_id", "category", "dataset_name", "width", "height"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in recs:
            w.writerow({k: r[k] for k in fields})


def main():
    catalog = json.loads(CATALOG_PATH.read_text(encoding="utf-8"))

    # Actor groups (strictly disjoint, 025-029 strictly excluded!)
    # Find all actors in 000-164 that exist in ALL 5 categories
    def is_fully_paired(aid: str) -> bool:
        return all(aid in catalog[c] for c in CATEGORIES)

    train_actors = [f"{i:03d}" for i in list(range(0, 20)) + list(range(45, 145)) if is_fully_paired(f"{i:03d}")]
    val_actors = [f"{i:03d}" for i in list(range(20, 25)) + list(range(30, 45)) + list(range(145, 150)) if is_fully_paired(f"{i:03d}")]
    extra_test_actors = [f"{i:03d}" for i in range(150, 165) if is_fully_paired(f"{i:03d}")]

    logger.info("Paired actors -> Train: %d | Val: %d | Extra Multi-Method Test: %d",
                len(train_actors), len(val_actors), len(extra_test_actors))

    all_actors = train_actors + val_actors + extra_test_actors
    # Safety assert: test actors 025-029 NEVER included
    for forbidden in ["025", "026", "027", "028", "029"]:
        assert forbidden not in all_actors, f"Leakage guard triggered for {forbidden}!"

    download_tasks = []
    for aid in all_actors:
        for c in CATEGORIES:
            download_tasks.append((c, catalog[c][aid]["name"]))

    logger.info("Downloading / verifying %d videos across %d actors...", len(download_tasks), len(all_actors))
    downloaded_map: Dict[Tuple[str, str], Path] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        futures = [pool.submit(download_one, t) for t in download_tasks]
        done_count = 0
        for fut in concurrent.futures.as_completed(futures):
            cat, fname, p = fut.result()
            done_count += 1
            if p is not None:
                downloaded_map[(cat, fname)] = p
            if done_count % 100 == 0 or done_count == len(download_tasks):
                logger.info("Download progress: %d / %d videos ready", done_count, len(download_tasks))

    extractor = FaceExtractor()

    def process_actor_group(actors: List[str], real_n: int, fake_per_method_n: int) -> List[Dict]:
        recs = []
        for idx, aid in enumerate(actors, 1):
            orig_name = catalog["original"][aid]["name"]
            orig_path = downloaded_map.get(("original", orig_name))
            if orig_path is None:
                continue
            real_crops = extract_even_frames(orig_path, "original", aid, real_n, EXP_REAL_DIR, extractor)

            fake_crops = []
            for m in FAKE_METHODS:
                m_name = catalog[m][aid]["name"]
                m_path = downloaded_map.get((m, m_name))
                if m_path is not None:
                    fake_crops.extend(
                        extract_even_frames(m_path, m, aid, fake_per_method_n, EXP_FAKE_DIR, extractor)
                    )

            # Only include actor if both real and fake crops succeeded to keep strict pairing
            if real_crops and fake_crops:
                recs.extend(real_crops)
                recs.extend(fake_crops)

            if idx % 25 == 0 or idx == len(actors):
                logger.info("Extraction progress: %d/%d actors (%d total crops)", idx, len(actors), len(recs))
        return recs

    logger.info("Extracting paired face crops for Train...")
    train_recs = process_actor_group(train_actors, real_n=12, fake_per_method_n=3)
    logger.info("Extracting paired face crops for Validation...")
    val_recs = process_actor_group(val_actors, real_n=8, fake_per_method_n=2)
    logger.info("Extracting paired face crops for Multi-Method Test...")
    mm_test_recs = process_actor_group(extra_test_actors, real_n=8, fake_per_method_n=2)

    write_split_csv(SPLITS_V2_DIR / "train.csv", train_recs)
    write_split_csv(SPLITS_V2_DIR / "validation.csv", val_recs)
    write_split_csv(SPLITS_V2_DIR / "test_multimethod.csv", mm_test_recs)

    # Copy baseline held-out test set untouched into splits_v2/test.csv for apples-to-apples benchmark
    baseline_test = ROOT_DIR / "data" / "splits_baseline_v1" / "test.csv"
    (SPLITS_V2_DIR / "test.csv").write_text(baseline_test.read_text(encoding="utf-8"), encoding="utf-8")

    build_verification_grid(train_recs, ROOT_DIR / "data" / "dataset_verification_grid_expanded.png")

    for name, recs in [("train", train_recs), ("validation", val_recs), ("test_multimethod", mm_test_recs)]:
        n_r = sum(1 for r in recs if r["label"] == 0)
        n_f = sum(1 for r in recs if r["label"] == 1)
        logger.info("SPLIT %s: Total=%d | Real=%d | Fake=%d | Actors=%d", name, len(recs), n_r, n_f, len(set(r["video_id"] for r in recs)))


if __name__ == "__main__":
    main()
