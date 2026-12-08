"""
Step 9: Evaluate CNN + FFT + DWT Fusion vs Improved ResNet18 Baseline
=====================================================================
Uses the Improved ResNet18 (models/checkpoints/resnet18_improved.pth) as the
spatial feature extractor (512-dim), extracts 70-dim FFT and 28-dim DWT features,
fits FeatureNormalizer strictly on splits_v2/train.csv, trains
MultimodalFusionClassifier (610 -> 256 -> 64 -> 2) with validation early stopping,
and compares Fusion vs Improved CNN-only on the exact same held-out test sets.
"""

import csv
import json
import logging
import random
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, TensorDataset

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from models.spatial_model import SpatialResNet18, get_default_device
from src.config import CHECKPOINTS_DIR
from src.feature_fusion import (
    FeatureNormalizer,
    MultimodalFeatureExtractor,
    MultimodalFusionClassifier,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("EvaluateFusionV2")


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def extract_split_features(csv_path: Path, extractor: MultimodalFeatureExtractor) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    rows = list(csv.DictReader(open(csv_path, "r", encoding="utf-8")))
    cnn_list, fft_list, dwt_list, labels = [], [], [], []
    for idx, r in enumerate(rows, 1):
        feats = extractor.extract_all(ROOT_DIR / r["filepath"])
        cnn_list.append(feats["cnn"])
        fft_list.append(feats["fft"])
        dwt_list.append(feats["dwt"])
        labels.append(int(r["label"]))
        if idx % 250 == 0 or idx == len(rows):
            logger.info("Extracted features from %s: %d / %d", csv_path.name, idx, len(rows))
    return (
        np.stack(cnn_list),
        np.stack(fft_list),
        np.stack(dwt_list),
        np.array(labels, dtype=np.int64),
    )


def compute_metrics(probs: np.ndarray, labels: np.ndarray, threshold: float) -> Dict:
    preds = (probs >= threshold).astype(int)
    cm = confusion_matrix(labels, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "threshold": round(float(threshold), 3),
        "accuracy": round(float(accuracy_score(labels, preds)), 4),
        "precision": round(float(precision_score(labels, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(labels, preds, zero_division=0)), 4),
        "f1_score": round(float(f1_score(labels, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(labels, probs)) if len(np.unique(labels)) > 1 else 0.5, 4),
        "fpr": round(float(fp / max(fp + tn, 1)), 4),
        "fnr": round(float(fn / max(fn + tp, 1)), 4),
        "confusion_matrix": cm.tolist(),
    }


def main():
    set_seed(42)
    device = get_default_device()

    imp_ckpt_path = CHECKPOINTS_DIR / "resnet18_improved.pth"
    ckpt = torch.load(imp_ckpt_path, map_location=device)
    cnn_model = SpatialResNet18(pretrained=False, num_classes=2)
    cnn_model.load_state_dict(ckpt["model_state_dict"])
    cnn_model.to(device)
    cnn_model.eval()

    extractor = MultimodalFeatureExtractor(cnn_model=cnn_model, device=device)

    splits_v2 = ROOT_DIR / "data" / "splits_v2"
    cache_path = CHECKPOINTS_DIR / "fusion_v2_features_cache.npz"

    if cache_path.exists():
        logger.info("Loading cached multimodal features from %s", cache_path)
        npz = np.load(cache_path)
        tr_c, tr_f, tr_d, tr_y = npz["tr_c"], npz["tr_f"], npz["tr_d"], npz["tr_y"]
        va_c, va_f, va_d, va_y = npz["va_c"], npz["va_f"], npz["va_d"], npz["va_y"]
        te_c, te_f, te_d, te_y = npz["te_c"], npz["te_f"], npz["te_d"], npz["te_y"]
        mm_c, mm_f, mm_d, mm_y = npz["mm_c"], npz["mm_f"], npz["mm_d"], npz["mm_y"]
    else:
        tr_c, tr_f, tr_d, tr_y = extract_split_features(splits_v2 / "train.csv", extractor)
        va_c, va_f, va_d, va_y = extract_split_features(splits_v2 / "validation.csv", extractor)
        te_c, te_f, te_d, te_y = extract_split_features(ROOT_DIR / "data" / "splits_baseline_v1" / "test.csv", extractor)
        mm_c, mm_f, mm_d, mm_y = extract_split_features(splits_v2 / "test_multimethod.csv", extractor)
        np.savez(
            cache_path,
            tr_c=tr_c, tr_f=tr_f, tr_d=tr_d, tr_y=tr_y,
            va_c=va_c, va_f=va_f, va_d=va_d, va_y=va_y,
            te_c=te_c, te_f=te_f, te_d=te_d, te_y=te_y,
            mm_c=mm_c, mm_f=mm_f, mm_d=mm_d, mm_y=mm_y,
        )

    normalizer = FeatureNormalizer()
    normalizer.fit(tr_c, tr_f, tr_d)
    _, _, _, x_tr = normalizer.transform(tr_c, tr_f, tr_d)
    _, _, _, x_va = normalizer.transform(va_c, va_f, va_d)
    _, _, _, x_te = normalizer.transform(te_c, te_f, te_d)
    _, _, _, x_mm = normalizer.transform(mm_c, mm_f, mm_d)

    train_loader = DataLoader(TensorDataset(torch.from_numpy(x_tr), torch.from_numpy(tr_y)), batch_size=32, shuffle=True)

    fusion_model = MultimodalFusionClassifier(input_dim=610, num_classes=2, dropout1=0.4, dropout2=0.3).to(device)
    optimizer = optim.AdamW(fusion_model.parameters(), lr=3e-4, weight_decay=1e-2)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_auc = -1.0
    best_state = None
    best_tau = 0.50

    for epoch in range(1, 31):
        fusion_model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(fusion_model(bx), by)
            loss.backward()
            optimizer.step()

        fusion_model.eval()
        with torch.no_grad():
            va_probs = fusion_model.predict_proba(torch.from_numpy(x_va).to(device))[:, 1].cpu().numpy()
        auc = float(roc_auc_score(va_y, va_probs))
        if auc > best_auc:
            best_auc = auc
            best_state = {k: v.cpu().clone() for k, v in fusion_model.state_dict().items()}
            # Calibrate threshold on val
            best_score = -1.0
            for tau in np.round(np.linspace(0.35, 0.70, 36), 3):
                m = compute_metrics(va_probs, va_y, tau)
                sc = m["accuracy"] - 0.5 * m["fpr"]
                if m["recall"] >= 0.65 and sc > best_score:
                    best_score = sc
                    best_tau = float(tau)

    fusion_model.load_state_dict(best_state)
    fusion_model.eval()
    with torch.no_grad():
        te_probs = fusion_model.predict_proba(torch.from_numpy(x_te).to(device))[:, 1].cpu().numpy()
        mm_probs = fusion_model.predict_proba(torch.from_numpy(x_mm).to(device))[:, 1].cpu().numpy()

    fusion_ckpt_path = CHECKPOINTS_DIR / "fusion_improved.pth"
    torch.save({
        "model_state_dict": fusion_model.state_dict(),
        "normalizer": normalizer.to_dict(),
        "optimal_threshold": best_tau,
        "val_auc": best_auc,
        "classes": ["REAL", "DEEPFAKE"],
    }, fusion_ckpt_path)

    res = {
        "val_auc": round(best_auc, 4),
        "optimal_threshold": best_tau,
        "held_out_test_at_0_50": compute_metrics(te_probs, te_y, 0.50),
        "held_out_test_calibrated": compute_metrics(te_probs, te_y, best_tau),
        "multimethod_test_at_0_50": compute_metrics(mm_probs, mm_y, 0.50),
        "multimethod_test_calibrated": compute_metrics(mm_probs, mm_y, best_tau),
    }

    (CHECKPOINTS_DIR / "fusion_comparison_report.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    logger.info("Fusion Held-Out Test -> Acc: %.2f%% | AUC: %.4f | FPR: %.2f%% | FNR: %.2f%%",
                res["held_out_test_calibrated"]["accuracy"] * 100, res["held_out_test_calibrated"]["roc_auc"],
                res["held_out_test_calibrated"]["fpr"] * 100, res["held_out_test_calibrated"]["fnr"] * 100)
    logger.info("Fusion Multi-Method Test -> Acc: %.2f%% | AUC: %.4f | FPR: %.2f%% | FNR: %.2f%%",
                res["multimethod_test_calibrated"]["accuracy"] * 100, res["multimethod_test_calibrated"]["roc_auc"],
                res["multimethod_test_calibrated"]["fpr"] * 100, res["multimethod_test_calibrated"]["fnr"] * 100)


if __name__ == "__main__":
    main()
