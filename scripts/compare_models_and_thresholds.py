"""
Step 7 & Step 8: Baseline vs Improved ResNet18 Comparison + Validation Threshold Table
====================================================================================
Evaluates:
1. Baseline ResNet18 (models/baseline_v1/resnet18_best.pth)
2. Improved ResNet18 (models/checkpoints/resnet18_improved.pth)
on the EXACT same held-out test set (data/splits_baseline_v1/test.csv)
and optionally on the multi-method held-out test set (data/splits_v2/test_multimethod.csv).

Also computes the full Validation-only Threshold Comparison Table (FPR, FNR,
Precision, Recall, Accuracy) on data/splits_v2/validation.csv.
"""

import json
import logging
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from models.spatial_model import SpatialResNet18, get_default_device
from src.config import CHECKPOINTS_DIR
from src.dataset_loader import DeepfakeFaceDataset, get_spatial_transforms

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("CompareModels")

ARTIFACT_DIR = Path(r"C:\Users\Shreya itagi\.gemini\antigravity\brain\c591f454-07df-4b27-bc7a-d87037631922")


def predict_probs(ckpt_path: Path, csv_path: Path, device: torch.device) -> Tuple[np.ndarray, np.ndarray, Dict]:
    ckpt = torch.load(ckpt_path, map_location=device)
    model = SpatialResNet18(pretrained=False, num_classes=ckpt.get("num_classes", 2))
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    ds = DeepfakeFaceDataset(csv_path, transform=get_spatial_transforms(is_train=False))
    loader = DataLoader(ds, batch_size=32, shuffle=False, num_workers=0)

    probs_list, labels_list = [], []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            p = torch.softmax(model(x), dim=1)[:, 1].cpu().numpy()
            probs_list.extend(p.tolist())
            labels_list.extend(y.numpy().tolist())

    return np.array(probs_list), np.array(labels_list), ckpt


def compute_metrics(probs: np.ndarray, labels: np.ndarray, threshold: float) -> Dict:
    preds = (probs >= threshold).astype(int)
    acc = float(accuracy_score(labels, preds))
    prec = float(precision_score(labels, preds, zero_division=0))
    rec = float(recall_score(labels, preds, zero_division=0))
    f1 = float(f1_score(labels, preds, zero_division=0))
    auc = float(roc_auc_score(labels, probs)) if len(np.unique(labels)) > 1 else 0.5
    cm = confusion_matrix(labels, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    fpr = float(fp / max(fp + tn, 1))
    fnr = float(fn / max(fn + tp, 1))
    return {
        "threshold": round(float(threshold), 3),
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": round(auc, 4),
        "fpr": round(fpr, 4),
        "fnr": round(fnr, 4),
        "confusion_matrix": cm.tolist(),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "n_samples": int(len(labels)),
    }


def save_side_by_side_cm(cm_base: List[List[int]], cm_imp: List[List[int]], out_path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4), facecolor="#F8FAFC")
    labels = ["REAL", "DEEPFAKE"]
    titles = ["Baseline ResNet18 (v1)", "Improved ResNet18 (v2)"]
    for ax, cm, title in zip(axes, [cm_base, cm_imp], titles):
        sns.heatmap(np.array(cm), annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=ax, cbar=False)
        ax.set_title(title, fontsize=11, color="#0F172A", pad=10)
        ax.set_xlabel("Predicted", color="#334155")
        ax.set_ylabel("Ground Truth", color="#334155")
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(str(out_path), dpi=200, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close()
    if ARTIFACT_DIR.exists():
        plt.close("all")
        import shutil
        shutil.copy2(out_path, ARTIFACT_DIR / out_path.name)


def main():
    device = get_default_device()
    base_ckpt = ROOT_DIR / "models" / "baseline_v1" / "resnet18_best.pth"
    imp_ckpt = CHECKPOINTS_DIR / "resnet18_improved.pth"

    val_v2_csv = ROOT_DIR / "data" / "splits_v2" / "validation.csv"
    test_base_csv = ROOT_DIR / "data" / "splits_baseline_v1" / "test.csv"
    test_mm_csv = ROOT_DIR / "data" / "splits_v2" / "test_multimethod.csv"

    # 1. Evaluate Baseline & Improved on the exact same held-out test set (test_base_csv)
    b_probs, b_labels, b_meta = predict_probs(base_ckpt, test_base_csv, device)
    b_tau = float(b_meta.get("optimal_threshold", 0.51))
    b_test_metrics = compute_metrics(b_probs, b_labels, b_tau)

    i_probs, i_labels, i_meta = predict_probs(imp_ckpt, test_base_csv, device)
    i_tau = float(i_meta.get("optimal_threshold", 0.50))
    i_test_metrics_at_50 = compute_metrics(i_probs, i_labels, 0.50)
    i_test_metrics_calib = compute_metrics(i_probs, i_labels, i_tau)

    # 2. Validation-only threshold table for Improved model (Step 8)
    val_probs, val_labels, _ = predict_probs(imp_ckpt, val_v2_csv, device)
    val_thresh_rows = []
    for tau in [0.35, 0.40, 0.45, 0.50, 0.51, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.88, 0.90, 0.92, 0.95]:
        val_thresh_rows.append(compute_metrics(val_probs, val_labels, tau))
    if round(i_tau, 3) not in [r["threshold"] for r in val_thresh_rows]:
        val_thresh_rows.append(compute_metrics(val_probs, val_labels, i_tau))
        val_thresh_rows.sort(key=lambda r: r["threshold"])

    # 3. Also evaluate both on Multi-Method unseen actors test set (test_multimethod.csv)
    mm_results = {}
    if test_mm_csv.exists():
        b_mm_probs, b_mm_labels, _ = predict_probs(base_ckpt, test_mm_csv, device)
        i_mm_probs, i_mm_labels, _ = predict_probs(imp_ckpt, test_mm_csv, device)
        mm_results = {
            "baseline_v1": compute_metrics(b_mm_probs, b_mm_labels, b_tau),
            "improved_v2_tau50": compute_metrics(i_mm_probs, i_mm_labels, 0.50),
            "improved_v2_calibrated": compute_metrics(i_mm_probs, i_mm_labels, i_tau),
        }

    save_side_by_side_cm(
        b_test_metrics["confusion_matrix"],
        i_test_metrics_calib["confusion_matrix"],
        CHECKPOINTS_DIR / "baseline_vs_improved_cm.png",
    )

    report = {
        "held_out_test_set": str(test_base_csv.relative_to(ROOT_DIR)),
        "baseline_v1": b_test_metrics,
        "improved_v2_at_0_50": i_test_metrics_at_50,
        "improved_v2_calibrated": i_test_metrics_calib,
        "validation_threshold_table": val_thresh_rows,
        "multimethod_test_comparison": mm_results,
    }

    out_json = CHECKPOINTS_DIR / "model_comparison_report.json"
    out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    logger.info("Baseline Test -> Acc: %.2f%% | AUC: %.4f | FPR: %.2f%% | FNR: %.2f%%",
                b_test_metrics["accuracy"] * 100, b_test_metrics["roc_auc"],
                b_test_metrics["fpr"] * 100, b_test_metrics["fnr"] * 100)
    logger.info("Improved Test (tau=%.2f) -> Acc: %.2f%% | AUC: %.4f | FPR: %.2f%% | FNR: %.2f%%",
                i_tau, i_test_metrics_calib["accuracy"] * 100, i_test_metrics_calib["roc_auc"],
                i_test_metrics_calib["fpr"] * 100, i_test_metrics_calib["fnr"] * 100)
    if mm_results:
        logger.info("Multi-Method Unseen Test -> Base Acc: %.2f%% (AUC %.4f) | Improved Acc: %.2f%% (AUC %.4f)",
                    mm_results["baseline_v1"]["accuracy"] * 100, mm_results["baseline_v1"]["roc_auc"],
                    mm_results["improved_v2_calibrated"]["accuracy"] * 100, mm_results["improved_v2_calibrated"]["roc_auc"])


if __name__ == "__main__":
    main()
