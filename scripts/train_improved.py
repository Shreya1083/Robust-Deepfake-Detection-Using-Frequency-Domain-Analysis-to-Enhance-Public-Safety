"""
Step 6: Improved Spatial ResNet18 Training Script
================================================
Addresses root causes identified in the Step 3 & Step 4 error/dataset audit:
1. Trains on expanded paired FaceForensics++ C23 dataset (data/splits_v2/train.csv)
   spanning ~120 unique actors paired 1:1 across original, Deepfakes, Face2Face,
   FaceSwap, and NeuralTextures.
2. Unfreezes full ResNet18 backbone with discriminative layer-wise learning rates
   so mid/low-level conv filters adapt to facial blending seams and skin textures.
3. Applies artifact-preserving training-only augmentations (horizontal flip, mild
   affine framing jitter, mild color jitter) without destructive blurring.
4. Uses class-weighted CrossEntropyLoss with mild label smoothing (0.05), AdamW,
   CosineAnnealingLR, early stopping, and validation ROC-AUC checkpoint selection.
5. Saves separately to models/checkpoints/resnet18_improved.pth (preserving baseline_v1).
"""

import json
import logging
import random
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from torch.utils.data import DataLoader
from torchvision import transforms

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from models.spatial_model import SpatialResNet18, get_default_device
from src.config import CHECKPOINTS_DIR
from src.dataset_loader import DeepfakeFaceDataset, get_spatial_transforms

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("TrainImproved")

SPLITS_V2_DIR = ROOT_DIR / "data" / "splits_v2"


def set_seed(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_improved_train_transforms(input_size: Tuple[int, int] = (224, 224)) -> transforms.Compose:
    """Training-only transforms that add framing/lighting robustness without destroying forgery cues."""
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    return transforms.Compose([
        transforms.Resize(input_size),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomAffine(degrees=7, translate=(0.04, 0.04), scale=(0.95, 1.05)),
        transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std),
        transforms.RandomErasing(p=0.10, scale=(0.02, 0.06)),
    ])


def train_epoch(model, loader, criterion, optimizer, device) -> Tuple[float, float]:
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.0)
        optimizer.step()

        total_loss += loss.item() * images.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(labels).sum().item()
        total += labels.size(0)
    return total_loss / max(total, 1), correct / max(total, 1)


def evaluate(model, loader, criterion, device) -> Dict:
    model.eval()
    total_loss, total = 0.0, 0
    all_probs_fake, all_labels = [], []

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            total_loss += loss.item() * images.size(0)
            total += labels.size(0)

            probs = torch.softmax(outputs, dim=1)[:, 1]
            all_probs_fake.extend(probs.cpu().numpy().tolist())
            all_labels.extend(labels.cpu().numpy().tolist())

    probs_arr = np.array(all_probs_fake)
    labels_arr = np.array(all_labels)
    preds_50 = (probs_arr >= 0.50).astype(int)

    acc = float(accuracy_score(labels_arr, preds_50))
    auc = float(roc_auc_score(labels_arr, probs_arr)) if len(np.unique(labels_arr)) > 1 else 0.5
    f1 = float(f1_score(labels_arr, preds_50, zero_division=0))

    return {
        "loss": total_loss / max(total, 1),
        "acc": acc,
        "auc": auc,
        "f1": f1,
        "probs": probs_arr,
        "labels": labels_arr,
    }


def sweep_thresholds(probs: np.ndarray, labels: np.ndarray):
    rows = []
    for tau in np.round(np.linspace(0.25, 0.75, 51), 3):
        preds = (probs >= tau).astype(int)
        tp = int(((preds == 1) & (labels == 1)).sum())
        fp = int(((preds == 1) & (labels == 0)).sum())
        tn = int(((preds == 0) & (labels == 0)).sum())
        fn = int(((preds == 0) & (labels == 1)).sum())
        fpr = fp / max(fp + tn, 1)
        fnr = fn / max(fn + tp, 1)
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        acc = (tp + tn) / max(len(labels), 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-6)
        rows.append({
            "threshold": float(tau),
            "fpr": round(fpr, 4),
            "fnr": round(fnr, 4),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "accuracy": round(acc, 4),
            "f1": round(f1, 4),
            "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        })
    return rows


def select_best_threshold(sweep_rows) -> Dict:
    """
    Choose threshold on validation set minimizing FPR (real flagged as fake)
    while keeping FNR controlled (Recall >= 0.65 if achievable) and maximizing balanced accuracy.
    """
    candidates = [r for r in sweep_rows if r["recall"] >= 0.65 and r["fpr"] <= 0.25]
    if not candidates:
        candidates = [r for r in sweep_rows if r["recall"] >= 0.55] or sweep_rows
    best = max(candidates, key=lambda r: (r["accuracy"] - 0.5 * r["fpr"], -abs(r["threshold"] - 0.50)))
    return best


def main():
    set_seed(42)
    device = get_default_device()
    logger.info("Training Improved ResNet18 on device: %s", device)

    train_csv = SPLITS_V2_DIR / "train.csv"
    val_csv = SPLITS_V2_DIR / "validation.csv"

    train_ds = DeepfakeFaceDataset(train_csv, transform=get_improved_train_transforms())
    val_ds = DeepfakeFaceDataset(val_csv, transform=get_spatial_transforms(is_train=False))

    # Compute class weights from training labels only
    train_labels = np.array([s[1] for s in train_ds.samples])
    n_real = int((train_labels == 0).sum())
    n_fake = int((train_labels == 1).sum())
    logger.info("Train dataset: %d samples (Real=%d, Fake=%d) | Val dataset: %d samples",
                len(train_ds), n_real, n_fake, len(val_ds))

    w0 = len(train_labels) / (2.0 * max(n_real, 1))
    w1 = len(train_labels) / (2.0 * max(n_fake, 1))
    class_weights = torch.tensor([w0, w1], dtype=torch.float32, device=device)

    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=32, shuffle=False, num_workers=0)

    model = SpatialResNet18(pretrained=True, num_classes=2, dropout_rate=0.4, freeze_backbone=False)
    model.freeze_backbone_layers(freeze=False)  # Unfreeze full backbone for facial forgery adaptation
    model.to(device)

    # Discriminative layer-wise learning rates
    early_params = [
        p for name, p in model.backbone.named_parameters()
        if not name.startswith("layer3") and not name.startswith("layer4")
    ]
    optimizer = optim.AdamW([
        {"params": early_params, "lr": 2e-5},
        {"params": model.backbone.layer3.parameters(), "lr": 5e-5},
        {"params": model.backbone.layer4.parameters(), "lr": 1e-4},
        {"params": model.classifier.parameters(), "lr": 5e-4},
    ], weight_decay=1e-2)

    max_epochs = 15
    patience = 5
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=0.05)
    eval_criterion = nn.CrossEntropyLoss()
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs, eta_min=1e-6)

    save_path = CHECKPOINTS_DIR / "resnet18_improved.pth"
    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": [], "val_auc": []}

    best_score = -1.0
    best_epoch = 0
    no_improve = 0
    best_sweep = []

    for epoch in range(1, max_epochs + 1):
        t_loss, t_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_res = evaluate(model, val_loader, eval_criterion, device)
        scheduler.step()

        history["train_loss"].append(round(t_loss, 4))
        history["train_acc"].append(round(t_acc, 4))
        history["val_loss"].append(round(val_res["loss"], 4))
        history["val_acc"].append(round(val_res["acc"], 4))
        history["val_auc"].append(round(val_res["auc"], 4))

        logger.info(
            "Epoch [%2d/%d] Train Loss: %.4f Acc: %.2f%% | Val Loss: %.4f Acc: %.2f%% AUC: %.4f F1: %.4f",
            epoch, max_epochs, t_loss, t_acc * 100, val_res["loss"], val_res["acc"] * 100, val_res["auc"], val_res["f1"]
        )

        # Selection metric: Validation ROC-AUC (primary) + Val Acc tiebreaker
        score = val_res["auc"] + 0.1 * val_res["acc"]
        if score > best_score:
            best_score = score
            best_epoch = epoch
            no_improve = 0
            best_sweep = sweep_thresholds(val_res["probs"], val_res["labels"])
            opt = select_best_threshold(best_sweep)

            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_loss": val_res["loss"],
                "val_acc": val_res["acc"],
                "val_auc": val_res["auc"],
                "optimal_threshold": opt["threshold"],
                "threshold_metrics": opt,
                "classes": ["REAL", "DEEPFAKE"],
                "num_classes": 2,
                "dataset": "FaceForensics++ C23 Expanded Paired (v2)",
            }, save_path)
            logger.info("--> Saved BEST Improved ResNet18 at Epoch %d (Val AUC=%.4f, Val Acc=%.2f%%, Tau=%.2f)",
                        epoch, val_res["auc"], val_res["acc"] * 100, opt["threshold"])
        else:
            no_improve += 1
            if no_improve >= patience:
                logger.info("Early stopping triggered after %d epochs without Val AUC improvement.", patience)
                break

    with open(CHECKPOINTS_DIR / "improved_training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)
    with open(CHECKPOINTS_DIR / "improved_threshold_sweep.json", "w", encoding="utf-8") as f:
        json.dump(best_sweep, f, indent=2)

    logger.info("Training finished. Best Epoch: %d | Best Val Score: %.4f", best_epoch, best_score)


if __name__ == "__main__":
    main()
