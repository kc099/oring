"""
Mask R-CNN Training for defect detection.

Reads the COCO-format dataset prepared by preprocess_to_coco.py and
trains a Mask R-CNN (ResNet-50 FPN) with early stopping.

Usage:
    python train.py                     # defaults
    python train.py --epochs 80         # override epochs
    python train.py --resume latest.pth # resume
"""

import argparse
import json
import time
import gc
from pathlib import Path
from datetime import datetime

import torch
import torch.utils.data
from torch.utils.tensorboard import SummaryWriter

from torchvision.models.detection import maskrcnn_resnet50_fpn, MaskRCNN_ResNet50_FPN_Weights
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

from config import DATASET_DIR, TRAINING_CONFIG, effective_num_classes
from dataset import DefectDataset, get_train_transforms, get_val_transforms, collate_fn


# ── Model ────────────────────────────────────────────────────────────────

def build_maskrcnn(num_classes: int = 2, cfg=TRAINING_CONFIG):
    weights = MaskRCNN_ResNet50_FPN_Weights.DEFAULT if cfg.pretrained else None
    model = maskrcnn_resnet50_fpn(
        weights=weights,
        trainable_backbone_layers=cfg.trainable_backbone_layers,
    )
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)

    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, 256, num_classes)
    return model


# ── Training helpers ─────────────────────────────────────────────────────

def train_one_epoch(model, optimizer, data_loader, device, scaler=None):
    model.train()
    total_loss = 0.0
    n = 0
    for batch_idx, (images, targets) in enumerate(data_loader):
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        optimizer.zero_grad()

        if scaler is not None:
            with torch.amp.autocast("cuda"):
                loss_dict = model(images, targets)
                losses = sum(loss for loss in loss_dict.values())
            scaler.scale(losses).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss_dict = model(images, targets)
            losses = sum(loss for loss in loss_dict.values())
            losses.backward()
            optimizer.step()

        total_loss += losses.item()
        n += 1
        if batch_idx % 10 == 0:
            items = {k: f"{v.item():.4f}" for k, v in loss_dict.items()}
            print(f"    Batch {batch_idx}/{len(data_loader)} | Loss: {losses.item():.4f} | {items}")
    return total_loss / max(n, 1)


@torch.no_grad()
def evaluate(model, data_loader, device):
    model.train()  # keep train mode to get losses
    total_loss = 0.0
    n = 0
    for images, targets in data_loader:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        valid_imgs = [img for img, tgt in zip(images, targets) if tgt["boxes"].shape[0] > 0]
        valid_tgts = [tgt for tgt in targets if tgt["boxes"].shape[0] > 0]
        if not valid_imgs:
            continue

        loss_dict = model(valid_imgs, valid_tgts)
        total_loss += sum(v.item() for v in loss_dict.values())
        n += 1
    return total_loss / max(n, 1)


@torch.no_grad()
def evaluate_detection(model, data_loader, device, score_threshold=0.5):
    model.eval()
    tp = fp = fn = tn = 0
    for images, targets in data_loader:
        images = [img.to(device) for img in images]
        outputs = model(images)
        for output, target in zip(outputs, targets):
            has_gt = target["boxes"].shape[0] > 0
            scores = output["scores"].cpu().numpy()
            has_pred = (scores >= score_threshold).any() if len(scores) > 0 else False
            if has_gt and has_pred:
                tp += 1
            elif has_gt and not has_pred:
                fn += 1
            elif not has_gt and has_pred:
                fp += 1
            else:
                tn += 1
    precision = tp / max(tp + fp, 1)
    recall = tp / max(tp + fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)
    return {"precision": precision, "recall": recall, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn, "tn": tn}


# ── Main training ───────────────────────────────────────────────────────

def train_model(cfg=TRAINING_CONFIG, resume_path=None):
    print("\n" + "=" * 80)
    print("TRAINING MASK R-CNN  (4x4 binned defect detection)")
    print("=" * 80)

    ann_dir = DATASET_DIR / "annotations"
    for split in ("train", "val"):
        if not (ann_dir / f"{split}.json").exists():
            print(f"ERROR: {ann_dir / f'{split}.json'} not found.")
            print("Run preprocess_to_coco.py first!")
            return

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    # Datasets
    train_ds = DefectDataset(
        DATASET_DIR / "images" / "train", ann_dir / "train.json",
        transforms=get_train_transforms(cfg), binary_mode=cfg.binary_mode)
    val_ds = DefectDataset(
        DATASET_DIR / "images" / "val", ann_dir / "val.json",
        transforms=get_val_transforms(), binary_mode=cfg.binary_mode)
    print(f"Train: {len(train_ds)},  Val: {len(val_ds)}")

    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True,
        num_workers=cfg.num_workers, collate_fn=collate_fn, pin_memory=True)
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.num_workers, collate_fn=collate_fn, pin_memory=True)

    n_cls = effective_num_classes(cfg)
    mode_str = "BINARY" if cfg.binary_mode else f"MULTI-CLASS ({n_cls})"
    print(f"Building Mask R-CNN [{mode_str}]")
    model = build_maskrcnn(num_classes=n_cls, cfg=cfg)
    model.to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=cfg.learning_rate,
                                momentum=cfg.momentum, weight_decay=cfg.weight_decay)
    lr_scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=cfg.lr_step_size,
                                                    gamma=cfg.lr_gamma)
    scaler = torch.amp.GradScaler("cuda") if cfg.mixed_precision and device.type == "cuda" else None

    start_epoch = 0
    best_val_loss = float("inf")
    patience_counter = 0

    ckpt_dir = DATASET_DIR / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if resume_path and Path(resume_path).exists():
        print(f"Resuming from {resume_path}")
        ckpt = torch.load(resume_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        lr_scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_val_loss = ckpt.get("best_val_loss", float("inf"))

    log_dir = DATASET_DIR / "runs" / datetime.now().strftime("%Y%m%d_%H%M%S")
    writer = SummaryWriter(str(log_dir))

    history = []
    print(f"\nTraining for {cfg.num_epochs} epochs  (patience={cfg.patience})")
    print(f"  Batch size: {cfg.batch_size},  LR: {cfg.learning_rate},  AMP: {cfg.mixed_precision}\n")

    for epoch in range(start_epoch, cfg.num_epochs):
        t0 = time.time()
        print(f"Epoch {epoch + 1}/{cfg.num_epochs}  (LR={optimizer.param_groups[0]['lr']:.6f})")

        train_loss = train_one_epoch(model, optimizer, train_loader, device, scaler)
        val_loss = evaluate(model, val_loader, device)
        det = evaluate_detection(model, val_loader, device, cfg.score_threshold)
        lr_scheduler.step()

        elapsed = time.time() - t0
        print(f"  Train loss: {train_loss:.4f}  |  Val loss: {val_loss:.4f}")
        print(f"  Detection — P: {det['precision']:.3f}  R: {det['recall']:.3f}  F1: {det['f1']:.3f}")
        print(f"  Time: {elapsed:.1f}s")

        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val", val_loss, epoch)
        for k, v in det.items():
            if isinstance(v, (int, float)):
                writer.add_scalar(f"Detection/{k}", v, epoch)

        history.append({
            "epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss,
            "detection": det, "lr": optimizer.param_groups[0]["lr"], "time": elapsed,
        })

        is_best = val_loss < best_val_loss
        if is_best:
            best_val_loss = val_loss
            patience_counter = 0
            print(f"  * New best model (val_loss={val_loss:.4f})")
        else:
            patience_counter += 1
            print(f"  Patience: {patience_counter}/{cfg.patience}")

        checkpoint = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": lr_scheduler.state_dict(),
            "best_val_loss": best_val_loss,
            "config": {"num_classes": n_cls, "binary_mode": cfg.binary_mode},
        }
        if is_best:
            torch.save(checkpoint, ckpt_dir / "best_model.pth")
        torch.save(checkpoint, ckpt_dir / "latest.pth")

        if patience_counter >= cfg.patience:
            print(f"\nEarly stopping at epoch {epoch + 1}")
            break
        print()

    writer.close()
    with open(DATASET_DIR / "training_history.json", "w") as f:
        json.dump(history, f, indent=2, default=str)

    # Cleanup
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print("\n" + "=" * 80)
    print(f"TRAINING COMPLETE")
    print(f"  Best val loss: {best_val_loss:.4f}")
    print(f"  Best model:    {ckpt_dir / 'best_model.pth'}")
    print(f"  TensorBoard:   tensorboard --logdir {log_dir}")
    print("=" * 80)


def main():
    p = argparse.ArgumentParser(description="Train Mask R-CNN for defect detection")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--patience", type=int, default=None)
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--binary", action="store_true", help="Binary mode (bg+defect)")
    args = p.parse_args()

    cfg = TRAINING_CONFIG
    if args.epochs:
        cfg.num_epochs = args.epochs
    if args.batch_size:
        cfg.batch_size = args.batch_size
    if args.lr:
        cfg.learning_rate = args.lr
    if args.patience:
        cfg.patience = args.patience
    if args.binary:
        cfg.binary_mode = True

    train_model(cfg, args.resume)


if __name__ == "__main__":
    main()
