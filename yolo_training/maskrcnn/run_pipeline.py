"""
End-to-end Mask R-CNN pipeline.

  1. Preprocess  (4x4 binning + JSON -> COCO)
  2. Train       (Mask R-CNN with early stopping)
  3. Evaluate    (val set TP/FP/TN/FN)

Usage:
    python run_pipeline.py                  # full pipeline
    python run_pipeline.py --skip-preprocess
    python run_pipeline.py --epochs 80
"""

import argparse
import sys
import time
from pathlib import Path
from datetime import datetime

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from config import DATASET_DIR, TRAINING_CONFIG


def banner(step, title):
    print(f"\n{'#' * 70}")
    print(f"#  STEP {step}: {title}")
    print(f"{'#' * 70}\n")


def main():
    p = argparse.ArgumentParser(description="Mask R-CNN pipeline")
    p.add_argument("--skip-preprocess", action="store_true")
    p.add_argument("--skip-training", action="store_true")
    p.add_argument("--resume", type=str, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--patience", type=int, default=None)
    p.add_argument("--binary", action="store_true")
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

    t0 = time.time()
    print("=" * 70)
    print(f"  MASK R-CNN PIPELINE  ({datetime.now():%Y-%m-%d %H:%M:%S})")
    print("=" * 70)

    # Step 1
    if not args.skip_preprocess:
        banner(1, "PREPROCESSING")
        from preprocess_to_coco import preprocess
        preprocess(val_ratio=cfg.val_ratio, seed=cfg.seed)
    else:
        print("\n  [Skipping preprocessing]")

    # Step 2
    if not args.skip_training:
        banner(2, "TRAINING")
        from train import train_model
        train_model(cfg, args.resume)
    else:
        print("\n  [Skipping training]")

    # Step 3
    banner(3, "EVALUATION")
    from inference import DefectDetector
    import json, cv2

    ckpt = DATASET_DIR / "checkpoints" / "best_model.pth"
    if not ckpt.exists():
        print("No best_model.pth found, skipping evaluation")
    else:
        detector = DefectDetector(checkpoint_path=ckpt, score_threshold=cfg.score_threshold)
        ann_path = DATASET_DIR / "annotations" / "val.json"
        img_dir = DATASET_DIR / "images" / "val"
        with open(ann_path) as f:
            coco = json.load(f)
        img_anns = {}
        for ann in coco.get("annotations", []):
            img_anns.setdefault(ann["image_id"], []).append(ann)

        tp = fp = fn = tn = 0
        for info in coco["images"]:
            img = cv2.imread(str(img_dir / info["file_name"]))
            if img is None:
                continue
            result = detector.predict(img)
            has_gt = info["id"] in img_anns and len(img_anns[info["id"]]) > 0
            if has_gt and result["has_defect"]:     tp += 1
            elif has_gt:                             fn += 1
            elif result["has_defect"]:               fp += 1
            else:                                    tn += 1

        total = tp + fp + fn + tn
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-8)
        print(f"\n  TP={tp}  FP={fp}  FN={fn}  TN={tn}")
        print(f"  Precision={prec:.4f}  Recall={rec:.4f}  F1={f1:.4f}")

    elapsed = time.time() - t0
    print(f"\n{'=' * 70}")
    print(f"  PIPELINE COMPLETE  ({int(elapsed // 60)}m {int(elapsed % 60)}s)")
    print(f"  Output: {DATASET_DIR}")
    print(f"{'=' * 70}")


if __name__ == "__main__":
    main()
