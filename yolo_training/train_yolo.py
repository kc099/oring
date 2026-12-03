"""
YOLO Segmentation Model Training Script.

Reads images from  data/images/  and JSON polygon masks from  data/label/
inside the yolo_training folder.  Converts JSON masks to YOLO segmentation
format, applies 4×4 binning (2048×1536 → 512×384), splits 90 % train /
10 % val, then trains with early stopping.

After training, runs TP / FP / TN / FN evaluation on the val set.

Usage:
    python train_yolo.py                                   # defaults
    python train_yolo.py --model yolo11m-seg --epochs 200  # medium model
    python train_yolo.py --eval-only                       # eval only
    python train_yolo.py --prepare-only                    # prepare dataset only
"""

import argparse
import os
import json
import random
import shutil
import torch
import gc
import cv2
import yaml
import numpy as np
from pathlib import Path
from ultralytics import YOLO
import logging

# ── Setup ────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_IMAGES_DIR = os.path.join(SCRIPT_DIR, 'data', 'images')
RAW_LABELS_DIR = os.path.join(SCRIPT_DIR, 'data', 'label')
DATASET_DIR = os.path.join(SCRIPT_DIR, 'dataset')  # prepared YOLO dataset

# Source resolution & target after 4×4 binning
SRC_W, SRC_H = 2048, 1536
BIN_FACTOR = 4
DST_W, DST_H = SRC_W // BIN_FACTOR, SRC_H // BIN_FACTOR  # 512 × 384

# Category → class-id mapping (alphabetical)
CATEGORIES = {'cut': 0, 'deformation': 1, 'hole': 2, 'tear': 3}


# ═════════════════════════════════════════════════════════════════════════
#  Dataset preparation
# ═════════════════════════════════════════════════════════════════════════

def json_to_yolo_lines(json_path: str) -> list[str]:
    """Convert a JSON polygon mask file to YOLO segmentation label lines.

    Each line: ``class_id x1 y1 x2 y2 … xn yn``  (normalised 0-1 at the
    *binned* resolution 512×384).
    """
    with open(json_path, 'r') as f:
        data = json.load(f)

    lines = []
    for poly in data.get('polygons', []):
        cat = poly.get('category', '').lower()
        if cat not in CATEGORIES:
            logger.warning(f"Unknown category '{cat}' in {json_path}, skipping")
            continue
        cls_id = CATEGORIES[cat]
        points = poly.get('points', [])
        if len(points) < 3:
            continue
        coords = []
        for pt in points:
            # Scale pixel coords by binning factor then normalise
            nx = (pt['x'] / BIN_FACTOR) / DST_W
            ny = (pt['y'] / BIN_FACTOR) / DST_H
            nx = max(0.0, min(1.0, nx))
            ny = max(0.0, min(1.0, ny))
            coords.extend([f'{nx:.6f}', f'{ny:.6f}'])
        lines.append(f'{cls_id} ' + ' '.join(coords))
    return lines


def bin_image(src_path: str) -> np.ndarray:
    """Read an image and apply 4×4 binning (area-averaging resize)."""
    img = cv2.imread(src_path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {src_path}")
    binned = cv2.resize(img, (DST_W, DST_H), interpolation=cv2.INTER_AREA)
    return binned


def prepare_dataset(val_ratio: float = 0.10, seed: int = 42):
    """Build a YOLO-format dataset under ``dataset/``.

    Structure created::

        dataset/
            data.yaml
            images/train/  images/val/
            labels/train/  labels/val/
    """
    logger.info('=' * 70)
    logger.info('PREPARING YOLO DATASET  (4×4 binning + JSON→YOLO labels)')
    logger.info('=' * 70)

    # Gather all images
    exts = {'.bmp', '.jpg', '.jpeg', '.png'}
    all_images = sorted([
        f for f in os.listdir(RAW_IMAGES_DIR)
        if Path(f).suffix.lower() in exts
    ])
    logger.info(f'Found {len(all_images)} images in {RAW_IMAGES_DIR}')

    # Deterministic shuffle + split
    random.seed(seed)
    shuffled = list(all_images)
    random.shuffle(shuffled)
    n_val = max(1, int(len(shuffled) * val_ratio))
    val_set = set(shuffled[:n_val])
    train_set = set(shuffled[n_val:])
    logger.info(f'Split: {len(train_set)} train, {len(val_set)} val')

    # Create output dirs
    for split in ('train', 'val'):
        os.makedirs(os.path.join(DATASET_DIR, 'images', split), exist_ok=True)
        os.makedirs(os.path.join(DATASET_DIR, 'labels', split), exist_ok=True)

    stats = {'train': 0, 'val': 0, 'labelled': 0, 'unlabelled': 0}
    for img_name in all_images:
        stem = Path(img_name).stem
        split = 'val' if img_name in val_set else 'train'
        stats[split] += 1

        # Bin image and save as PNG
        src_img_path = os.path.join(RAW_IMAGES_DIR, img_name)
        binned = bin_image(src_img_path)
        dst_img_path = os.path.join(DATASET_DIR, 'images', split, stem + '.png')
        cv2.imwrite(dst_img_path, binned)

        # Convert JSON label (if exists)
        json_name = stem + '_mask.json'
        json_path = os.path.join(RAW_LABELS_DIR, json_name)
        dst_lbl_path = os.path.join(DATASET_DIR, 'labels', split, stem + '.txt')
        if os.path.exists(json_path):
            lines = json_to_yolo_lines(json_path)
            with open(dst_lbl_path, 'w') as f:
                f.write('\n'.join(lines))
            if lines:
                stats['labelled'] += 1
            else:
                stats['unlabelled'] += 1
        else:
            # No defect → empty label file (YOLO treats as background)
            open(dst_lbl_path, 'w').close()
            stats['unlabelled'] += 1

    # Write data.yaml
    data_yaml_path = os.path.join(DATASET_DIR, 'data.yaml')
    data_cfg = {
        'path': os.path.abspath(DATASET_DIR),
        'train': 'images/train',
        'val': 'images/val',
        'nc': len(CATEGORIES),
        'names': {v: k for k, v in CATEGORIES.items()},
    }
    with open(data_yaml_path, 'w') as f:
        yaml.dump(data_cfg, f, default_flow_style=False)

    logger.info(f'Dataset ready at {DATASET_DIR}')
    logger.info(f'  train: {stats["train"]},  val: {stats["val"]}')
    logger.info(f'  labelled (defect): {stats["labelled"]},  unlabelled (good): {stats["unlabelled"]}')
    logger.info(f'  data.yaml: {data_yaml_path}')
    return data_yaml_path


# ═════════════════════════════════════════════════════════════════════════
#  Trainer
# ═════════════════════════════════════════════════════════════════════════

class YOLOSegmentationTrainer:
    """YOLO segmentation model trainer with early stopping."""

    def __init__(self, data_yaml: str, output_dir: str = 'runs'):
        self.data_yaml = data_yaml
        self.output_dir = output_dir
        self.device = self._get_device()
        logger.info(f'Using device: {self.device}')

    @staticmethod
    def _get_device():
        if torch.cuda.is_available():
            logger.info(f'GPU: {torch.cuda.get_device_name(0)}')
            return 0
        logger.warning('No GPU — using CPU')
        return 'cpu'

    def train(
        self,
        model_name: str = 'yolo11n-seg',
        epochs: int = 100,
        batch_size: int = 8,
        lr0: float = 0.01,
        patience: int = 20,
        resume: bool = False,
        workers: int = 4,
        **kwargs,
    ) -> dict:
        imgsz = max(DST_W, DST_H)  # 512 — fits binned images

        logger.info('=' * 80)
        logger.info('YOLO Segmentation Training')
        logger.info('=' * 80)
        logger.info(f'Model      : {model_name}')
        logger.info(f'Epochs     : {epochs}')
        logger.info(f'Image size : {imgsz}  (binned {DST_W}×{DST_H})')
        logger.info(f'Batch size : {batch_size}')
        logger.info(f'LR         : {lr0}')
        logger.info(f'Patience   : {patience}  (early stopping)')
        logger.info(f'Device     : {self.device}')
        logger.info('=' * 80)

        model = YOLO(f'{model_name}.pt')

        train_args = {
            'data': self.data_yaml,
            'epochs': epochs,
            'imgsz': imgsz,
            'batch': batch_size,
            'patience': patience,
            'device': self.device,
            'workers': workers,
            'save': True,
            'save_period': -1,
            'resume': resume,
            'project': self.output_dir,
            'name': f'{model_name}_training',
            'exist_ok': True if resume else False,
            'verbose': True,
            'plots': True,
            'amp': True,
            'lr0': lr0,
            # Augmentation
            'hsv_h': 0.015, 'hsv_s': 0.7, 'hsv_v': 0.4,
            'degrees': 180.0, 'translate': 0.1, 'scale': 0.5,
            'flipud': 0.5, 'fliplr': 0.5,
            'mosaic': 1.0, 'mixup': 0.1, 'copy_paste': 0.0,
        }
        train_args.update(kwargs)

        try:
            results = model.train(**train_args)
            logger.info('Training completed successfully!')
        except Exception as e:
            logger.error(f'Training failed: {e}')
            raise

        # Post-training evaluation
        run_dir = str(results.save_dir) if hasattr(results, 'save_dir') else None
        if not run_dir or not os.path.isdir(run_dir):
            run_dir = self._find_latest_run_dir(model_name)
        best_pt = os.path.join(run_dir or '', 'weights', 'best.pt')
        if os.path.exists(best_pt):
            logger.info('=' * 80)
            logger.info('POST-TRAINING EVALUATION  (val set)')
            logger.info('=' * 80)
            self._evaluate_val_set(best_pt)
        else:
            logger.warning(f'best.pt not found at {best_pt}')

        return results

    # ── helpers ──────────────────────────────────────────────────────────

    def _find_latest_run_dir(self, model_name: str):
        prefix = f'{model_name}_training'
        if not os.path.isdir(self.output_dir):
            return None
        candidates = [
            os.path.join(self.output_dir, d)
            for d in os.listdir(self.output_dir)
            if d.startswith(prefix) and os.path.isdir(os.path.join(self.output_dir, d))
        ]
        if not candidates:
            return None
        candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
        return candidates[0]

    def _evaluate_val_set(self, best_pt: str):
        """Classify every val image as TP / FP / TN / FN and save results."""
        with open(self.data_yaml, 'r') as f:
            data_cfg = yaml.safe_load(f)
        data_root = data_cfg.get('path', os.path.dirname(self.data_yaml))
        val_rel = data_cfg.get('val', 'images/val')
        val_images_dir = os.path.normpath(os.path.join(data_root, val_rel))
        val_labels_dir = val_images_dir.replace(
            os.sep + 'images' + os.sep, os.sep + 'labels' + os.sep)

        if not os.path.isdir(val_images_dir):
            logger.warning(f'Val images dir not found: {val_images_dir}')
            return

        run_dir = os.path.dirname(os.path.dirname(best_pt))
        eval_dir = os.path.join(run_dir, 'val_evaluation')
        for bucket in ('TP', 'FP', 'TN', 'FN'):
            os.makedirs(os.path.join(eval_dir, bucket), exist_ok=True)

        exts = {'.bmp', '.jpg', '.jpeg', '.png'}
        image_files = sorted([
            f for f in os.listdir(val_images_dir) if Path(f).suffix.lower() in exts
        ])
        if not image_files:
            logger.warning('No val images found.')
            return

        logger.info(f'Evaluating {len(image_files)} validation images …')
        eval_model = YOLO(best_pt)
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

        counts = {'TP': 0, 'FP': 0, 'TN': 0, 'FN': 0}
        per_image = []

        for img_name in image_files:
            img_path = os.path.join(val_images_dir, img_name)
            stem = Path(img_name).stem
            label_path = os.path.join(val_labels_dir, stem + '.txt')

            has_gt = False
            if os.path.exists(label_path):
                content = open(label_path).read().strip()
                has_gt = len(content) > 0

            results = eval_model.predict(img_path, conf=0.3, iou=0.45,
                                         verbose=False, device=device)
            result = results[0]
            n_det = len(result.boxes) if result.boxes is not None else 0
            has_pred = n_det > 0
            top_score = float(result.boxes.conf.max()) if has_pred else 0.0

            if has_gt and has_pred:
                bucket = 'TP'
            elif (not has_gt) and has_pred:
                bucket = 'FP'
            elif (not has_gt) and (not has_pred):
                bucket = 'TN'
            else:
                bucket = 'FN'

            counts[bucket] += 1
            per_image.append({
                'image': img_name, 'ground_truth': has_gt,
                'predicted': has_pred, 'num_detections': n_det,
                'top_score': round(top_score, 4), 'classification': bucket,
            })

            annotated = result.plot()
            if has_gt:
                annotated = self._draw_gt_polygons(
                    annotated, label_path, annotated.shape[1], annotated.shape[0])
            cv2.imwrite(os.path.join(eval_dir, bucket, f'{stem}.png'), annotated)

        del eval_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        total = len(image_files)
        precision = counts['TP'] / max(counts['TP'] + counts['FP'], 1)
        recall = counts['TP'] / max(counts['TP'] + counts['FN'], 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-9)
        accuracy = (counts['TP'] + counts['TN']) / max(total, 1)

        summary = {
            'total_images': total, 'counts': counts,
            'precision': round(precision, 4), 'recall': round(recall, 4),
            'f1_score': round(f1, 4), 'accuracy': round(accuracy, 4),
            'per_image': per_image,
        }
        with open(os.path.join(eval_dir, 'summary.json'), 'w') as sf:
            json.dump(summary, sf, indent=2)

        logger.info('')
        logger.info('╔' + '═' * 50 + '╗')
        logger.info('║  VALIDATION EVALUATION RESULTS'.ljust(51) + '║')
        logger.info('╠' + '═' * 50 + '╣')
        logger.info(f'║  Total images : {total:<33}║')
        logger.info(f'║  TP (correct defect)    : {counts["TP"]:<23}║')
        logger.info(f'║  FP (false alarm)       : {counts["FP"]:<23}║')
        logger.info(f'║  TN (correct no-defect) : {counts["TN"]:<23}║')
        logger.info(f'║  FN (missed defect)     : {counts["FN"]:<23}║')
        logger.info('╠' + '═' * 50 + '╣')
        logger.info(f'║  Precision : {precision:.4f}'.ljust(51) + '║')
        logger.info(f'║  Recall    : {recall:.4f}'.ljust(51) + '║')
        logger.info(f'║  F1 Score  : {f1:.4f}'.ljust(51) + '║')
        logger.info(f'║  Accuracy  : {accuracy:.4f}'.ljust(51) + '║')
        logger.info('╚' + '═' * 50 + '╝')
        logger.info(f'\nDetailed results → {eval_dir}')

    @staticmethod
    def _draw_gt_polygons(image, label_path, w, h):
        if not os.path.exists(label_path):
            return image
        with open(label_path) as f:
            lines = [l.strip() for l in f if l.strip()]
        for line in lines:
            parts = line.split()
            if len(parts) < 7:
                continue
            coords = parts[1:]
            if len(coords) % 2 != 0:
                continue
            points = []
            for i in range(0, len(coords), 2):
                px = int(round(float(coords[i]) * w))
                py = int(round(float(coords[i + 1]) * h))
                points.append([px, py])
            if len(points) >= 3:
                pts = np.array(points, dtype=np.int32).reshape((-1, 1, 2))
                cv2.polylines(image, [pts], True, (0, 255, 0), 2)
        cv2.putText(image, 'Green=GT', (10, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        return image


# ═════════════════════════════════════════════════════════════════════════
#  CLI
# ═════════════════════════════════════════════════════════════════════════

def parse_args():
    p = argparse.ArgumentParser(
        description='Train YOLO segmentation model (4×4 binned)',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument('--model', type=str, default='yolo11n-seg',
                   choices=['yolo11n-seg', 'yolo11m-seg'])
    p.add_argument('--lr', type=float, default=0.01)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--patience', type=int, default=20,
                   help='Early stopping patience (epochs)')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--eval-only', action='store_true',
                   help='Skip training — evaluate existing best.pt')
    p.add_argument('--prepare-only', action='store_true',
                   help='Only prepare the dataset (no training)')
    p.add_argument('--val-ratio', type=float, default=0.10,
                   help='Fraction of data for validation')
    return p.parse_args()


def main():
    args = parse_args()
    output_dir = os.path.join(SCRIPT_DIR, 'runs')

    # Always (re-)prepare dataset unless eval-only
    if args.eval_only:
        data_yaml = os.path.join(DATASET_DIR, 'data.yaml')
        if not os.path.exists(data_yaml):
            logger.error('Dataset not found. Run without --eval-only first.')
            return
    else:
        data_yaml = prepare_dataset(val_ratio=args.val_ratio)

    if args.prepare_only:
        logger.info('Dataset prepared. Exiting (--prepare-only).')
        return

    trainer = YOLOSegmentationTrainer(data_yaml=data_yaml, output_dir=output_dir)

    if args.eval_only:
        latest = trainer._find_latest_run_dir(args.model)
        best_pt = os.path.join(latest or '', 'weights', 'best.pt')
        if not latest or not os.path.exists(best_pt):
            best_pt = os.path.join(output_dir, f'{args.model}_training',
                                   'weights', 'best.pt')
        if not os.path.exists(best_pt):
            logger.error(f'best.pt not found at {best_pt}')
            return
        logger.info('=' * 80)
        logger.info('STANDALONE EVALUATION')
        logger.info('=' * 80)
        trainer._evaluate_val_set(best_pt)
    else:
        trainer.train(
            model_name=args.model,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr0=args.lr,
            patience=args.patience,
            resume=args.resume,
            workers=4,
        )
        logger.info(f'\nTraining complete! Results → {output_dir}')


if __name__ == '__main__':
    main()
