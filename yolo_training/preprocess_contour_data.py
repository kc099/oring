"""
Contour Data Preprocessing Script.

Processes images from labelled_data/ folder:
- Validates JSON masks for each image
- Applies 4×4 binning (2448×2048 → 612×512) to images
- Converts JSON polygon masks to YOLO segmentation format
- Creates train/val split (90%/10%, with 20-30 test samples)
- Saves dataset in contour/ folder

Usage:
    python preprocess_contour_data.py
"""

import os
import json
import random
import shutil
import cv2
import yaml
import numpy as np
from pathlib import Path
import logging

# ── Setup ────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
SOURCE_IMAGES_DIR = os.path.join(PROJECT_ROOT, 'labelled_data', 'All_images')
SOURCE_LABELS_DIR = os.path.join(PROJECT_ROOT, 'labelled_data', 'All_labels')
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'contour')

# Source resolution & target after 4×4 binning
SRC_W, SRC_H = 2448, 2048
BIN_FACTOR = 4
DST_W, DST_H = SRC_W // BIN_FACTOR, SRC_H // BIN_FACTOR  # 612 × 512

# Category → class-id mapping (alphabetical, matching existing pipeline)
CATEGORIES = {'cut': 0, 'deformation': 1, 'hole': 2, 'tear': 3}


def validate_json_mask(json_path: str) -> bool:
    """Check if JSON mask file is valid and has at least one polygon."""
    try:
        with open(json_path, 'r') as f:
            data = json.load(f)
        polygons = data.get('polygons', [])
        if not polygons:
            return False
        # Check if at least one polygon has valid category and points
        for poly in polygons:
            cat = poly.get('category', '').lower()
            points = poly.get('points', [])
            if cat in CATEGORIES and len(points) >= 3:
                return True
        return False
    except Exception as e:
        logger.warning(f"Invalid JSON {json_path}: {e}")
        return False


def json_to_yolo_lines(json_path: str) -> list[str]:
    """Convert a JSON polygon mask file to YOLO segmentation label lines.

    Each line: ``class_id x1 y1 x2 y2 … xn yn``  (normalised 0-1 at the
    *binned* resolution 612×512).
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

    # Check if image matches expected source resolution
    h, w = img.shape[:2]
    if (w, h) != (SRC_W, SRC_H):
        logger.warning(f"Image {src_path} has size {w}×{h}, expected {SRC_W}×{SRC_H}. Resizing anyway.")

    binned = cv2.resize(img, (DST_W, DST_H), interpolation=cv2.INTER_AREA)
    return binned


def prepare_contour_dataset(val_ratio: float = 0.10, seed: int = 42):
    """Build a YOLO-format contour dataset under ``contour/``.

    Structure created::

        contour/
            data.yaml
            images/train/  images/val/
            labels/train/  labels/val/
    """
    logger.info('=' * 70)
    logger.info('PREPARING CONTOUR DATASET  (4×4 binning: 2448×2048 → 612×512)')
    logger.info('=' * 70)

    # Gather all images that have valid JSON masks
    exts = {'.bmp', '.jpg', '.jpeg', '.png'}
    all_image_files = sorted([
        f for f in os.listdir(SOURCE_IMAGES_DIR)
        if Path(f).suffix.lower() in exts
    ])

    logger.info(f'Found {len(all_image_files)} total images in {SOURCE_IMAGES_DIR}')

    # Filter to only images with valid masks
    valid_images = []
    for img_name in all_image_files:
        stem = Path(img_name).stem
        json_name = stem + '_mask.json'
        json_path = os.path.join(SOURCE_LABELS_DIR, json_name)

        if os.path.exists(json_path) and validate_json_mask(json_path):
            valid_images.append(img_name)
        else:
            logger.debug(f'Skipping {img_name} - no valid mask')

    logger.info(f'Found {len(valid_images)} images with valid masks')

    if len(valid_images) < 10:
        logger.error('Not enough valid images to create dataset!')
        return None

    # Deterministic shuffle + split
    random.seed(seed)
    shuffled = list(valid_images)
    random.shuffle(shuffled)

    # Calculate split: 90% train, 10% val (but ensure 20-30 samples for val)
    n_val = max(20, min(30, int(len(shuffled) * val_ratio)))
    val_set = set(shuffled[:n_val])
    train_set = set(shuffled[n_val:])

    logger.info(f'Split: {len(train_set)} train, {len(val_set)} val')

    # Clean and create output dirs
    if os.path.exists(OUTPUT_DIR):
        logger.info(f'Removing existing {OUTPUT_DIR}')
        shutil.rmtree(OUTPUT_DIR)

    for split in ('train', 'val'):
        os.makedirs(os.path.join(OUTPUT_DIR, 'images', split), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_DIR, 'labels', split), exist_ok=True)

    stats = {'train': 0, 'val': 0, 'train_polygons': 0, 'val_polygons': 0}

    for img_name in valid_images:
        stem = Path(img_name).stem
        split = 'val' if img_name in val_set else 'train'
        stats[split] += 1

        # Bin image and save as PNG
        src_img_path = os.path.join(SOURCE_IMAGES_DIR, img_name)
        try:
            binned = bin_image(src_img_path)
            dst_img_path = os.path.join(OUTPUT_DIR, 'images', split, stem + '.png')
            cv2.imwrite(dst_img_path, binned)
        except Exception as e:
            logger.error(f"Failed to process image {img_name}: {e}")
            stats[split] -= 1
            continue

        # Convert JSON label
        json_name = stem + '_mask.json'
        json_path = os.path.join(SOURCE_LABELS_DIR, json_name)
        dst_lbl_path = os.path.join(OUTPUT_DIR, 'labels', split, stem + '.txt')

        lines = json_to_yolo_lines(json_path)
        with open(dst_lbl_path, 'w') as f:
            f.write('\n'.join(lines))
        stats[f'{split}_polygons'] += len(lines)

    # Write data.yaml
    data_yaml_path = os.path.join(OUTPUT_DIR, 'data.yaml')
    data_cfg = {
        'path': os.path.abspath(OUTPUT_DIR),
        'train': 'images/train',
        'val': 'images/val',
        'nc': len(CATEGORIES),
        'names': {v: k for k, v in CATEGORIES.items()},
    }
    with open(data_yaml_path, 'w') as f:
        yaml.dump(data_cfg, f, default_flow_style=False)

    logger.info('')
    logger.info('╔' + '═' * 60 + '╗')
    logger.info('║' + ' CONTOUR DATASET READY '.center(60) + '║')
    logger.info('╠' + '═' * 60 + '╣')
    logger.info(f'║  Output directory : {OUTPUT_DIR}'.ljust(61) + '║')
    logger.info(f'║  Resolution       : {DST_W} × {DST_H} (4×4 binned)'.ljust(61) + '║')
    logger.info(f'║  Train images     : {stats["train"]}'.ljust(61) + '║')
    logger.info(f'║  Train polygons   : {stats["train_polygons"]}'.ljust(61) + '║')
    logger.info(f'║  Val images       : {stats["val"]}'.ljust(61) + '║')
    logger.info(f'║  Val polygons     : {stats["val_polygons"]}'.ljust(61) + '║')
    logger.info('╚' + '═' * 60 + '╝')
    logger.info(f'\ndata.yaml: {data_yaml_path}')

    return data_yaml_path


if __name__ == '__main__':
    prepare_contour_dataset()
