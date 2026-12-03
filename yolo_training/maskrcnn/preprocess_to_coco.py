"""
Preprocessing: Combine multiple image sources into a single COCO dataset.

Sources:
  1. yolo_training/data/images  (2048x1536) + label/ JSON masks  -> 4x4 bin to 512x384
  2. binned/good, binned/model1good  (720x720, no masks)          -> resize to 512x384
  3. binned/model1defect*, binned/notok*  (720x720) + masks/ JSON -> resize to 512x384

Usage:
    python preprocess_to_coco.py
"""

import json
import os
import random
import cv2
import numpy as np
from pathlib import Path

from config import (
    RAW_IMAGES_DIR, RAW_LABELS_DIR, DATASET_DIR,
    BINNED_DIR, BINNED_GOOD_FOLDERS, BINNED_DEFECT_FOLDERS,
    DST_W, DST_H,
    DEFECT_CATEGORIES, TRAINING_CONFIG,
)
from utils import (
    load_json_label, polygons_from_label,
    polygon_to_coco_segmentation, polygon_to_bbox, polygon_area,
)


EXTS = {".bmp", ".jpg", ".jpeg", ".png"}


def load_and_resize(src_path: str) -> np.ndarray:
    """Read an image and resize to DST_W x DST_H."""
    img = cv2.imread(src_path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {src_path}")
    return cv2.resize(img, (DST_W, DST_H), interpolation=cv2.INTER_AREA)


def scale_polygon(points, src_w, src_h):
    """Scale polygon coordinates from source resolution to DST_W x DST_H."""
    sx = DST_W / src_w
    sy = DST_H / src_h
    return [(x * sx, y * sy) for x, y in points]


def _collect_images():
    """Collect image records from all data sources.

    Returns list of dicts:
        {"stem": str, "img_path": Path, "mask_path": Path|None,
         "src_w": int, "src_h": int, "source": str}
    """
    records = []
    seen_stems = set()

    # ── Source 1: yolo_training/data (2048x1536) ─────────────────────
    if RAW_IMAGES_DIR.exists():
        for f in sorted(os.listdir(RAW_IMAGES_DIR)):
            if Path(f).suffix.lower() not in EXTS:
                continue
            stem = Path(f).stem
            mask_path = RAW_LABELS_DIR / (stem + "_mask.json")
            records.append({
                "stem": stem,
                "img_path": RAW_IMAGES_DIR / f,
                "mask_path": mask_path if mask_path.exists() else None,
                "src_w": 2048, "src_h": 1536,
                "source": "yolo_data",
            })
            seen_stems.add(stem)

    # ── Source 2: binned/good folders (720x720, no masks) ────────────
    for folder_name in BINNED_GOOD_FOLDERS:
        folder = BINNED_DIR / folder_name
        if not folder.exists():
            continue
        for f in sorted(os.listdir(folder)):
            if Path(f).suffix.lower() not in EXTS:
                continue
            stem = Path(f).stem
            if stem in seen_stems:
                continue
            records.append({
                "stem": stem,
                "img_path": folder / f,
                "mask_path": None,
                "src_w": 720, "src_h": 720,
                "source": f"binned/{folder_name}",
            })
            seen_stems.add(stem)

    # ── Source 3: binned/defect folders (720x720, with masks) ────────
    for folder_name in BINNED_DEFECT_FOLDERS:
        img_folder = BINNED_DIR / folder_name
        mask_folder = BINNED_DIR / "masks" / folder_name
        if not img_folder.exists():
            continue
        for f in sorted(os.listdir(img_folder)):
            if Path(f).suffix.lower() not in EXTS:
                continue
            stem = Path(f).stem
            if stem in seen_stems:
                continue
            mask_path = mask_folder / (stem + "_mask.json")
            records.append({
                "stem": stem,
                "img_path": img_folder / f,
                "mask_path": mask_path if mask_path.exists() else None,
                "src_w": 720, "src_h": 720,
                "source": f"binned/{folder_name}",
            })
            seen_stems.add(stem)

    return records


def preprocess(val_ratio: float = 0.10, seed: int = 42):
    """Build a COCO-format dataset under maskrcnn/dataset/.

    Structure::

        dataset/
            images/train/  images/val/
            annotations/train.json  annotations/val.json
    """
    print("=" * 70)
    print("PREPARING MASK R-CNN DATASET  (multi-source -> 512x384 COCO)")
    print("=" * 70)

    records = _collect_images()
    print(f"\nCollected {len(records)} total images:")

    # Count per source
    source_counts = {}
    for r in records:
        source_counts[r["source"]] = source_counts.get(r["source"], 0) + 1
    for src, cnt in sorted(source_counts.items()):
        print(f"  {src}: {cnt}")

    # Deterministic shuffle + split
    random.seed(seed)
    random.shuffle(records)
    n_val = max(1, int(len(records) * val_ratio))
    val_indices = set(range(n_val))

    # Create output dirs
    for split in ("train", "val"):
        os.makedirs(DATASET_DIR / "images" / split, exist_ok=True)
    os.makedirs(DATASET_DIR / "annotations", exist_ok=True)

    # COCO structures
    coco_categories = [
        {"id": v, "name": k, "supercategory": "defect"}
        for k, v in DEFECT_CATEGORIES.items()
    ]

    split_data = {
        "train": {"images": [], "annotations": [], "categories": coco_categories},
        "val":   {"images": [], "annotations": [], "categories": coco_categories},
    }
    ann_id = 1
    stats = {"train": 0, "val": 0, "labelled": 0, "unlabelled": 0}

    for idx, rec in enumerate(records):
        split = "val" if idx in val_indices else "train"
        img_idx = idx + 1
        stats[split] += 1

        # Resize image and save as PNG
        resized = load_and_resize(str(rec["img_path"]))
        dst_img = DATASET_DIR / "images" / split / (rec["stem"] + ".png")
        cv2.imwrite(str(dst_img), resized)

        h, w = resized.shape[:2]
        split_data[split]["images"].append({
            "id": img_idx,
            "file_name": rec["stem"] + ".png",
            "width": w,
            "height": h,
        })

        # Convert JSON label (if exists)
        if rec["mask_path"] is not None:
            label = load_json_label(rec["mask_path"])
            poly_cat_list = polygons_from_label(label)
            if poly_cat_list:
                stats["labelled"] += 1
                for poly, cat in poly_cat_list:
                    scaled = scale_polygon(poly, rec["src_w"], rec["src_h"])
                    seg = polygon_to_coco_segmentation(scaled)
                    bbox = polygon_to_bbox(scaled)
                    area = polygon_area(scaled)
                    cat_id = DEFECT_CATEGORIES.get(cat.lower(), 1)

                    split_data[split]["annotations"].append({
                        "id": ann_id,
                        "image_id": img_idx,
                        "category_id": cat_id,
                        "segmentation": [seg],
                        "bbox": bbox,
                        "area": area,
                        "iscrowd": 0,
                    })
                    ann_id += 1
            else:
                stats["unlabelled"] += 1
        else:
            stats["unlabelled"] += 1

    # Write annotation JSONs
    for split in ("train", "val"):
        ann_path = DATASET_DIR / "annotations" / f"{split}.json"
        with open(ann_path, "w") as f:
            json.dump(split_data[split], f, indent=2)

    print(f"\nDataset ready at {DATASET_DIR}")
    print(f"  train: {stats['train']},  val: {stats['val']}")
    print(f"  labelled (defect): {stats['labelled']},  unlabelled (good): {stats['unlabelled']}")
    print(f"  total annotations: {ann_id - 1}")


if __name__ == "__main__":
    cfg = TRAINING_CONFIG
    preprocess(val_ratio=cfg.val_ratio, seed=cfg.seed)
