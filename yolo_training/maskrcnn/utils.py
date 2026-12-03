"""
Utility functions for Mask R-CNN defect detection.
"""

import json
import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple

from config import CATEGORY_NAMES


def load_json_label(label_path: Path) -> dict:
    with open(label_path, 'r') as f:
        return json.load(f)


def polygons_from_label(label: dict) -> List[Tuple[List[Tuple[int, int]], str]]:
    """Extract (polygon, category) tuples from a JSON mask file."""
    results = []
    for poly in label.get("polygons", []):
        points = [(p["x"], p["y"]) for p in poly["points"]]
        if len(points) >= 3:
            cat = poly.get("category", "defect")
            results.append((points, cat))
    return results


def polygon_to_mask(polygon: List[Tuple[int, int]], height: int, width: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    pts = np.array(polygon, dtype=np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(mask, [pts], 1)
    return mask


def polygon_to_coco_segmentation(polygon: List[Tuple[int, int]]) -> List[float]:
    flat = []
    for x, y in polygon:
        flat.extend([float(x), float(y)])
    return flat


def polygon_to_bbox(polygon: List[Tuple[int, int]]) -> List[float]:
    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    return [float(x_min), float(y_min), float(x_max - x_min), float(y_max - y_min)]


def polygon_area(polygon: List[Tuple[int, int]]) -> float:
    n = len(polygon)
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += polygon[i][0] * polygon[j][1]
        area -= polygon[j][0] * polygon[i][1]
    return abs(area) / 2.0


# ── Visualization ────────────────────────────────────────────────────────

COLORS = [
    (0, 0, 255),    # red
    (0, 165, 255),  # orange
    (255, 0, 0),    # blue
    (0, 255, 255),  # yellow
    (255, 0, 255),  # magenta
]


def draw_predictions(
    image: np.ndarray,
    boxes: np.ndarray,
    masks: np.ndarray,
    scores: np.ndarray,
    labels: np.ndarray,
    score_threshold: float = 0.5,
    mask_alpha: float = 0.4,
) -> np.ndarray:
    vis = image.copy()
    for i in range(len(scores)):
        if scores[i] < score_threshold:
            continue
        color = COLORS[i % len(COLORS)]
        score = scores[i]

        if masks is not None and i < len(masks):
            mask = masks[i]
            if mask.shape != image.shape[:2]:
                mask = cv2.resize(mask.astype(np.uint8), (image.shape[1], image.shape[0]))
            overlay = vis.copy()
            overlay[mask > 0.5] = color
            vis = cv2.addWeighted(vis, 1 - mask_alpha, overlay, mask_alpha, 0)

        if boxes is not None and i < len(boxes):
            x1, y1, x2, y2 = boxes[i].astype(int)
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            label_text = f"{CATEGORY_NAMES.get(int(labels[i]), 'defect')} {score:.2f}"
            (tw, th), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
            cv2.rectangle(vis, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
            cv2.putText(vis, label_text, (x1 + 2, y1 - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return vis


def compute_iou_masks(mask1: np.ndarray, mask2: np.ndarray) -> float:
    intersection = np.logical_and(mask1 > 0, mask2 > 0).sum()
    union = np.logical_or(mask1 > 0, mask2 > 0).sum()
    return float(intersection) / float(union) if union > 0 else 0.0
