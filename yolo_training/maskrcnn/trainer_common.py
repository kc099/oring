"""
Shared helpers for the Mask R-CNN trainer: progress callbacks, polygon label files, class mapping, and the
image-fitting transform (raw frame -> model input) that is applied identically to pixels and label polygons.

No torch imports here, so dataset scanning / building stays light.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

IMG_EXTS = {".bmp", ".jpg", ".jpeg", ".png"}


class Cancelled(Exception):
    """Raised by long-running steps when the user pressed Stop."""


class Callbacks:
    """Progress sink. The GUI / headless runner subclasses this; the default just prints."""

    def log(self, text: str) -> None:
        print(text, flush=True)

    def progress(self, stage: str, done: int, total: int, text: str = "") -> None:
        pass

    def epoch(self, metrics: dict) -> None:
        pass

    def should_stop(self) -> bool:
        return False


# ── Label files (<stem>_mask.json written by image_segmentation_labeler_gui.py) ──────────────────

@dataclass
class LabelPoly:
    category: str
    points: list  # [(x, y), ...] in the pixel space of the labelled image


def load_label(path: Path) -> tuple[list[LabelPoly], dict]:
    """Return (polygons with >= 3 points, header info with image_width / image_height when present)."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    polys: list[LabelPoly] = []
    for poly in data.get("polygons", []):
        pts = [(p["x"], p["y"]) for p in poly.get("points", [])]
        if len(pts) >= 3:
            polys.append(LabelPoly(str(poly.get("category", "defect")), pts))
    return polys, {"image_width": data.get("image_width"), "image_height": data.get("image_height")}


def map_category(raw: str, classes: list[str], binary: bool, unknown: str) -> Optional[int]:
    """Class id (1-based) for a label's category name; None = ignore the polygon."""
    if binary:
        return 1
    names = [c.lower() for c in classes]
    r = raw.lower()
    if r in names:
        return names.index(r) + 1
    if unknown == "skip_polygon":
        return None
    if unknown == "error":
        raise ValueError(f"label category '{raw}' is not in the class list {classes}")
    return 1  # first_class: what the current model does (legacy 'defect' and unknown names -> class 1)


# ── Image fitting ────────────────────────────────────────────────────────────────────────────────

Transform = tuple  # (sx, sy, ox, oy): x_out = x * sx + ox, y_out = y * sy + oy


def fit_transform(w: int, h: int, out_w: int, out_h: int, mode: str) -> tuple[Transform, tuple[int, int]]:
    """Scale/offset that maps a w x h image onto the model canvas, plus the size of the resized picture."""
    if mode == "roboviz":
        mode = "stretch" if (w, h) == (2048, 1536) else "letterbox"
    if mode == "none":
        return (1.0, 1.0, 0, 0), (w, h)
    if mode == "letterbox":
        s = min(out_w / w, out_h / h)
        fw, fh = max(1, int(round(w * s))), max(1, int(round(h * s)))
        return (fw / w, fh / h, (out_w - fw) // 2, (out_h - fh) // 2), (fw, fh)
    return (out_w / w, out_h / h, 0, 0), (out_w, out_h)  # stretch


def fit_image(img: np.ndarray, out_w: int, out_h: int, mode: str) -> tuple[np.ndarray, Transform]:
    """Resize with INTER_AREA onto the model canvas (black bars for letterbox)."""
    h, w = img.shape[:2]
    tf, (fw, fh) = fit_transform(w, h, out_w, out_h, mode)
    if mode == "none" or (mode == "roboviz" and (w, h) == (out_w, out_h)):
        return img, (1.0, 1.0, 0, 0)
    resized = cv2.resize(img, (fw, fh), interpolation=cv2.INTER_AREA)
    if (fw, fh) == (out_w, out_h):
        return resized, tf
    canvas = np.zeros((out_h, out_w) + img.shape[2:], dtype=img.dtype)
    ox, oy = int(tf[2]), int(tf[3])
    canvas[oy:oy + fh, ox:ox + fw] = resized
    return canvas, tf


def scale_points(points, tf: Transform) -> list[tuple[float, float]]:
    sx, sy, ox, oy = tf
    return [(x * sx + ox, y * sy + oy) for x, y in points]


# ── Polygon geometry (same arithmetic as utils.py so a rebuilt dataset is identical) ─────────────

def polygon_to_mask(polygon, height: int, width: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    pts = np.array(polygon, dtype=np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(mask, [pts], 1)
    return mask


def polygon_to_coco_segmentation(polygon) -> list[float]:
    flat: list[float] = []
    for x, y in polygon:
        flat.extend([float(x), float(y)])
    return flat


def polygon_to_bbox(polygon) -> list[float]:
    xs = [p[0] for p in polygon]
    ys = [p[1] for p in polygon]
    x_min, x_max, y_min, y_max = min(xs), max(xs), min(ys), max(ys)
    return [float(x_min), float(y_min), float(x_max - x_min), float(y_max - y_min)]


def polygon_area(polygon) -> float:
    n = len(polygon)
    if n < 3:
        return 0.0
    area = 0.0
    for i in range(n):
        j = (i + 1) % n
        area += polygon[i][0] * polygon[j][1]
        area -= polygon[j][0] * polygon[i][1]
    return abs(area) / 2.0


# ── Drawing ──────────────────────────────────────────────────────────────────────────────────────

PALETTE = [(0, 0, 255), (255, 0, 255), (0, 200, 0), (255, 140, 0), (0, 200, 255), (255, 255, 0)]  # BGR


def class_color(class_id: int) -> tuple:
    return PALETTE[(max(class_id, 1) - 1) % len(PALETTE)]


def draw_instances(img_bgr: np.ndarray, masks=None, boxes=None, labels=None, scores=None, names=None,
                   mask_thr: float = 0.5, gt_polys=None, alpha: float = 0.45) -> np.ndarray:
    """Overlay predicted masks/boxes/labels (coloured per class) and, in green, the labelled polygons."""
    out = img_bgr.copy()
    n = len(labels) if labels is not None else 0
    for i in range(n):
        col = class_color(int(labels[i]))
        if masks is not None:
            m = np.asarray(masks[i]) > mask_thr
            if m.any():
                out[m] = (out[m] * (1 - alpha) + np.array(col) * alpha).astype(np.uint8)
    for i in range(n):
        col = class_color(int(labels[i]))
        if boxes is not None:
            x1, y1, x2, y2 = [int(round(v)) for v in boxes[i]]
            cv2.rectangle(out, (x1, y1), (x2, y2), col, 1)
            name = names[int(labels[i]) - 1] if names and 0 < int(labels[i]) <= len(names) else str(int(labels[i]))
            txt = f"{name} {scores[i]:.2f}" if scores is not None else name
            cv2.putText(out, txt, (x1, max(12, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
    if gt_polys:
        for pts in gt_polys:
            cv2.polylines(out, [np.array(pts, dtype=np.int32).reshape(-1, 1, 2)], True, (0, 255, 0), 1, cv2.LINE_AA)
    return out
