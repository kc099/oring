"""
PyTorch Dataset for COCO-format defect detection with Mask R-CNN.
"""

import json
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
from typing import Dict, Tuple

import torchvision.transforms.v2 as T
import torchvision.tv_tensors as tv_tensors

from utils import polygon_to_mask


class DefectDataset(Dataset):
    """
    COCO-format dataset for Mask R-CNN.

    Returns:
        image:  (3, H, W) float tensor [0, 1]
        target: dict with boxes, labels, masks, image_id, area, iscrowd
    """

    def __init__(self, image_dir, annotation_file, transforms=None, binary_mode=False):
        self.image_dir = Path(image_dir)
        self.transforms = transforms
        self.binary_mode = binary_mode

        with open(annotation_file, "r") as f:
            self.coco_data = json.load(f)

        self.images = {img["id"]: img for img in self.coco_data["images"]}
        self.image_ids = list(self.images.keys())

        self.img_to_anns: Dict[int, list] = {img_id: [] for img_id in self.image_ids}
        for ann in self.coco_data.get("annotations", []):
            img_id = ann["image_id"]
            if img_id in self.img_to_anns:
                self.img_to_anns[img_id].append(ann)

    def __len__(self):
        return len(self.image_ids)

    def __getitem__(self, idx) -> Tuple[torch.Tensor, Dict]:
        img_id = self.image_ids[idx]
        img_info = self.images[img_id]

        img_path = self.image_dir / img_info["file_name"]
        image = cv2.imread(str(img_path))
        if image is None:
            raise FileNotFoundError(f"Cannot read: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]

        anns = self.img_to_anns[img_id]

        boxes, labels, masks, areas, iscrowd = [], [], [], [], []

        for ann in anns:
            seg = ann["segmentation"]
            if not (isinstance(seg, list) and len(seg) > 0):
                continue
            flat_pts = seg[0]
            polygon = [(flat_pts[i], flat_pts[i + 1]) for i in range(0, len(flat_pts), 2)]
            mask = polygon_to_mask(polygon, h, w)

            pos = np.where(mask > 0)
            if len(pos[0]) == 0:
                continue
            y_min, y_max = pos[0].min(), pos[0].max()
            x_min, x_max = pos[1].min(), pos[1].max()
            if x_max <= x_min or y_max <= y_min:
                continue

            boxes.append([x_min, y_min, x_max, y_max])
            cat_id = ann.get("category_id", 1)
            labels.append(1 if self.binary_mode else cat_id)
            masks.append(mask)
            areas.append(ann.get("area", float((x_max - x_min) * (y_max - y_min))))
            iscrowd.append(ann.get("iscrowd", 0))

        if len(boxes) == 0:
            boxes = tv_tensors.BoundingBoxes(
                torch.zeros((0, 4), dtype=torch.float32),
                format=tv_tensors.BoundingBoxFormat.XYXY, canvas_size=(h, w))
            labels = torch.zeros((0,), dtype=torch.int64)
            masks = tv_tensors.Mask(torch.zeros((0, h, w), dtype=torch.uint8))
            areas = torch.zeros((0,), dtype=torch.float32)
            iscrowd = torch.zeros((0,), dtype=torch.int64)
        else:
            boxes = tv_tensors.BoundingBoxes(
                torch.as_tensor(boxes, dtype=torch.float32),
                format=tv_tensors.BoundingBoxFormat.XYXY, canvas_size=(h, w))
            labels = torch.as_tensor(labels, dtype=torch.int64)
            masks = tv_tensors.Mask(torch.as_tensor(np.array(masks), dtype=torch.uint8))
            areas = torch.as_tensor(areas, dtype=torch.float32)
            iscrowd = torch.as_tensor(iscrowd, dtype=torch.int64)

        target = {
            "boxes": boxes, "labels": labels, "masks": masks,
            "image_id": torch.tensor([img_id]),
            "area": areas, "iscrowd": iscrowd,
        }

        image = torch.as_tensor(image, dtype=torch.float32).permute(2, 0, 1) / 255.0
        image = tv_tensors.Image(image)

        if self.transforms is not None:
            image, target = self.transforms(image, target)

        return image, target


def get_train_transforms(cfg) -> T.Compose:
    transforms = [
        T.RandomHorizontalFlip(p=cfg.horizontal_flip_prob),
        T.RandomVerticalFlip(p=cfg.vertical_flip_prob),
    ]
    rot_deg = getattr(cfg, "rotation_degrees", 15)
    if rot_deg > 0:
        transforms.append(T.RandomRotation(
            degrees=rot_deg, interpolation=T.InterpolationMode.BILINEAR, expand=False))
    if cfg.brightness_jitter > 0 or cfg.contrast_jitter > 0:
        transforms.append(T.ColorJitter(
            brightness=cfg.brightness_jitter, contrast=cfg.contrast_jitter))
    transforms.append(T.ClampBoundingBoxes())
    transforms.append(T.SanitizeBoundingBoxes(min_size=1))
    return T.Compose(transforms)


def get_val_transforms():
    return None


def collate_fn(batch):
    return tuple(zip(*batch))
