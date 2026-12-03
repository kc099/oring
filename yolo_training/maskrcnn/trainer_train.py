"""
Mask R-CNN model, dataset and training loop for the trainer (GUI and headless share this).

The maths is the training pipeline that produced the deployed model (train.py / dataset.py): torchvision Mask R-CNN
ResNet-50 FPN, SGD + StepLR, AMP, flips / rotation / colour jitter, validation loss + image-level detection metrics
each epoch, early stopping on the validation loss. What is new: every knob comes from TrainerSettings, history.json is
written every epoch (and continues after a resume), training can be stopped cleanly, and each run gets its own folder.
"""

from __future__ import annotations

import gc
import json
import random
import shutil
import time
from dataclasses import asdict
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torch.utils.data
import torchvision.transforms.v2 as T
import torchvision.tv_tensors as tv_tensors

from trainer_common import Callbacks, draw_instances, polygon_to_mask
from trainer_settings import AugmentSettings, ModelSettings, TrainerSettings

TRAINER_VERSION = 1
LEGACY_CLASSES = ["cut", "deformation", "hole", "tear"]   # checkpoints trained before class names were stored


# ── Model ───────────────────────────────────────────────────────────────────────────────────────

def build_model(ms: ModelSettings, num_classes: int, pretrained: bool | str):
    """Mask R-CNN with its box / mask predictors replaced for `num_classes` (incl. background).

    pretrained = "coco" (or True): torchvision COCO weights. "imagenet": ImageNet ResNet-50 backbone, detection heads
    random. False: the same architecture without touching any weight file (to load a checkpoint into) - for v1 with
    FrozenBatchNorm exactly like the pretrained builds, so the state dict keys match."""
    from torchvision.models import ResNet50_Weights
    from torchvision.models.detection import (MaskRCNN, MaskRCNN_ResNet50_FPN_V2_Weights, MaskRCNN_ResNet50_FPN_Weights,
                                              maskrcnn_resnet50_fpn, maskrcnn_resnet50_fpn_v2)
    from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
    from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

    mode = "coco" if pretrained is True else (pretrained or "")
    if mode not in ("", "coco", "imagenet"):
        raise ValueError(f"unknown start weights '{mode}'")
    kw = dict(min_size=ms.min_size, max_size=ms.max_size, box_score_thresh=ms.box_score_thresh,
              box_nms_thresh=ms.box_nms_thresh, box_detections_per_img=ms.box_detections_per_img)
    if ms.arch == "maskrcnn_resnet50_fpn_v2":
        model = maskrcnn_resnet50_fpn_v2(
            weights=MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT if mode == "coco" else None,
            weights_backbone=ResNet50_Weights.IMAGENET1K_V1 if mode == "imagenet" else None,
            trainable_backbone_layers=ms.trainable_backbone_layers if mode else None, **kw)
    elif mode:
        model = maskrcnn_resnet50_fpn(weights=MaskRCNN_ResNet50_FPN_Weights.DEFAULT if mode == "coco" else None,
                                      weights_backbone=ResNet50_Weights.IMAGENET1K_V1 if mode == "imagenet" else None,
                                      trainable_backbone_layers=ms.trainable_backbone_layers, **kw)
    else:
        from torchvision.models import resnet50
        from torchvision.models.detection.backbone_utils import _resnet_fpn_extractor
        from torchvision.ops import misc as misc_nn_ops
        backbone = resnet50(weights=None, norm_layer=misc_nn_ops.FrozenBatchNorm2d)
        backbone = _resnet_fpn_extractor(backbone, ms.trainable_backbone_layers)
        model = MaskRCNN(backbone, num_classes=91, **kw)

    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
    in_features_mask = model.roi_heads.mask_predictor.conv5_mask.in_channels
    model.roi_heads.mask_predictor = MaskRCNNPredictor(in_features_mask, 256, num_classes)
    return model


def checkpoint_config(settings: TrainerSettings, class_names: list[str], num_classes: int) -> dict:
    return {"num_classes": num_classes, "binary_mode": settings.dataset.binary_mode, "classes": class_names,
            "model": asdict(settings.model), "out_size": [settings.dataset.out_width, settings.dataset.out_height],
            "trainer_version": TRAINER_VERSION}


def load_checkpoint_model(path: str | Path, device="cpu"):
    """Rebuild the model a checkpoint was trained as and load its weights. Works for checkpoints from train.py too
    (no model/classes recorded -> torchvision defaults and the legacy class names). Returns (model, config)."""
    ckpt = torch.load(str(path), map_location=device, weights_only=False)
    cfg = dict(ckpt.get("config", {}))
    num_classes = int(cfg.get("num_classes", 5))
    ms = ModelSettings(**{k: v for k, v in cfg.get("model", {}).items() if k in ModelSettings.__dataclass_fields__})
    model = build_model(ms, num_classes, pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device).eval()
    if not cfg.get("classes"):
        cfg["classes"] = ["defect"] if num_classes == 2 else (LEGACY_CLASSES if num_classes == 5
                                                                else [f"class{i}" for i in range(1, num_classes)])
    cfg["num_classes"] = num_classes
    cfg["epoch"] = ckpt.get("epoch")
    cfg["best_val_loss"] = ckpt.get("best_val_loss")
    return model, cfg


# ── Dataset ─────────────────────────────────────────────────────────────────────────────────────

class CocoDefectDataset(torch.utils.data.Dataset):
    """COCO polygons -> (image float [0,1], target with boxes / labels / masks). Same logic as dataset.py."""

    def __init__(self, image_dir, annotation_file, transforms=None, collapse_binary: bool = False, limit: int = 0):
        self.image_dir = Path(image_dir)
        self.transforms = transforms
        self.collapse_binary = collapse_binary
        with open(annotation_file, "r") as f:
            self.coco = json.load(f)
        self.images = {img["id"]: img for img in self.coco["images"]}
        self.image_ids = list(self.images.keys())
        if limit and limit > 0:
            self.image_ids = self.image_ids[:limit]
        self.img_to_anns: dict[int, list] = {i: [] for i in self.image_ids}
        for ann in self.coco.get("annotations", []):
            if ann["image_id"] in self.img_to_anns:
                self.img_to_anns[ann["image_id"]].append(ann)
        self.categories = sorted(self.coco["categories"], key=lambda c: c["id"])

    def __len__(self):
        return len(self.image_ids)

    def load(self, idx):
        """Untransformed (rgb uint8 image, polygons [(class_id, [(x, y)...])]) for the viewer / augmentation preview."""
        info = self.images[self.image_ids[idx]]
        image = cv2.imread(str(self.image_dir / info["file_name"]))
        if image is None:
            raise FileNotFoundError(f"Cannot read: {self.image_dir / info['file_name']}")
        polys = []
        for ann in self.img_to_anns[self.image_ids[idx]]:
            seg = ann["segmentation"]
            if isinstance(seg, list) and seg:
                flat = seg[0]
                polys.append((1 if self.collapse_binary else ann.get("category_id", 1),
                              [(flat[i], flat[i + 1]) for i in range(0, len(flat), 2)]))
        return image, polys

    def __getitem__(self, idx):
        img_id = self.image_ids[idx]
        bgr, polys = self.load(idx)
        image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = image.shape[:2]
        boxes, labels, masks, areas, iscrowd = [], [], [], [], []
        anns = [a for a in self.img_to_anns[img_id] if isinstance(a["segmentation"], list) and a["segmentation"]]
        for ann, (cat, polygon) in zip(anns, polys):
            mask = polygon_to_mask(polygon, h, w)
            pos = np.where(mask > 0)
            if len(pos[0]) == 0:
                continue
            y_min, y_max, x_min, x_max = pos[0].min(), pos[0].max(), pos[1].min(), pos[1].max()
            if x_max <= x_min or y_max <= y_min:
                continue
            boxes.append([x_min, y_min, x_max, y_max])
            labels.append(cat)
            masks.append(mask)
            areas.append(ann.get("area", float((x_max - x_min) * (y_max - y_min))))
            iscrowd.append(ann.get("iscrowd", 0))

        fmt = tv_tensors.BoundingBoxFormat.XYXY
        if not boxes:
            target_boxes = tv_tensors.BoundingBoxes(torch.zeros((0, 4), dtype=torch.float32), format=fmt, canvas_size=(h, w))
            labels_t = torch.zeros((0,), dtype=torch.int64)
            masks_t = tv_tensors.Mask(torch.zeros((0, h, w), dtype=torch.uint8))
            areas_t = torch.zeros((0,), dtype=torch.float32)
            crowd_t = torch.zeros((0,), dtype=torch.int64)
        else:
            target_boxes = tv_tensors.BoundingBoxes(torch.as_tensor(boxes, dtype=torch.float32), format=fmt, canvas_size=(h, w))
            labels_t = torch.as_tensor(labels, dtype=torch.int64)
            masks_t = tv_tensors.Mask(torch.as_tensor(np.array(masks), dtype=torch.uint8))
            areas_t = torch.as_tensor(areas, dtype=torch.float32)
            crowd_t = torch.as_tensor(iscrowd, dtype=torch.int64)
        target = {"boxes": target_boxes, "labels": labels_t, "masks": masks_t,
                  "image_id": torch.tensor([img_id]), "area": areas_t, "iscrowd": crowd_t}
        img_t = tv_tensors.Image(torch.as_tensor(image, dtype=torch.float32).permute(2, 0, 1) / 255.0)
        if self.transforms is not None:
            img_t, target = self.transforms(img_t, target)
        return img_t, target


def build_transforms(a: AugmentSettings) -> Optional[T.Compose]:
    ts = []
    if a.hflip and a.hflip_p > 0:
        ts.append(T.RandomHorizontalFlip(p=a.hflip_p))
    if a.vflip and a.vflip_p > 0:
        ts.append(T.RandomVerticalFlip(p=a.vflip_p))
    if a.rotate and a.rotate_deg > 0:
        ts.append(T.RandomRotation(degrees=a.rotate_deg, interpolation=T.InterpolationMode.BILINEAR, expand=False))
    if a.brightness > 0 or a.contrast > 0:
        ts.append(T.ColorJitter(brightness=a.brightness, contrast=a.contrast))
    ts.append(T.ClampBoundingBoxes())
    ts.append(T.SanitizeBoundingBoxes(min_size=1))
    return T.Compose(ts)


def collate_fn(batch):
    return tuple(zip(*batch))


def augmentation_preview(settings: TrainerSettings, image_index: int = 0, n: int = 8, seed: int = 0) -> list[np.ndarray]:
    """n augmented copies of one training image (BGR) with their masks drawn - to see the augmentation before training."""
    ds_dir = settings.training_dataset_dir()
    ds = CocoDefectDataset(ds_dir / "images" / "train", ds_dir / "annotations" / "train.json",
                           build_transforms(settings.augment), settings.dataset.binary_mode)
    torch.manual_seed(seed)
    out = []
    for _ in range(n):
        img, target = ds[image_index % len(ds)]
        bgr = cv2.cvtColor((img.as_subclass(torch.Tensor).permute(1, 2, 0).numpy() * 255).clip(0, 255).astype(np.uint8),
                           cv2.COLOR_RGB2BGR)
        masks = target["masks"].as_subclass(torch.Tensor).numpy() if len(target["labels"]) else None
        out.append(draw_instances(bgr, masks=masks, boxes=target["boxes"].as_subclass(torch.Tensor).numpy(),
                                  labels=target["labels"].numpy(), names=[c["name"] for c in ds.categories]))
    return out


# ── Training / evaluation steps ─────────────────────────────────────────────────────────────────

def _train_one_epoch(model, optimizer, loader, device, scaler, cb: Callbacks, epoch: int, epochs: int):
    model.train()
    total, n = 0.0, 0
    for b, (images, targets) in enumerate(loader):
        if cb.should_stop():
            return total / max(n, 1), True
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
        total += losses.item()
        n += 1
        if b % 5 == 0 or b == len(loader) - 1:
            cb.progress("train", epoch * len(loader) + b + 1, epochs * len(loader),
                        f"epoch {epoch + 1}/{epochs}  batch {b + 1}/{len(loader)}  loss {losses.item():.3f}")
    return total / max(n, 1), False


@torch.no_grad()
def _val_loss(model, loader, device) -> float:
    model.train()  # train mode returns the losses; backbone BN is frozen so nothing is updated
    total, n = 0.0, 0
    for images, targets in loader:
        images = [img.to(device) for img in images]
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
        keep = [i for i, t in enumerate(targets) if t["boxes"].shape[0] > 0]
        if not keep:
            continue
        loss_dict = model([images[i] for i in keep], [targets[i] for i in keep])
        total += sum(v.item() for v in loss_dict.values())
        n += 1
    return total / max(n, 1)


@torch.no_grad()
def _detection_metrics(model, loader, device, score_thr: float) -> dict:
    """Image-level: an image is 'defect' if any detection scores >= score_thr (RoboViz's rule)."""
    model.eval()
    tp = fp = fn = tn = 0
    for images, targets in loader:
        outputs = model([img.to(device) for img in images])
        for out, tgt in zip(outputs, targets):
            has_gt = tgt["boxes"].shape[0] > 0
            sc = out["scores"].cpu().numpy()
            has_pred = bool((sc >= score_thr).any()) if len(sc) else False
            if has_gt and has_pred: tp += 1
            elif has_gt: fn += 1
            elif has_pred: fp += 1
            else: tn += 1
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return {"precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-8), "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def resolve_device(name: str) -> torch.device:
    if name == "cpu":
        return torch.device("cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("GPU (CUDA) was requested but is not available")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_model(settings: TrainerSettings, run_dir: Path, cb: Optional[Callbacks] = None,
                resume: Optional[str | Path] = None) -> dict:
    cb = cb or Callbacks()
    tr = settings.train
    run_dir = Path(run_dir)
    ckpt_dir = run_dir / "checkpoints"
    if not resume and ((ckpt_dir / "latest.pth").exists() or (run_dir / "history.json").exists()):
        # a fresh start never continues (or overwrites) an earlier training
        raise ValueError(f"{run_dir} already holds a training run - use a new run folder, or Resume from its latest.pth")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    mode = settings.model.init_mode
    if mode not in ("coco", "imagenet", "checkpoint"):
        raise ValueError(f"model.init_mode must be coco, imagenet or checkpoint, not '{mode}'")
    init_from = settings.model.init_from.strip()
    if mode == "checkpoint" and not resume:
        if not init_from:
            raise ValueError("Start weights = 'Fine-tune from a checkpoint' but no checkpoint file is set")
        if not Path(init_from).is_file():
            raise FileNotFoundError(f"checkpoint to fine-tune from not found: {init_from}")

    ds_dir = settings.training_dataset_dir()
    ann_dir = ds_dir / "annotations"
    for sp in ("train", "val"):
        if not (ann_dir / f"{sp}.json").exists():
            raise FileNotFoundError(f"{ann_dir / (sp + '.json')} not found - build the dataset first ({ds_dir})")
    # keep the exact annotations this run trained on next to its checkpoints
    ref = run_dir / "dataset_ref"
    ref.mkdir(exist_ok=True)
    for f in ("train.json", "val.json"):
        shutil.copy2(ann_dir / f, ref / f)
    if (ds_dir / "build_info.json").exists():
        shutil.copy2(ds_dir / "build_info.json", ref / "build_info.json")
    (ref / "dataset_dir.txt").write_text(str(ds_dir), encoding="utf-8")

    random.seed(tr.train_seed)
    np.random.seed(tr.train_seed)
    torch.manual_seed(tr.train_seed)
    device = resolve_device(tr.device)
    cb.log(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    binary = settings.dataset.binary_mode
    train_ds = CocoDefectDataset(ds_dir / "images" / "train", ann_dir / "train.json", build_transforms(settings.augment),
                                 binary, tr.max_train_images)
    val_ds = CocoDefectDataset(ds_dir / "images" / "val", ann_dir / "val.json", None, binary, tr.max_val_images)
    class_names = ["defect"] if binary else [c["name"] for c in train_ds.categories]
    num_classes = len(class_names) + 1
    cb.log(f"Train {len(train_ds)} images, validation {len(val_ds)} images, classes: {', '.join(class_names)}")

    nw = tr.num_workers
    kw = dict(num_workers=nw, collate_fn=collate_fn, pin_memory=device.type == "cuda", persistent_workers=nw > 0)
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=tr.batch_size, shuffle=True, **kw)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=tr.batch_size, shuffle=False, **kw)

    # Resume and fine-tune still build through a pretrained constructor: that decides which backbone layers are frozen
    # (trainable_backbone_layers), so the trainable parameters - and a resumed optimizer state - match a fresh run.
    # The pretrained weights are then overwritten by the checkpoint.
    build_mode = "coco" if mode == "checkpoint" else mode
    if resume:
        model = build_model(settings.model, num_classes, pretrained=build_mode)   # weights come from the resume checkpoint
    elif mode == "checkpoint":
        model = build_model(settings.model, num_classes, pretrained=build_mode)
        sd = torch.load(init_from, map_location="cpu", weights_only=False)["model_state_dict"]
        model.load_state_dict(sd)
        cb.log(f"Start weights: fine-tuning from your checkpoint {init_from}")
    else:
        model = build_model(settings.model, num_classes, pretrained=mode)
        cb.log("Start weights: FRESH START from torchvision's " +
               ("COCO weights" if mode == "coco" else "ImageNet backbone (detection heads random)") +
               " - no checkpoint of yours is loaded")
    model.to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.SGD(params, lr=tr.learning_rate, momentum=tr.momentum, weight_decay=tr.weight_decay)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=tr.lr_step_size, gamma=tr.lr_gamma)
    scaler = torch.amp.GradScaler("cuda") if tr.amp and device.type == "cuda" else None

    start_epoch, best_loss, best_f1, best_epoch, bad = 0, float("inf"), -1.0, -1, 0
    history: list[dict] = []
    hist_path = run_dir / "history.json"
    if resume:
        ck = torch.load(str(resume), map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        scheduler.load_state_dict(ck["scheduler_state_dict"])
        start_epoch = ck["epoch"] + 1
        best_loss = ck.get("best_val_loss", best_loss)
        best_f1 = ck.get("best_f1", best_f1)
        best_epoch = ck.get("best_epoch", best_epoch)
        bad = ck.get("patience_counter", 0)
        history = ck.get("history") or (json.loads(hist_path.read_text()) if hist_path.exists() else [])
        cb.log(f"Resuming from {resume} at epoch {start_epoch + 1}")

    config = checkpoint_config(settings, class_names, num_classes)

    def save(name: str, epoch: int, **extra):
        torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict(), "best_val_loss": best_loss, "best_f1": best_f1,
                    "best_epoch": best_epoch, "patience_counter": bad, "config": config, "history": history, **extra},
                   ckpt_dir / name)

    stopped = False
    cb.log(f"Training up to {tr.epochs} epochs (patience {tr.patience}, best by {tr.best_by}), batch {tr.batch_size}, "
           f"lr {tr.learning_rate}, AMP {scaler is not None}")
    for epoch in range(start_epoch, tr.epochs):
        t0 = time.time()
        lr = optimizer.param_groups[0]["lr"]
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        train_loss, interrupted = _train_one_epoch(model, optimizer, train_loader, device, scaler, cb, epoch, tr.epochs)
        if interrupted:
            stopped = True
            break
        val_loss = _val_loss(model, val_loader, device)
        det = _detection_metrics(model, val_loader, device, settings.eval.score_threshold)
        scheduler.step()

        improved = (val_loss < best_loss) if tr.best_by == "val_loss" else \
                   (det["f1"] > best_f1 or (det["f1"] == best_f1 and val_loss < best_loss))
        if improved:
            best_epoch, bad = epoch, 0
        else:
            bad += 1
        best_loss = min(best_loss, val_loss)
        best_f1 = max(best_f1, det["f1"])
        m = {"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss, "lr": lr,
             "time": time.time() - t0, "best": bool(improved), "gpu_mb": (torch.cuda.max_memory_allocated() / 2**20
                                                                         if device.type == "cuda" else 0.0), **det}
        history.append(m)
        hist_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
        cb.epoch(m)
        cb.log(f"Epoch {epoch + 1}/{tr.epochs}  train {train_loss:.4f}  val {val_loss:.4f}  "
               f"P {det['precision']:.3f} R {det['recall']:.3f} F1 {det['f1']:.3f}  {m['time']:.0f}s"
               + ("  * new best" if improved else f"  (no improvement {bad}/{tr.patience})"))
        if improved:
            save("best_model.pth", epoch)
        save("latest.pth", epoch)
        if cb.should_stop():
            stopped = True
            break
        if bad >= tr.patience:
            cb.log(f"Early stopping at epoch {epoch + 1}")
            break

    if stopped:
        # weights of the interrupted epoch are kept; resume continues with the next epoch number
        last_done = history[-1]["epoch"] - 1 if history else start_epoch - 1   # 0-based index of the last finished epoch
        save("latest.pth", last_done, interrupted=True)
        cb.log("Stopped by user - latest.pth saved (resume continues from it).")

    result = {"run_dir": str(run_dir), "stopped": stopped, "epochs_done": len(history),
              "best_epoch": best_epoch + 1 if best_epoch >= 0 else None, "best_val_loss": best_loss if history else None,
              "best_checkpoint": str(ckpt_dir / "best_model.pth") if (ckpt_dir / "best_model.pth").exists() else None,
              "latest_checkpoint": str(ckpt_dir / "latest.pth"),
              "best_metrics": next((h for h in history if h["epoch"] == best_epoch + 1), None)}
    del model, optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result
