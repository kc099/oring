"""
Mask R-CNN inference for defect detection.

Usage:
    python inference.py --image path/to/image.bmp
    python inference.py --folder path/to/images/
    python inference.py --evaluate
"""

import argparse
import json
import cv2
import numpy as np
import torch
from pathlib import Path

from config import DATASET_DIR, TRAINING_CONFIG, DST_W, DST_H, BIN_FACTOR, CATEGORY_NAMES
from train import build_maskrcnn
from utils import draw_predictions


class DefectDetector:
    """Mask R-CNN inference wrapper with 4x4 binning."""

    def __init__(self, checkpoint_path=None, device="cuda",
                 score_threshold=0.5, mask_threshold=0.5):
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.score_threshold = score_threshold
        self.mask_threshold = mask_threshold

        if checkpoint_path is None:
            checkpoint_path = DATASET_DIR / "checkpoints" / "best_model.pth"
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        print(f"Loading model from {checkpoint_path}")
        ckpt = torch.load(str(checkpoint_path), map_location=self.device)

        num_classes = ckpt.get("config", {}).get("num_classes", 5)
        self.binary_mode = ckpt.get("config", {}).get("binary_mode", False)
        self.model = build_maskrcnn(num_classes=num_classes)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()
        print(f"Model loaded on {self.device}  (epoch {ckpt.get('epoch', '?') + 1})")

    @torch.no_grad()
    def predict(self, image: np.ndarray) -> dict:
        """Run inference on a BGR image (already binned or raw)."""
        img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        t = torch.as_tensor(img_rgb, dtype=torch.float32).permute(2, 0, 1) / 255.0
        t = t.to(self.device)

        outputs = self.model([t])[0]
        keep = outputs["scores"] >= self.score_threshold
        boxes = outputs["boxes"][keep].cpu().numpy()
        scores = outputs["scores"][keep].cpu().numpy()
        labels = outputs["labels"][keep].cpu().numpy()

        if "masks" in outputs and keep.sum() > 0:
            masks = outputs["masks"][keep]
            masks = (masks.squeeze(1) > self.mask_threshold).cpu().numpy().astype(np.uint8)
        else:
            masks = np.zeros((0, image.shape[0], image.shape[1]), dtype=np.uint8)

        return {
            "boxes": boxes, "masks": masks, "scores": scores, "labels": labels,
            "num_detections": len(scores), "has_defect": len(scores) > 0,
        }

    def predict_and_visualize(self, image):
        result = self.predict(image)
        vis = draw_predictions(image, result["boxes"], result["masks"],
                               result["scores"], result["labels"],
                               score_threshold=self.score_threshold)
        return vis, result

    @staticmethod
    def bin_image(image):
        return cv2.resize(image, (DST_W, DST_H), interpolation=cv2.INTER_AREA)


def main():
    p = argparse.ArgumentParser(description="Mask R-CNN inference")
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--threshold", type=float, default=0.5)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--image", type=str)
    g.add_argument("--folder", type=str)
    g.add_argument("--evaluate", action="store_true")
    args = p.parse_args()

    detector = DefectDetector(checkpoint_path=args.checkpoint,
                              score_threshold=args.threshold)

    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            print(f"Cannot read {args.image}")
            return
        binned = detector.bin_image(img)
        vis, result = detector.predict_and_visualize(binned)
        out = Path(args.image).stem + "_result.png"
        cv2.imwrite(out, vis)
        print(f"{'DEFECT' if result['has_defect'] else 'OK'} — {result['num_detections']} det(s)")
        print(f"Saved: {out}")

    elif args.folder:
        folder = Path(args.folder)
        imgs = sorted(list(folder.glob("*.bmp")) + list(folder.glob("*.png")) + list(folder.glob("*.jpg")))
        out_dir = Path("inference_results")
        out_dir.mkdir(exist_ok=True)
        defect_count = 0
        for i, p in enumerate(imgs):
            img = cv2.imread(str(p))
            if img is None:
                continue
            binned = detector.bin_image(img)
            vis, result = detector.predict_and_visualize(binned)
            cv2.imwrite(str(out_dir / f"{p.stem}_result.png"), vis)
            if result["has_defect"]:
                defect_count += 1
            if (i + 1) % 20 == 0:
                print(f"  {i + 1}/{len(imgs)}")
        print(f"Done. Defects: {defect_count}/{len(imgs)}")

    elif args.evaluate:
        ann_path = DATASET_DIR / "annotations" / "val.json"
        img_dir = DATASET_DIR / "images" / "val"
        if not ann_path.exists():
            print("Val annotations not found")
            return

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
        print(f"TP={tp} FP={fp} FN={fn} TN={tn}")
        print(f"P={prec:.4f} R={rec:.4f} F1={f1:.4f} Acc={(tp + tn) / max(total, 1):.4f}")


if __name__ == "__main__":
    main()
