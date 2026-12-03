"""
Verify batch inference behavior for the original PyTorch Mask R-CNN model.

Checks two inference input styles:
1) Official torchvision style: List[Tensor(C,H,W)] with 4 images
2) Single batched tensor: Tensor(B,C,H,W) with B=4

Usage:
    python onnx_export/check_pytorch_maskrcnn_batch_support.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

WORKSPACE = Path(__file__).resolve().parent.parent
MASKRCNN_DIR = WORKSPACE / "yolo_training" / "maskrcnn"
CHECKPOINT = MASKRCNN_DIR / "dataset" / "checkpoints" / "best_model.pth"

sys.path.insert(0, str(MASKRCNN_DIR))
from train import build_maskrcnn


def load_model(checkpoint_path: Path, device: str = "cpu"):
    checkpoint = torch.load(str(checkpoint_path), map_location=device)
    num_classes = checkpoint.get("config", {}).get("num_classes", 2)
    model = build_maskrcnn(num_classes=num_classes)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def summarize_outputs(outputs):
    if not isinstance(outputs, list):
        return f"type={type(outputs)}"
    if len(outputs) == 0:
        return "list(len=0)"

    parts = []
    for i, out in enumerate(outputs):
        boxes = out.get("boxes")
        scores = out.get("scores")
        labels = out.get("labels")
        masks = out.get("masks")
        parts.append(
            "img{}: boxes={} scores={} labels={} masks={}".format(
                i,
                tuple(boxes.shape) if boxes is not None else None,
                tuple(scores.shape) if scores is not None else None,
                tuple(labels.shape) if labels is not None else None,
                tuple(masks.shape) if masks is not None else None,
            )
        )
    return " | ".join(parts)


def main():
    print("=" * 72)
    print("PyTorch Mask R-CNN Batch Inference Check")
    print("=" * 72)
    print(f"Checkpoint: {CHECKPOINT}")

    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT}")

    model = load_model(CHECKPOINT, device="cpu")

    h, w = 384, 512

    # Official inference API input style: list of images.
    images_list = [torch.rand(3, h, w, dtype=torch.float32) for _ in range(4)]

    # Unofficial style often attempted by users: single batched tensor.
    images_batched = torch.rand(4, 3, h, w, dtype=torch.float32)

    print("\n[1] Test with list of 4 tensors (official torchvision API)")
    try:
        with torch.no_grad():
            out_list = model(images_list)
        print("PASS")
        print(f"Output summary: {summarize_outputs(out_list)}")
    except Exception as exc:
        print("FAIL")
        print(f"Error: {exc}")

    print("\n[2] Test with single [4,3,H,W] tensor (non-standard API)")
    try:
        with torch.no_grad():
            out_batched = model(images_batched)
        print("PASS")
        print(f"Output summary: {summarize_outputs(out_batched)}")
    except Exception as exc:
        print("FAIL")
        print(f"Error: {exc}")

    print("\n[3] Notes")
    print("Torchvision detection models are designed for list-of-images input.")
    print("If [B,C,H,W] works, treat it as incidental behavior, not guaranteed API.")


if __name__ == "__main__":
    main()
