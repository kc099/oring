"""
Export a batch-4 friendly ONNX wrapper around the trained Mask R-CNN model.

This wrapper takes input [4, 3, H, W] and returns fixed-size, batch-separated outputs:
  boxes:        [4, max_det, 4]
  labels:       [4, max_det]
  scores:       [4, max_det]
  masks:        [4, max_det, H, W]
  valid_counts: [4]

The fixed-shape outputs make ONNX runtime batching practical and easy to consume.
"""

from __future__ import annotations

import sys
from pathlib import Path

import onnx
import torch

WORKSPACE = Path(__file__).resolve().parent.parent
MASKRCNN_DIR = WORKSPACE / "yolo_training" / "maskrcnn"
CHECKPOINT = MASKRCNN_DIR / "dataset" / "checkpoints" / "best_model.pth"
OUTPUT_ONNX = Path(__file__).resolve().parent / "maskrcnn_oring_combined_batch4.onnx"

sys.path.insert(0, str(MASKRCNN_DIR))
from train import build_maskrcnn


class Batch4MaskRCNNWrapper(torch.nn.Module):
    def __init__(self, core_model: torch.nn.Module, max_det: int = 100):
        super().__init__()
        self.core = core_model
        self.max_det = max_det

    def _pack_single(self, pred: dict, h: int, w: int):
        boxes = pred["boxes"]
        labels = pred["labels"]
        scores = pred["scores"]
        masks = pred["masks"].squeeze(1)

        n = boxes.shape[0]
        k = min(n, self.max_det)

        out_boxes = boxes.new_zeros((self.max_det, 4))
        out_labels = labels.new_zeros((self.max_det,))
        out_scores = scores.new_zeros((self.max_det,))
        out_masks = masks.new_zeros((self.max_det, h, w))

        if k > 0:
            out_boxes[:k] = boxes[:k]
            out_labels[:k] = labels[:k]
            out_scores[:k] = scores[:k]
            out_masks[:k] = masks[:k]

        valid = torch.tensor([k], device=boxes.device, dtype=torch.int64)
        return out_boxes, out_labels, out_scores, out_masks, valid

    def forward(self, x: torch.Tensor):
        # x: [4, 3, H, W]
        b = x.shape[0]
        h = x.shape[2]
        w = x.shape[3]

        batch_boxes = []
        batch_labels = []
        batch_scores = []
        batch_masks = []
        batch_valid = []

        for i in range(b):
            pred = self.core([x[i]])[0]
            ob, ol, os, om, ov = self._pack_single(pred, h, w)
            batch_boxes.append(ob)
            batch_labels.append(ol)
            batch_scores.append(os)
            batch_masks.append(om)
            batch_valid.append(ov)

        boxes = torch.stack(batch_boxes, dim=0)
        labels = torch.stack(batch_labels, dim=0)
        scores = torch.stack(batch_scores, dim=0)
        masks = torch.stack(batch_masks, dim=0)
        valid_counts = torch.cat(batch_valid, dim=0)

        return boxes, labels, scores, masks, valid_counts


def load_core_model(checkpoint_path: Path, device: str = "cpu") -> torch.nn.Module:
    checkpoint = torch.load(str(checkpoint_path), map_location=device)
    num_classes = checkpoint.get("config", {}).get("num_classes", 2)
    model = build_maskrcnn(num_classes=num_classes)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


def main() -> None:
    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"Checkpoint not found: {CHECKPOINT}")

    print(f"Loading checkpoint: {CHECKPOINT}")
    core = load_core_model(CHECKPOINT, device="cpu")
    wrapper = Batch4MaskRCNNWrapper(core, max_det=100).eval()

    dummy = torch.randn(4, 3, 384, 512, dtype=torch.float32)

    print(f"Exporting batch-4 ONNX to: {OUTPUT_ONNX}")
    torch.onnx.export(
        wrapper,
        (dummy,),
        str(OUTPUT_ONNX),
        opset_version=17,
        input_names=["images"],
        output_names=["boxes", "labels", "scores", "masks", "valid_counts"],
        dynamic_axes={
            "images": {2: "height", 3: "width"},
            "masks": {2: "height", 3: "width"},
        },
    )

    model = onnx.load(str(OUTPUT_ONNX))
    onnx.checker.check_model(model)
    print("ONNX check passed")

    print("Inputs:")
    for inp in model.graph.input:
        shape = [d.dim_value or d.dim_param for d in inp.type.tensor_type.shape.dim]
        print(f"  {inp.name}: {shape}")

    print("Outputs:")
    for out in model.graph.output:
        shape = [d.dim_value or d.dim_param for d in out.type.tensor_type.shape.dim]
        print(f"  {out.name}: {shape}")


if __name__ == "__main__":
    main()
