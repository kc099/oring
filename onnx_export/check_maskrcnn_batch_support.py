"""
Check whether an exported Mask R-CNN ONNX model supports true batch inference.

This script verifies three things:
1) ONNX graph input batch dimension (fixed or dynamic)
2) ONNX Runtime can execute with batch=1 and batch=target_batch
3) Outputs are batch-aware (or flattened across batch)

It also prints the corresponding PyTorch checkpoint path used in this repo.

Usage:
    python onnx_export/check_maskrcnn_batch_support.py
    python onnx_export/check_maskrcnn_batch_support.py --batch 4 --height 720 --width 720
    python onnx_export/check_maskrcnn_batch_support.py --model onnx_export/maskrcnn_oring_combined.onnx
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort


def format_shape(value_info: Any) -> list[Any]:
    dims = []
    for d in value_info.type.tensor_type.shape.dim:
        if d.dim_param:
            dims.append(d.dim_param)
        elif d.dim_value:
            dims.append(d.dim_value)
        else:
            dims.append("?")
    return dims


def inspect_model(model_path: Path) -> tuple[str, list[Any], dict[str, list[Any]]]:
    model = onnx.load(str(model_path))
    onnx.checker.check_model(model)

    if not model.graph.input:
        raise RuntimeError("Model has no graph input")

    input_tensor = model.graph.input[0]
    input_name = input_tensor.name
    input_shape = format_shape(input_tensor)

    outputs: dict[str, list[Any]] = {}
    for out in model.graph.output:
        outputs[out.name] = format_shape(out)

    return input_name, input_shape, outputs


def batch_dim_kind(input_shape: list[Any]) -> str:
    if not input_shape:
        return "unknown"

    batch_dim = input_shape[0]
    if isinstance(batch_dim, int):
        if batch_dim == 1:
            return "fixed_1"
        return f"fixed_{batch_dim}"

    if isinstance(batch_dim, str):
        return "dynamic"

    return "unknown"


def run_runtime_probe(
    model_path: Path,
    input_name: str,
    height: int,
    width: int,
    target_batch: int,
) -> tuple[bool, str]:
    sess = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])

    def _run(batch: int) -> tuple[list[np.ndarray], str]:
        data = np.random.rand(batch, 3, height, width).astype(np.float32)
        outputs = sess.run(None, {input_name: data})
        shapes = ", ".join(str(tuple(o.shape)) for o in outputs)
        return outputs, shapes

    _, shapes_b1 = _run(1)

    try:
        outs_bN, shapes_bN = _run(target_batch)
    except Exception as exc:
        return False, (
            f"batch=1 works (output shapes: {shapes_b1}), but batch={target_batch} failed: {exc}"
        )

    # Heuristic check: torchvision Mask R-CNN ONNX exports often flatten detections
    # into [N, ...] instead of [B, N, ...], so this may not be true batch output.
    first = outs_bN[0]
    rank = len(first.shape)
    if rank >= 1 and (rank == 2 or rank == 1):
        return False, (
            f"batch={target_batch} executes (output shapes: {shapes_bN}) but outputs are not clearly "
            "batch-separated (likely flattened detections). Treat as NO true batch support."
        )

    return True, f"batch=1 and batch={target_batch} execute with batch-aware output shapes: {shapes_bN}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Check Mask R-CNN ONNX batch support")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("onnx_export/maskrcnn_oring_combined.onnx"),
        help="Path to ONNX model",
    )
    parser.add_argument("--batch", type=int, default=4, help="Target batch size to test")
    parser.add_argument("--height", type=int, default=720, help="Input height")
    parser.add_argument("--width", type=int, default=720, help="Input width")
    args = parser.parse_args()

    model_path = args.model.resolve()
    if not model_path.exists():
        raise FileNotFoundError(f"ONNX not found: {model_path}")

    # Repo-specific checkpoint location used by current exporter.
    checkpoint_path = Path("yolo_training/maskrcnn/dataset/checkpoints/best_model.pth").resolve()

    print("=" * 72)
    print("Mask R-CNN ONNX Batch Support Check")
    print("=" * 72)
    print(f"ONNX model:      {model_path}")
    print(f"Target batch:    {args.batch}")
    print(f"Input size test: {args.height}x{args.width}")
    print(f"PyTorch ckpt:    {checkpoint_path}")

    input_name, input_shape, outputs = inspect_model(model_path)
    kind = batch_dim_kind(input_shape)

    print("\n[1] ONNX Graph Signature")
    print(f"Input name:  {input_name}")
    print(f"Input shape: {input_shape}")
    print(f"Batch dim:   {kind}")
    print("Outputs:")
    for name, shape in outputs.items():
        print(f"  - {name}: {shape}")

    print("\n[2] ONNX Runtime Execution Probe")
    supported, detail = run_runtime_probe(
        model_path=model_path,
        input_name=input_name,
        height=args.height,
        width=args.width,
        target_batch=args.batch,
    )
    print(detail)

    print("\n[3] Verdict")
    if supported:
        print(f"TRUE batch support appears available for batch={args.batch}.")
    else:
        print(f"TRUE batch support is NOT available for batch={args.batch}.")
        print("Re-export from PyTorch with an explicit batching wrapper (see guidance below).")


if __name__ == "__main__":
    main()
