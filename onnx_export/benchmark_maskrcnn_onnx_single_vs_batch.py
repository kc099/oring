"""
Benchmark single-image ONNX vs batch-4 ONNX for Mask R-CNN on the same GPU.

Compares:
1) Single ONNX model invoked 4 times (one image each)
2) Batch ONNX model invoked once with 4 images

Uses the same 4 input images and reports latency + throughput.
"""

from __future__ import annotations

import argparse
import statistics
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch


def load_images(paths: list[Path], w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
    batch = []
    singles = []
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            raise RuntimeError(f"Failed to read image: {p}")
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        arr = img.astype(np.float32) / 255.0
        chw = np.transpose(arr, (2, 0, 1))
        singles.append(chw[np.newaxis, ...])
        batch.append(chw)
    return np.stack(batch, axis=0), np.stack(singles, axis=0)


def summarize(times_ms: list[float]) -> dict[str, float]:
    arr = np.array(times_ms, dtype=np.float64)
    return {
        "mean": float(arr.mean()),
        "std": float(arr.std()),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "min": float(arr.min()),
        "max": float(arr.max()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--single", type=Path, default=Path("onnx_export/maskrcnn_oring_combined.onnx"))
    parser.add_argument("--batch", type=Path, default=Path("onnx_export/maskrcnn_oring_combined_batch4.onnx"))
    parser.add_argument("--image_dir", type=Path, default=Path("binned/model1defect"))
    parser.add_argument("--num_images", type=int, default=4)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--runs", type=int, default=50)
    args = parser.parse_args()

    single_model = args.single.resolve()
    batch_model = args.batch.resolve()
    image_dir = args.image_dir.resolve()

    if not single_model.exists():
        raise FileNotFoundError(f"Single ONNX model not found: {single_model}")
    if not batch_model.exists():
        raise FileNotFoundError(f"Batch ONNX model not found: {batch_model}")
    if not image_dir.exists():
        raise FileNotFoundError(f"Image dir not found: {image_dir}")

    image_paths = sorted(list(image_dir.glob("*.bmp")) + list(image_dir.glob("*.png")) + list(image_dir.glob("*.jpg")))
    if len(image_paths) < args.num_images:
        raise RuntimeError(f"Need at least {args.num_images} images in {image_dir}, found {len(image_paths)}")
    image_paths = image_paths[:args.num_images]

    # Ensure CUDA/cuDNN DLLs from the active environment are loaded before ORT session init.
    ort.preload_dlls()
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]

    print("=" * 80)
    print("ONNX Benchmark: Single x4 vs Batch4 x1")
    print("=" * 80)
    print(f"Single model: {single_model}")
    print(f"Batch model:  {batch_model}")
    print(f"Image dir:    {image_dir}")
    print(f"Images used:  {[p.name for p in image_paths]}")
    print(f"Input size:   {args.width}x{args.height}")
    print(f"Providers:    {providers}")
    print(f"Torch CUDA:   {torch.cuda.is_available()}")
    print(f"Torch cuDNN:  {torch.backends.cudnn.version()}")

    batch_input, single_inputs = load_images(image_paths, args.width, args.height)

    sess_single = ort.InferenceSession(str(single_model), providers=providers)
    sess_batch = ort.InferenceSession(str(batch_model), providers=providers)

    in_single = sess_single.get_inputs()[0].name
    in_batch = sess_batch.get_inputs()[0].name

    print("Session providers:")
    print(f"  single: {sess_single.get_providers()}")
    print(f"  batch:  {sess_batch.get_providers()}")

    # Warmup
    for _ in range(args.warmup):
        for i in range(args.num_images):
            sess_single.run(None, {in_single: single_inputs[i]})
        sess_batch.run(None, {in_batch: batch_input})

    # Timed: single model called 4 times per run
    times_single_ms = []
    for _ in range(args.runs):
        t0 = time.perf_counter()
        for i in range(args.num_images):
            sess_single.run(None, {in_single: single_inputs[i]})
        times_single_ms.append((time.perf_counter() - t0) * 1000.0)

    # Timed: batch model called once per run (4 images)
    times_batch_ms = []
    for _ in range(args.runs):
        t0 = time.perf_counter()
        sess_batch.run(None, {in_batch: batch_input})
        times_batch_ms.append((time.perf_counter() - t0) * 1000.0)

    s_single = summarize(times_single_ms)
    s_batch = summarize(times_batch_ms)

    mean_single = s_single["mean"]
    mean_batch = s_batch["mean"]

    speedup = mean_single / mean_batch if mean_batch > 0 else float("inf")

    ips_single = args.num_images * 1000.0 / mean_single
    ips_batch = args.num_images * 1000.0 / mean_batch

    print("\nResults (ms per 4 images):")
    print(f"  single x4: mean={s_single['mean']:.2f} std={s_single['std']:.2f} p50={s_single['p50']:.2f} p95={s_single['p95']:.2f}")
    print(f"  batch4 x1: mean={s_batch['mean']:.2f} std={s_batch['std']:.2f} p50={s_batch['p50']:.2f} p95={s_batch['p95']:.2f}")

    print("\nThroughput:")
    print(f"  single x4: {ips_single:.2f} images/s")
    print(f"  batch4 x1: {ips_batch:.2f} images/s")

    print("\nSpeedup:")
    print(f"  batch over single: {speedup:.2f}x")
    print(f"  time reduction: {(1.0 - (mean_batch / mean_single)) * 100.0:.2f}%")


if __name__ == "__main__":
    main()
