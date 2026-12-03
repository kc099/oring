"""
Export YOLO11n-seg Contour segmentation model to ONNX.

Exports the trained contour dataset model to ONNX format for deployment.
The model was trained at 612×512 resolution (4×4 binning of 2448×2048 originals).

Input:  [1, 3, 512, 612]  float32, RGB, 0-1
Output: standard YOLO segmentation outputs (boxes, scores, masks, protos)

Usage:
    cd "F:\\standard elastomers"
    conda activate dl
    python onnx_export/export_yolo_contour_onnx.py
    python onnx_export/export_yolo_contour_onnx.py --model path/to/best.pt
"""

import argparse
import shutil
import time
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE = SCRIPT_DIR.parent
YOLO_CONTOUR_DIR = WORKSPACE / "yolo_training"


def find_best_model() -> str:
    """Auto-detect best.pt from the latest contour training run."""
    runs_dir = YOLO_CONTOUR_DIR / "runs_contour"
    if not runs_dir.exists():
        return ""
    best_pts = sorted(
        runs_dir.rglob("best.pt"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return str(best_pts[0]) if best_pts else ""


def main():
    parser = argparse.ArgumentParser(description="Export YOLO11n-seg Contour to ONNX")
    parser.add_argument("--model", type=str, default="",
                        help="Path to best.pt (auto-detected if omitted)")
    parser.add_argument("--imgsz", type=int, nargs="+", default=[512, 612],
                        help="Export image size [H, W] (default: 512 612)")
    parser.add_argument("--opset", type=int, default=17,
                        help="ONNX opset version")
    args = parser.parse_args()

    model_path = args.model or find_best_model()
    if not model_path or not Path(model_path).exists():
        print("ERROR: No contour model found. Train first or provide --model.")
        return

    imgsz = args.imgsz if len(args.imgsz) > 1 else args.imgsz[0]

    from ultralytics import YOLO

    print("=" * 70)
    print("YOLO11n-seg CONTOUR MODEL ONNX EXPORT")
    print("=" * 70)
    print(f"  Source model : {model_path}")
    print(f"  Image size   : {imgsz}")
    print(f"  Opset        : {args.opset}")
    print(f"  Output dir   : {SCRIPT_DIR}")

    model = YOLO(model_path)

    t0 = time.perf_counter()
    export_path = model.export(
        format="onnx",
        imgsz=imgsz,
        opset=args.opset,
        simplify=False,
        dynamic=False,
        half=False,
    )
    elapsed = time.perf_counter() - t0

    # Move to onnx_export/ folder
    src = Path(export_path)
    dst = SCRIPT_DIR / "yolo11n_seg_contour.onnx"
    shutil.move(str(src), str(dst))
    print(f"\n  Moved: {src.name} → {dst}")

    file_mb = dst.stat().st_size / (1024 * 1024)
    print(f"  File size    : {file_mb:.1f} MB")
    print(f"  Export time  : {elapsed:.1f}s")

    # ── Verify with ONNX Runtime ──
    print("\n" + "-" * 50)
    print("Verifying with ONNX Runtime...")
    try:
        import onnxruntime as ort

        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        session = ort.InferenceSession(str(dst), providers=providers)
        active = session.get_providers()
        provider = "GPU" if "CUDAExecutionProvider" in active else "CPU"

        print(f"\n  Provider: {provider}")
        print("  Inputs:")
        for inp in session.get_inputs():
            print(f"    {inp.name}: {inp.shape} ({inp.type})")
        print("  Outputs:")
        for out in session.get_outputs():
            print(f"    {out.name}: {out.shape} ({out.type})")

        # Dummy inference
        inp_name = session.get_inputs()[0].name
        inp_shape = session.get_inputs()[0].shape
        shape = [d if isinstance(d, int) else 1 for d in inp_shape]
        dummy = np.random.rand(*shape).astype(np.float32)

        # Warmup
        session.run(None, {inp_name: dummy})

        # Benchmark
        n_iter = 10
        times = []
        for _ in range(n_iter):
            t0 = time.perf_counter()
            session.run(None, {inp_name: dummy})
            times.append((time.perf_counter() - t0) * 1000)
        arr = np.array(times)
        print(f"\n  Benchmark ({provider}, {n_iter} runs):")
        print(f"    mean={arr.mean():.1f}ms  min={arr.min():.1f}ms  max={arr.max():.1f}ms")

        # Test with contour dataset images if available
        import cv2
        test_dir = WORKSPACE / "contour" / "images" / "val"
        if test_dir.exists():
            # Get expected H, W from model input shape
            inp_h, inp_w = inp_shape[2], inp_shape[3]
            imgs = sorted(test_dir.glob("*.png"))[:1]
            if imgs:
                img = cv2.imread(str(imgs[0]))
                img_resized = cv2.resize(img, (inp_w, inp_h), interpolation=cv2.INTER_AREA)
                # HWC→CHW, BGR→RGB, scale to 0-1
                blob = img_resized[:, :, ::-1].astype(np.float32).transpose(2, 0, 1)[np.newaxis] / 255.0
                out = session.run(None, {inp_name: blob})
                print(f"\n  Real contour image test ({imgs[0].name}):")
                print(f"    Output shapes: {[o.shape for o in out]}")

        del session

    except ImportError:
        print("  onnxruntime not installed — skipping verification.")

    print("\n" + "=" * 70)
    print("EXPORT COMPLETE")
    print(f"  ONNX file: {dst}")
    print("=" * 70)


if __name__ == "__main__":
    main()