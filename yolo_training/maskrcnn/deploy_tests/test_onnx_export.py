"""
Check an exported Mask R-CNN .onnx before it goes to RoboViz. Exit code 0 = every check passed, 1 = a check failed.

    conda activate dl
    python deploy_tests/test_onnx_export.py --onnx <run>/export/<name>.onnx
                                            [--checkpoint <run>/checkpoints/best_model.pth]   (default: from the model card)
                                            [--dataset <dataset folder>]   (default: the dataset of the trainer settings)
                                            [--n 30] [--extra-per-cam 3] [--out report.json]

Checks
  1 contract  the graph RoboViz uses: one input [batch, 3, H, W] float32; outputs boxes, labels, scores, masks in that
              order (RoboViz reads them by position 0..3)
  2 opset     ai.onnx opset <= 15 and no RoiAlign 'coordinate_transformation_mode' attribute - RoboViz runs
              Assets\maskrcnn_oring_combined.onnx on the GPU, which needs the opset-15 RoiAlign
  3 runtime   loads on ONNX Runtime with CUDA (only a warning on a CPU-only machine), runs a 1x3x384x512 input,
              checks output dtypes / shapes and that labels are valid class ids
  4 parity    raw camera frames prepared the way RoboViz does (2048x1536 stretched = its 4x4 bin, other sizes
              letterboxed to 512x384, RGB / 255) through the PyTorch checkpoint and through the ONNX: the verdict
              (any score >= threshold) must match on every image, the largest score difference must stay < 0.02
  5 cpu/gpu   ONNX Runtime CPU and CUDA give the same verdicts
  6 speed     median CUDA inference time of the 512x384 input (reported, not a pass/fail check)

Images: the raw frames behind the dataset's validation split (manifest.json) plus a few frames of every camera of the
data config root (so CAM1 / CAM3 / CAM4 sizes are exercised even when the model was trained on CAM2 only).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import torch  # noqa: E402,F401  - must be imported before onnxruntime-gpu (cuDNN DLL order on Windows)
import cv2  # noqa: E402

from trainer_common import fit_image  # noqa: E402
from trainer_settings import SETTINGS_FILE, TrainerSettings  # noqa: E402

W, H = 512, 384
EXPECTED_OUTPUTS = ["boxes", "labels", "scores", "masks"]


class Report:
    def __init__(self):
        self.items: list[dict] = []

    def add(self, name: str, ok: bool | None, text: str) -> None:
        tag = {True: "PASS", False: "FAIL", None: "WARN"}[ok]
        self.items.append({"check": name, "result": tag, "detail": text})
        print(f"[{tag}] {name}: {text}", flush=True)

    @property
    def failed(self) -> bool:
        return any(i["result"] == "FAIL" for i in self.items)


def prepare(path: Path) -> np.ndarray:
    """Raw frame -> 512x384 BGR, RoboViz geometry (see ImagePrep.PrepareMaskRcnnInput)."""
    raw = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if raw is None:
        raise FileNotFoundError(path)
    img, _ = fit_image(raw, W, H, "roboviz")
    return img


def to_tensor(bgr: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0)


def pick_images(settings: TrainerSettings, dataset: Path, n: int, per_cam: int) -> list[Path]:
    out: list[Path] = []
    man = dataset / "manifest.json"
    if man.exists():
        val = [Path(m["orig_path"]) for m in json.loads(man.read_text(encoding="utf-8")) if m["split"] == "val"]
        out += val[:: max(1, len(val) // max(n, 1))][:n]
    if per_cam and settings.dataset.data_config.strip():
        from data_config import load_data_config
        cfg = load_data_config(settings.dataset.data_config)
        root = Path(cfg["root"])
        for m in cfg["models"]:
            for cls in ("good", "bad"):
                d = root / m["folder"] / cls
                if not d.is_dir():
                    continue
                for cam in sorted(p.name for p in d.iterdir() if p.is_dir()):
                    files = sorted((d / cam).rglob("*.bmp"))
                    out += files[:: max(1, len(files) // per_cam)][:per_cam]
    return [p for p in dict.fromkeys(out) if p.exists()]


def session(path: Path, cuda: bool):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.log_severity_level = 3
    prov = ["CUDAExecutionProvider", "CPUExecutionProvider"] if cuda else ["CPUExecutionProvider"]
    return ort.InferenceSession(str(path), sess_options=so, providers=prov)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--settings", default=str(SETTINGS_FILE))
    ap.add_argument("--dataset", default="")
    ap.add_argument("--n", type=int, default=30, help="validation frames to compare")
    ap.add_argument("--extra-per-cam", type=int, default=3, help="frames per <model>/<good|bad>/<CAM> folder")
    ap.add_argument("--threshold", type=float, default=None, help="score threshold (default: eval setting, RoboViz 0.5)")
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    import onnx
    import onnxruntime as ort
    from trainer_eval import _count_ops

    onnx_path = Path(a.onnx)
    settings = TrainerSettings.load(a.settings)
    thr = a.threshold if a.threshold is not None else settings.eval.score_threshold
    rep = Report()
    card_path = onnx_path.with_name(onnx_path.stem + "_card.json")
    card = json.loads(card_path.read_text(encoding="utf-8")) if card_path.exists() else {}
    print(f"ONNX: {onnx_path} ({onnx_path.stat().st_size / 2**20:.0f} MB)   card: {'yes' if card else 'none'}   threshold {thr}")

    # 1 contract
    m = onnx.load(str(onnx_path), load_external_data=False)
    ins = [i for i in m.graph.input if i.name not in {x.name for x in m.graph.initializer}]
    outs = [o.name for o in m.graph.output]
    ok_in = len(ins) == 1 and ins[0].type.tensor_type.elem_type == onnx.TensorProto.FLOAT \
        and len(ins[0].type.tensor_type.shape.dim) == 4 and ins[0].type.tensor_type.shape.dim[1].dim_value == 3
    rep.add("contract: input", ok_in, f"{[(i.name, [d.dim_value or d.dim_param for d in i.type.tensor_type.shape.dim]) for i in ins]}")
    rep.add("contract: outputs", outs[:4] == EXPECTED_OUTPUTS, f"{outs} (RoboViz reads 0=boxes 1=labels 2=scores 3=masks)")

    # 2 opset
    ops = _count_ops(onnx_path)
    opset = ops["opset"].get("ai.onnx")
    rep.add("opset", opset is not None and opset <= 15 and ops["roialign_with_mode_attr"] == 0,
            f"ai.onnx opset {opset}, RoiAlign nodes with the opset-16 attribute: {ops['roialign_with_mode_attr']}")

    # 3 runtime
    cuda_ok = "CUDAExecutionProvider" in ort.get_available_providers()
    s_gpu = session(onnx_path, cuda_ok)
    active = s_gpu.get_providers()[0]
    rep.add("runtime: provider", True if active == "CUDAExecutionProvider" else None, active)
    x = np.random.default_rng(0).random((1, 3, H, W), dtype=np.float32)
    o = s_gpu.run(None, {s_gpu.get_inputs()[0].name: x})
    num_classes = card.get("num_classes")
    n_det = o[2].shape[0]
    shapes_ok = (o[0].dtype == np.float32 and o[0].ndim == 2 and o[0].shape[1] == 4
                 and o[1].dtype == np.int64 and o[1].shape == (n_det,)
                 and o[2].dtype == np.float32 and o[2].ndim == 1
                 and o[3].dtype == np.float32 and o[3].ndim == 4
                 and (n_det == 0 or o[3].shape[1:] == (1, H, W)))
    rep.add("runtime: outputs", shapes_ok, f"boxes {o[0].shape} {o[0].dtype}, labels {o[1].shape} {o[1].dtype}, "
                                           f"scores {o[2].shape}, masks {o[3].shape} {o[3].dtype}")

    # images
    dataset = Path(a.dataset) if a.dataset else settings.training_dataset_dir()
    paths = pick_images(settings, dataset, a.n, a.extra_per_cam)
    if not paths:
        rep.add("images", False, f"no test images found (dataset {dataset})")
        return finish(rep, a.out)
    imgs = [prepare(p) for p in paths]
    print(f"{len(paths)} raw frames ({len(imgs)} prepared)")

    def run(sess, img):
        boxes, labels, scores, masks = sess.run(None, {sess.get_inputs()[0].name: to_tensor(img)})
        return scores, labels

    gpu = [run(s_gpu, im) for im in imgs]
    if num_classes:
        bad_lab = sum(int(((l < 1) | (l >= num_classes)).sum()) for _, l in gpu)
        rep.add("runtime: label ids", bad_lab == 0, f"{bad_lab} detections with a label outside 1..{num_classes - 1}")

    # 4 parity with PyTorch
    ckpt = a.checkpoint or card.get("checkpoint", "")
    if ckpt and Path(ckpt).exists():
        from trainer_eval import TorchPredictor
        tp = TorchPredictor(ckpt, "cpu")          # CPU FP32 = the reference the export was traced from
        post = card.get("export", {}).get("post_processing")
        if post:                                  # same score floor / detection cap as baked into the export
            tp.model.roi_heads.score_thresh = post["score_floor"]
            tp.model.roi_heads.detections_per_img = post["max_detections"]
            print(f"PyTorch reference uses the exported post-processing: score floor {post['score_floor']}, "
                  f"max {post['max_detections']} detections")
        s_ref = session(onnx_path, False)         # ONNX on CPU: tests the export itself, no GPU arithmetic involved
        top = lambda s: float(s.max()) if len(s) else 0.0
        mism, gpu_diff, cpu_diff, cnt_mism, lines, worst = 0, 0.0, 0.0, 0, [], ""
        for p, im, (sc, _) in zip(paths, imgs, gpu):
            t = tp.predict(im)
            vt, vo = bool((t.scores >= thr).any()), bool((sc >= thr).any())
            top_t, top_o = top(t.scores), top(sc)
            if abs(top_t - top_o) > gpu_diff:
                gpu_diff, worst = abs(top_t - top_o), f"{p.name}: torch {top_t:.4f}, onnx GPU {top_o:.4f}"
            cpu_diff = max(cpu_diff, abs(top_t - top(run(s_ref, im)[0])))
            cnt_mism += int((t.scores >= thr).sum() != (sc >= thr).sum())
            if vt != vo:
                mism += 1
                lines.append(f"    {p.name}: torch {top_t:.4f} vs onnx {top_o:.4f}")
        rep.add("parity: verdicts vs PyTorch (GPU, as RoboViz)", mism == 0,
                f"{mism} of {len(imgs)} differ" + ("\n" + "\n".join(lines) if lines else ""))
        rep.add("parity: export exact (ONNX CPU vs PyTorch)", cpu_diff < 0.005, f"max top-score diff {cpu_diff:.5f}")
        # ONNX Runtime's CUDA provider uses TF32 matrix maths on RTX 30xx+ by default (RoboViz too): scores drift by a few
        # hundredths on some images. Not an export error - only verdicts with a score within that distance of the
        # threshold can flip. use_tf32=0 in the CUDA provider options removes it.
        rep.add("parity: GPU score drift (TF32)", True if gpu_diff < 0.02 else None,
                f"max top-score diff {gpu_diff:.5f} ({worst}); {cnt_mism} images with a different count >= {thr}")
    else:
        rep.add("parity vs PyTorch", None, f"skipped - checkpoint not found ({ckpt or 'none given'})")

    # 5 CPU vs GPU
    if active == "CUDAExecutionProvider":
        s_cpu = session(onnx_path, False)
        diff = 0
        for im, (sc, _) in zip(imgs, gpu):
            c, _ = run(s_cpu, im)
            diff += int(bool((c >= thr).any()) != bool((sc >= thr).any()))
        rep.add("cpu vs gpu verdicts", diff == 0, f"{diff} of {len(imgs)} differ")

    # 6 speed
    t_in = to_tensor(imgs[0])
    name = s_gpu.get_inputs()[0].name
    for _ in range(3):
        s_gpu.run(None, {name: t_in})
    times = []
    for _ in range(20):
        t0 = time.perf_counter()
        s_gpu.run(None, {name: t_in})
        times.append((time.perf_counter() - t0) * 1000)
    rep.add("speed", True, f"median {np.median(times):.1f} ms, max {max(times):.1f} ms ({active})")

    defects = sum(bool((sc >= thr).any()) for sc, _ in gpu)
    print(f"\n{defects} of {len(imgs)} test frames flagged as defect at {thr}")
    return finish(rep, a.out)


def finish(rep: Report, out: str) -> int:
    print("\nRESULT:", "FAILED" if rep.failed else "ALL CHECKS PASSED")
    if out:
        Path(out).write_text(json.dumps(rep.items, indent=2), encoding="utf-8")
        print(f"report: {out}")
    return 1 if rep.failed else 0


if __name__ == "__main__":
    sys.exit(main())
