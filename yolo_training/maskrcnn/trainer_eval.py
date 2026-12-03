"""
Prediction, evaluation and ONNX export for the Mask R-CNN trainer.

Predictors wrap a PyTorch checkpoint (.pth) or an exported .onnx behind one interface, so a new model can be tested
against the one deployed in RoboViz on exactly the same images. A part counts as defective when any detection scores
>= the score threshold - RoboViz's rule (the class is ignored there).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import statistics
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from trainer_common import (IMG_EXTS, Callbacks, Cancelled, fit_image, load_label, map_category, polygon_to_mask,
                            scale_points)
from trainer_data import load_manifest
from trainer_settings import EvalSettings, ExportSettings, TrainerSettings

LEGACY_CLASSES = ["cut", "deformation", "hole", "tear"]


# ── Predictors ─────────────────────────────────────────────────────────────────────────────────────

@dataclass
class Prediction:
    boxes: np.ndarray    # (N, 4) x1 y1 x2 y2
    scores: np.ndarray   # (N,)
    labels: np.ndarray   # (N,) 1-based class ids
    masks: np.ndarray    # (N, H, W) probabilities

    def keep(self, score_thr: float) -> np.ndarray:
        return np.where(self.scores >= score_thr)[0]


class TorchPredictor:
    def __init__(self, path: str | Path, device: str = "auto"):
        import torch
        from trainer_train import load_checkpoint_model, resolve_device
        self.torch = torch
        self.device = resolve_device(device)
        self.model, self.cfg = load_checkpoint_model(path, self.device)
        self.names: list[str] = self.cfg["classes"]
        self.kind = f"PyTorch ({self.device.type})"
        self.path = str(path)

    def predict(self, bgr: np.ndarray) -> Prediction:
        t = self.torch
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        x = t.as_tensor(rgb, dtype=t.float32).permute(2, 0, 1).div(255.0).to(self.device)
        with t.no_grad():
            o = self.model([x])[0]
        return Prediction(o["boxes"].cpu().numpy(), o["scores"].cpu().numpy(), o["labels"].cpu().numpy(),
                          o["masks"].cpu().numpy()[:, 0] if len(o["scores"]) else np.zeros((0,) + bgr.shape[:2], np.float32))


class OnnxPredictor:
    def __init__(self, path: str | Path, device: str = "auto"):
        import torch  # noqa: F401 - must be imported BEFORE onnxruntime-gpu: if ORT loads its cuDNN first, torch's own
        #                  cuDNN DLL then fails to load (WinError 127) for the rest of the process
        import onnxruntime as ort
        avail = ort.get_available_providers()
        providers = ["CPUExecutionProvider"] if device == "cpu" or "CUDAExecutionProvider" not in avail \
            else ["CUDAExecutionProvider", "CPUExecutionProvider"]
        so = ort.SessionOptions()
        so.log_severity_level = 3   # errors only: ORT's CUDA memcpy warnings are noise here
        self.session = ort.InferenceSession(str(path), sess_options=so, providers=providers)
        self.input = self.session.get_inputs()[0].name
        self.kind = f"ONNX Runtime ({self.session.get_providers()[0].replace('ExecutionProvider', '')})"
        self.path = str(path)
        card = Path(path).with_name(Path(path).stem + "_card.json")
        self.names = (json.loads(card.read_text()).get("classes") if card.exists() else None) or LEGACY_CLASSES

    def predict(self, bgr: np.ndarray) -> Prediction:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        x = np.ascontiguousarray(rgb.transpose(2, 0, 1)[None].astype(np.float32) / 255.0)
        boxes, labels, scores, masks = self.session.run(None, {self.input: x})
        return Prediction(boxes, scores, labels, masks[:, 0] if len(scores) else np.zeros((0,) + bgr.shape[:2], np.float32))


def load_predictor(path: str | Path, device: str = "auto"):
    return OnnxPredictor(path, device) if str(path).lower().endswith(".onnx") else TorchPredictor(path, device)


# ── Evaluation items ───────────────────────────────────────────────────────────────────────────────

@dataclass
class EvalItem:
    name: str
    image: np.ndarray                       # BGR at model size
    gt_polys: Optional[list] = None         # [(class_id, [(x, y)...])] in model coordinates; None = truth unknown
    truth_defect: Optional[bool] = None
    source: str = ""


class ValSplitItems:
    """The validation split of a built dataset (truth from its annotations, source from its manifest)."""

    def __init__(self, dataset_dir: Path, binary: bool, limit: int = 0):
        d = Path(dataset_dir)
        coco = json.loads((d / "annotations" / "val.json").read_text())
        self.dir = d / "images" / "val"
        self.images = coco["images"][:limit] if limit else coco["images"]
        self.anns: dict[int, list] = {}
        for a in coco["annotations"]:
            self.anns.setdefault(a["image_id"], []).append(a)
        self.binary = binary
        self.manifest = load_manifest(d)

    def __len__(self):
        return len(self.images)

    def get(self, i: int) -> EvalItem:
        info = self.images[i]
        img = cv2.imread(str(self.dir / info["file_name"]))
        polys = []
        for a in self.anns.get(info["id"], []):
            seg = a["segmentation"]
            if seg:
                f = seg[0]
                polys.append((1 if self.binary else a["category_id"], [(f[k], f[k + 1]) for k in range(0, len(f), 2)]))
        return EvalItem(info["file_name"], img, polys, bool(polys), self.manifest.get(info["file_name"], {}).get("source", ""))


def _same_dir(a, b) -> bool:
    try:
        return os.path.normcase(os.path.realpath(a)) == os.path.normcase(os.path.realpath(b))
    except OSError:
        return False


class FolderItems:
    """Raw images of any folder, fitted to the model size. Truth: label files / all good / all defective / unknown.

    With truth='labels' an image without a label is good - EXCEPT when the folder is a bad (role 'defect') source:
    there an unlabelled image's truth is unknown (not counted in precision / recall), never good."""

    def __init__(self, folder: Path, settings: TrainerSettings, truth: str = "labels", label_dir: str = "",
                 only_file: str = ""):
        self.folder = Path(folder)
        self.files = [only_file] if only_file else             sorted(f for f in os.listdir(self.folder) if Path(f).suffix.lower() in IMG_EXTS)
        self.settings, self.truth = settings, truth
        try:
            from trainer_data import all_sources
            sources = all_sources(settings.dataset)
        except ValueError:                                  # a broken data config must not block testing
            sources = list(settings.dataset.sources)
        here = [s for s in sources if s.image_dir.strip() and _same_dir(s.image_dir, self.folder)]
        self.bad_folder = any(s.role == "defect" for s in here)
        # the label folder of the source this folder belongs to comes first (two models can share file names)
        from trainer_settings import split_label_dirs
        dirs = split_label_dirs(label_dir) + [d for s in here for d in s.label_dirs()] \
            + [d for s in sources for d in s.label_dirs()]
        self.label_dirs = list(dict.fromkeys(dirs))

    def __len__(self):
        return len(self.files)

    def _find_label(self, stem: str) -> Optional[Path]:
        for d in self.label_dirs:
            p = d / (stem + "_mask.json")
            if p.exists():
                return p
        return None

    def get(self, i: int) -> EvalItem:
        ds = self.settings.dataset
        f = self.files[i]
        raw = cv2.imread(str(self.folder / f), cv2.IMREAD_COLOR)
        img, tf = fit_image(raw, ds.out_width, ds.out_height, self.settings.eval.preprocess)
        polys, truth = None, None
        if self.truth == "labels":
            lp = self._find_label(Path(f).stem)
            polys = []
            if lp is not None:
                for p in load_label(lp)[0]:
                    c = map_category(p.category, ds.class_list, ds.binary_mode, "first_class")
                    if c is not None:
                        polys.append((c, scale_points(p.points, tf)))
            truth = True if polys else (None if self.bad_folder else False)
            if truth is None:
                polys = None            # unknown: its detections are not counted as false instances either
        elif self.truth in ("all_good", "all_defect"):
            truth = self.truth == "all_defect"
        return EvalItem(f, img, polys, truth)


# ── Evaluation ─────────────────────────────────────────────────────────────────────────────────────

def _iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter) / float(union) if union else 0.0


def evaluate(predictors: list, items, ev: EvalSettings, cb: Optional[Callbacks] = None) -> list[dict]:
    """Run every predictor over every item (each image is loaded once). One result dict per predictor:
    rows (per image), counts, precision/recall/F1, per-source and per-class breakdowns."""
    cb = cb or Callbacks()
    n = len(items)
    rows = [[] for _ in predictors]
    cls_stats = [dict() for _ in predictors]     # class id -> {gt, found, class_ok}
    false_inst = [0] * len(predictors)

    for i in range(n):
        if cb.should_stop():
            raise Cancelled()
        item = items.get(i)
        if item.image is None:
            continue
        h, w = item.image.shape[:2]
        gt_masks = [(c, polygon_to_mask(p, h, w).astype(bool)) for c, p in (item.gt_polys or [])]
        for k, pr in enumerate(predictors):
            pred = pr.predict(item.image)
            keep = pred.keep(ev.score_threshold)
            defect = len(keep) > 0
            top = float(pred.scores[keep].max()) if defect else (float(pred.scores.max()) if len(pred.scores) else 0.0)
            pm = [pred.masks[j] > ev.mask_threshold for j in keep]
            found = 0
            if item.gt_polys is not None:
                matched_pred = set()
                for c, gm in gt_masks:
                    cs = cls_stats[k].setdefault(c, {"gt": 0, "found": 0, "class_ok": 0})
                    cs["gt"] += 1
                    best, bj = 0.0, -1
                    for jj, m in enumerate(pm):
                        v = _iou(gm, m)
                        if v > best:
                            best, bj = v, jj
                    if best >= ev.match_iou:
                        cs["found"] += 1
                        found += 1
                        matched_pred.add(bj)
                        if int(pred.labels[keep[bj]]) == c:
                            cs["class_ok"] += 1
                for jj, m in enumerate(pm):
                    if jj not in matched_pred and not any(_iou(g, m) >= ev.match_iou for _, g in gt_masks):
                        false_inst[k] += 1
            outcome = ""
            if item.truth_defect is not None:
                outcome = ("TP" if defect else "FN") if item.truth_defect else ("FP" if defect else "TN")
            names = pr.names
            rows[k].append({"index": i, "name": item.name, "source": item.source, "truth": item.truth_defect, "pred": defect,
                            "outcome": outcome, "top_score": top, "n_det": len(keep),
                            "classes": ", ".join(sorted({names[int(pred.labels[j]) - 1] if 0 < int(pred.labels[j]) <= len(names)
                                                         else str(int(pred.labels[j])) for j in keep})),
                            "gt_total": len(gt_masks), "gt_found": found})
        if i % 5 == 0 or i == n - 1:
            cb.progress("test", i + 1, n, item.name)

    results = []
    for k, pr in enumerate(predictors):
        r = rows[k]
        cnt = {o: sum(1 for x in r if x["outcome"] == o) for o in ("TP", "FP", "FN", "TN")}
        results.append({"model": pr.path, "kind": pr.kind, "rows": r, "counts": cnt, **_prf(cnt),
                        "per_source": _per_source(r), "per_class": cls_stats[k], "false_instances": false_inst[k],
                        "class_names": pr.names, "images": len(r)})
    return results


def _prf(c: dict) -> dict:
    p = c["TP"] / max(c["TP"] + c["FP"], 1)
    r = c["TP"] / max(c["TP"] + c["FN"], 1)
    return {"precision": p, "recall": r, "f1": 2 * p * r / max(p + r, 1e-8),
            "fp_rate": c["FP"] / max(c["FP"] + c["TN"], 1)}


def _per_source(rows: list[dict]) -> dict:
    out: dict[str, dict] = {}
    for x in rows:
        if not x["outcome"]:
            continue
        s = out.setdefault(x["source"] or "(unknown)", {"TP": 0, "FP": 0, "FN": 0, "TN": 0})
        s[x["outcome"]] += 1
    for s in out.values():
        s.update(_prf(s))
    return out


def format_result(res: dict, ev: EvalSettings) -> str:
    c = res["counts"]
    names = res["class_names"]
    lines = [f"{res['kind']}  -  {Path(res['model']).name}  -  {res['images']} images",
             f"score >= {ev.score_threshold:.2f} counts as defect"]
    if sum(c.values()):
        lines += [f"TP {c['TP']}  FP {c['FP']}  FN {c['FN']}  TN {c['TN']}",
                  f"precision {res['precision']:.3f}   recall {res['recall']:.3f}   F1 {res['f1']:.3f}   "
                  f"false-alarm rate {res['fp_rate']:.3f}"]
    else:
        lines.append("no ground truth - only predictions")
    if res["per_class"]:
        lines.append("labelled defects found (mask overlap >= %.2f):" % ev.match_iou)
        for cid, s in sorted(res["per_class"].items()):
            nm = names[cid - 1] if 0 < cid <= len(names) else str(cid)
            lines.append(f"  {nm:15s} {s['found']:4d} / {s['gt']:4d}   right class {s['class_ok']:4d}")
        lines.append(f"  predicted defects not on any label: {res['false_instances']}")
    if len(res["per_source"]) > 1:
        lines.append("per source:")
        for src, s in sorted(res["per_source"].items()):
            lines.append(f"  {src[:34]:34s} TP {s['TP']:3d} FP {s['FP']:3d} FN {s['FN']:3d} TN {s['TN']:3d}   "
                         f"recall {s['recall']:.2f}  false-alarm {s['fp_rate']:.2f}")
    return "\n".join(lines)


# ── Export ─────────────────────────────────────────────────────────────────────────────────────────

def convert_to_opset15(src: Path, dst: Path) -> int:
    """opset 16/17 -> 15 so ONNX Runtime's CUDA provider can run RoiAlign. Every RoiAlign uses output_half_pixel, which
    is exactly RoiAlign-10's fixed behaviour, so dropping the attribute changes nothing. Returns RoiAlign nodes changed."""
    import onnx
    from onnx import helper

    model = onnx.load(str(src))

    def walk(g):
        for node in g.node:
            yield node
            for a in node.attribute:
                if a.g and a.g.node:
                    yield from walk(a.g)
                for sg in a.graphs:
                    yield from walk(sg)

    n = 0
    for node in walk(model.graph):
        if node.op_type == "RoiAlign":
            attrs = {a.name: a for a in node.attribute}
            if "coordinate_transformation_mode" in attrs:
                if helper.get_attribute_value(attrs["coordinate_transformation_mode"]).decode() != "output_half_pixel":
                    raise ValueError(f"{node.name}: RoiAlign mode has no opset-10 equivalent")
                node.attribute.remove(attrs["coordinate_transformation_mode"])
                n += 1
        elif node.op_type == "ScatterElements" and any(a.name == "reduction" for a in node.attribute):
            raise ValueError(f"{node.name}: ScatterElements uses 'reduction' (needs opset 16)")
    for o in model.opset_import:
        if o.domain == "":
            o.version = 15
    onnx.checker.check_model(model)
    onnx.save(model, str(dst))
    return n


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _count_ops(path: Path) -> dict:
    import onnx
    m = onnx.load(str(path), load_external_data=False)
    ops = {o.domain or "ai.onnx": o.version for o in m.opset_import}
    roi = [a for n in m.graph.node if n.op_type == "RoiAlign" for a in n.attribute if a.name == "coordinate_transformation_mode"]
    return {"opset": ops, "roialign_with_mode_attr": len(roi)}


def apply_export_post_processing(model, score_floor: float, max_detections: int, score_threshold: float) -> dict:
    """Set the score floor / detection cap that get baked into the exported graph. Detections at or above
    score_threshold are unchanged (NMS only lets a higher score suppress a lower one, and the cap keeps the top
    scores), so verdicts stay identical; the model just stops computing masks for detections nobody reads.
    The floor is capped at score_threshold. Returns what was applied (stored in the model card)."""
    rh = model.roi_heads
    trained = {"trained_score_floor": float(rh.score_thresh), "trained_max_detections": int(rh.detections_per_img)}
    floor = round(min(max(float(score_floor), float(rh.score_thresh)), float(score_threshold)), 4)
    rh.score_thresh, rh.detections_per_img = floor, int(max_detections)
    return {"score_floor": floor, "max_detections": int(max_detections), **trained}


def export_onnx(settings: TrainerSettings, checkpoint: str | Path, out_dir: Path, cb: Optional[Callbacks] = None,
                sample_dir: Optional[Path] = None) -> dict:
    import torch
    from trainer_train import load_checkpoint_model

    cb = cb or Callbacks()
    ex = settings.export
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = out_dir / f"{ex.file_name}.onnx"

    cb.progress("export", 0, 4, "loading checkpoint")
    model, cfg = load_checkpoint_model(checkpoint, "cpu")
    cb.log(f"Checkpoint: epoch {(cfg.get('epoch') or 0) + 1}, classes {cfg['classes']}")
    post = apply_export_post_processing(model, ex.score_floor, ex.max_detections, settings.eval.score_threshold)
    cb.log(f"Exported post-processing: detections below {post['score_floor']} dropped, at most {post['max_detections']} "
           f"per image (training used {post['trained_score_floor']} / {post['trained_max_detections']})")
    dummy =torch.randn(1, 3, 720, 720, dtype=torch.float32)   # same dummy as the export of the deployed model

    def do_export(path: Path, opset: int):
        torch.onnx.export(model, (dummy,), str(path), opset_version=opset, dynamo=False,
                          input_names=["image"], output_names=["boxes", "labels", "scores", "masks"],
                          dynamic_axes={"image": {0: "batch", 2: "height", 3: "width"}, "boxes": {0: "num_detections"},
                                        "labels": {0: "num_detections"}, "scores": {0: "num_detections"},
                                        "masks": {0: "num_detections", 2: "height", 3: "width"}})

    cb.progress("export", 1, 4, f"exporting ONNX opset {ex.opset}")
    method = f"direct export at opset {ex.opset}"
    t0 = time.time()
    try:
        do_export(onnx_path, ex.opset)
        info = _count_ops(onnx_path)
        if ex.opset <= 15 and info["roialign_with_mode_attr"]:
            raise RuntimeError("export still carries RoiAlign-16 attributes")
    except Exception as e:
        if ex.opset > 15:
            raise
        cb.log(f"Direct opset-{ex.opset} export failed ({type(e).__name__}: {str(e)[:120]}) - exporting at 17 and converting")
        tmp = out_dir / f"{ex.file_name}_opset17.onnx"
        do_export(tmp, 17)
        n = convert_to_opset15(tmp, onnx_path)
        tmp.unlink(missing_ok=True)
        method = f"export at opset 17, converted to 15 ({n} RoiAlign nodes)"
    cb.log(f"ONNX written: {onnx_path} ({onnx_path.stat().st_size / 2**20:.0f} MB, {method}, {time.time() - t0:.0f}s)")
    info = _count_ops(onnx_path)
    report: dict = {"onnx": str(onnx_path), "method": method, "ops": info, "sha256": _sha(onnx_path),
                    "post_processing": post}

    if ex.verify:
        cb.progress("export", 2, 4, "verifying against PyTorch")
        report["verify"] = _verify(model, onnx_path, settings, sample_dir, cb)
    if ex.benchmark:
        cb.progress("export", 3, 4, "timing ONNX Runtime")
        report["speed"] = _benchmark(onnx_path, settings, sample_dir)
        cb.log(f"ONNX Runtime speed: {report['speed']}")

    card = {"classes": cfg["classes"], "num_classes": cfg["num_classes"], "input": "image [1,3,H,W] float RGB 0-1",
            "model_input_size": cfg.get("out_size"), "checkpoint": str(checkpoint), "checkpoint_epoch": (cfg.get("epoch") or 0) + 1,
            "best_val_loss": cfg.get("best_val_loss"), "exported_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "export": report, "model_settings": cfg.get("model"), "trainer_settings": settings.to_dict(),
            "deploy_notes": ["RoboViz loads Assets/maskrcnn_oring_combined.onnx (GPU; must be opset 15 or lower). "
                             "Since 2026-12-03 it no longer uses a maskrcnn_oring_combined_op15.onnx copy.",
                             "To deploy: back it up, copy this file over it, run the RoboViz benchmark "
                             "(RoboViz.Bench) and compare verdicts before using it on the line."]}
    card_path = out_dir / f"{ex.file_name}_card.json"
    card_path.write_text(json.dumps(card, indent=2, default=str), encoding="utf-8")
    report["card"] = str(card_path)

    if ex.copy_to.strip():
        dest_dir = Path(ex.copy_to)
        dest_dir.mkdir(parents=True, exist_ok=True)
        copied = []
        for src in (onnx_path, card_path):
            dst = dest_dir / src.name
            k = 1
            while dst.exists():
                dst = dest_dir / f"{src.stem}_{k}{src.suffix}"
                k += 1
            shutil.copy2(src, dst)
            copied.append(str(dst))
        report["copied_to"] = copied
        cb.log("Copied (never overwriting): " + ", ".join(copied))
    cb.progress("export", 4, 4, "done")
    return report


def _sample_images(settings: TrainerSettings, sample_dir: Optional[Path], n: int) -> list[np.ndarray]:
    d = Path(sample_dir) if sample_dir else settings.training_dataset_dir() / "images" / "val"
    files = sorted(f for f in os.listdir(d) if Path(f).suffix.lower() in IMG_EXTS)[:: max(1, len(os.listdir(d)) // max(n, 1))][:n] \
        if d.is_dir() else []
    return [cv2.imread(str(d / f)) for f in files]


def _verify(model, onnx_path: Path, settings: TrainerSettings, sample_dir, cb: Callbacks) -> dict:
    import torch
    imgs = _sample_images(settings, sample_dir, settings.export.verify_images)
    if not imgs:
        return {"skipped": "no sample images found"}
    ort_pred = OnnxPredictor(onnx_path, "auto")
    thr = settings.eval.score_threshold
    count_mismatch, max_score, max_box = 0, 0.0, 0.0
    for im in imgs:
        rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
        with torch.no_grad():
            o = model([torch.as_tensor(rgb, dtype=torch.float32).permute(2, 0, 1).div(255.0)])[0]
        a = ort_pred.predict(im)
        ia, ib = np.where(o["scores"].numpy() >= thr)[0], a.keep(thr)
        if len(ia) != len(ib):
            count_mismatch += 1
            continue
        if len(ia):
            max_score = max(max_score, float(np.abs(o["scores"].numpy()[ia] - a.scores[ib]).max()))
            max_box = max(max_box, float(np.abs(o["boxes"].numpy()[ia] - a.boxes[ib]).max()))
    ok = count_mismatch == 0 and max_score < 1e-2 and max_box < 1.0
    res = {"images": len(imgs), "detection_count_mismatches": count_mismatch, "max_score_diff": max_score,
           "max_box_diff_px": max_box, "ok": ok, "provider": ort_pred.kind}
    cb.log(f"Verify vs PyTorch on {len(imgs)} images: {count_mismatch} count mismatches, max score diff {max_score:.5f}, "
           f"max box diff {max_box:.3f} px -> {'OK' if ok else 'CHECK'}")
    return res


def _benchmark(onnx_path: Path, settings: TrainerSettings, sample_dir: Optional[Path] = None) -> str:
    pr = OnnxPredictor(onnx_path, "auto")
    imgs = _sample_images(settings, sample_dir, 1)
    img = imgs[0] if imgs else np.random.randint(0, 255, (settings.dataset.out_height, settings.dataset.out_width, 3), dtype=np.uint8)
    for _ in range(3):
        pr.predict(img)
    t = []
    for _ in range(20):
        t0 = time.perf_counter()
        pr.predict(img)
        t.append((time.perf_counter() - t0) * 1000)
    return f"{pr.kind}: median {statistics.median(t):.0f} ms, min {min(t):.0f} ms per image (%s)" % ("one validation image" if imgs else "random noise input")
