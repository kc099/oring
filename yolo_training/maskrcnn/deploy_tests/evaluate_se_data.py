"""
Run one or more models over the camera folders of the data config root (G:\\se_data) the way RoboViz feeds them, and
write the per-image results ("expected" CSV - compare_with_roboviz_bench.py checks RoboViz against it) plus a summary.

    conda activate dl
    python deploy_tests/evaluate_se_data.py --model <new .onnx or .pth> [--model <deployed .onnx> ...]
                                            [--cams CAM1,CAM2,CAM3,CAM4] [--dataset <dataset folder>] [--out-dir DIR]

Every image of <root>/<model>/good|bad/<CAM>/<date>/ is used, whatever the data config selects for training.
Truth per image:
  good            image in a good folder (and no mask)
  defect          image in a bad folder with a mask (the defect is drawn)
  bad_unlabelled  image in a bad folder without a mask - the PART is bad, but the defect may not be visible in this
                  camera view, so it is reported separately (detection rate), not as a miss
  good_with_mask  image in a good folder that has a mask (contradiction - listed, not scored)
Split: train / val when the image is in the dataset (by its original path), otherwise "unseen". Only val and unseen
images say anything about how the model generalises; train images are reported for completeness.

Preparation = RoboViz geometry: 2048x1536 (CAM3/CAM4) stretched (= its 4x4 bin), 2448x2048 (CAM1/CAM2) letterboxed to
512x384 with INTER_AREA: identical to RoboViz for CAM2 (since 2026-12-02); RoboViz's CAM1 uses GDI+ bicubic, so CAM1
scores close to the threshold can differ slightly. RoboViz.Bench is the final check.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import torch  # noqa: E402,F401  - before onnxruntime-gpu (cuDNN DLL order on Windows)
import cv2  # noqa: E402

from data_config import load_data_config, mask_list  # noqa: E402
from trainer_common import IMG_EXTS, fit_image, load_label  # noqa: E402
from trainer_eval import load_predictor  # noqa: E402
from trainer_settings import SETTINGS_FILE, TrainerSettings  # noqa: E402

TRUTHS = ("defect", "bad_unlabelled", "good", "good_with_mask")


def _cam_of(path: Path) -> str:
    return next((part.upper() for part in reversed(path.parts) if re.fullmatch(r"(?i)cam\d.*", part)), "?")


def _truth(cls: str, f: Path, mask_dirs: list[Path]) -> str:
    has_mask = False
    for md in mask_dirs:
        lp = md / (f.stem + "_mask.json")
        if lp.exists():
            try:
                has_mask = bool(load_label(lp)[0])
            except Exception:  # noqa: BLE001
                has_mask = False
            break
    if cls == "bad":
        return "defect" if has_mask else "bad_unlabelled"
    return "good_with_mask" if has_mask else "good"


def _files(d: Path, max_per_folder: int) -> list[Path]:
    files = sorted(p for p in d.rglob("*") if p.suffix.lower() in IMG_EXTS)
    return files[:: max(1, len(files) // max_per_folder)][:max_per_folder] if max_per_folder else files


def list_images(cfg: dict, cams: list[str], max_per_folder: int = 0, extra: list[str] = ()) -> list[dict]:
    """Every image of: the model folders (all of --cams, good and bad), the 'folders' entries of the config (all their
    images, whatever 'dates' says), and the --extra folders. Masks are looked up in every mask folder the config names
    for that image's folder."""
    root = Path(cfg["root"])
    folder_entries = []                     # (abs folder, class, [mask dir])
    for fe in cfg.get("folders", []):
        folder_entries.append((root / fe["path"], fe["class"], mask_list(root, fe.get("masks"))))
    for e in extra:                         # class=path[|masks]
        cls, _, rest = e.partition("=")
        path, _, masks = rest.partition("|")
        p = Path(path) if Path(path).is_absolute() else root / path
        folder_entries.append((p, cls.strip().lower(), [Path(masks) if Path(masks).is_absolute() else root / masks]
                               if masks else []))

    def extra_masks(f: Path) -> list[Path]:
        return [m for d, _, mds in folder_entries for m in mds if d in f.parents]

    out, seen = [], set()

    def add(f: Path, cls: str, group: str, mask_dirs: list[Path]):
        if str(f).lower() in seen:
            return
        seen.add(str(f).lower())
        out.append({"model_folder": group, "class": cls, "cam": _cam_of(f.parent), "date": f.parent.name,
                    "file": f.name, "path": str(f), "truth": _truth(cls, f, mask_dirs + extra_masks(f))})

    for m in cfg.get("models", []):
        mdir = root / m["folder"]
        for cls in ("good", "bad"):
            for cam in cams:
                camdir = mdir / cls / cam
                if camdir.is_dir():
                    for f in _files(camdir, max_per_folder):
                        add(f, cls, m["folder"], [mdir / m.get("masks", "masks")])
    for d, cls, mds in folder_entries:
        if not d.is_dir():
            raise ValueError(f"folder not found: {d}")
        for f in _files(d, max_per_folder):
            add(f, cls, d.relative_to(root).parts[0] if root in d.parents else d.name, mds)
    return out


def dataset_splits(dataset: Path) -> dict[str, str]:
    man = dataset / "manifest.json"
    if not man.exists():
        return {}
    return {str(Path(m["orig_path"])).lower(): m["split"] for m in json.loads(man.read_text(encoding="utf-8"))}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", required=True, help=".onnx or .pth; repeat to compare models")
    ap.add_argument("--settings", default=str(SETTINGS_FILE))
    ap.add_argument("--config", default="", help="data config (default: the one in the settings)")
    ap.add_argument("--cams", default="CAM1,CAM2,CAM3,CAM4")
    ap.add_argument("--dataset", default="", help="dataset folder for the train/val split (default: from the settings)")
    ap.add_argument("--threshold", type=float, default=None)
    ap.add_argument("--min-area", type=int, default=0,
                    help="RoboViz MinDefectAreaPx: a detection counts only when its mask (pixels > 0.5 at 512x384) "
                         "has at least this many pixels. 0 = every detection counts. The CSV always lists all areas.")
    ap.add_argument("--extra", action="append", default=[], metavar="CLASS=PATH[|MASKS]",
                    help="more folders to evaluate, e.g. good=mODEL_2_SIDE/good/CAM2 or "
                         "bad=Model_1_bad_top/CAM1|Model_1_bad_top/CAM1/Masks (relative to the root)")
    ap.add_argument("--max-per-folder", type=int, default=0, help="quick check: at most N images per CAM folder")
    ap.add_argument("--out-dir", default=str(HERE / "results"))
    a = ap.parse_args()

    settings = TrainerSettings.load(a.settings)
    thr = a.threshold if a.threshold is not None else settings.eval.score_threshold
    cfg = load_data_config(a.config or settings.dataset.data_config)
    cams = [c.strip() for c in a.cams.split(",") if c.strip()]
    images = list_images(cfg, cams, a.max_per_folder, a.extra)
    splits = dataset_splits(Path(a.dataset) if a.dataset else settings.training_dataset_dir())
    for im in images:
        im["split"] = splits.get(im["path"].lower(), "unseen")
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(images)} images ({', '.join(cams)}), threshold {thr}, min mask area {a.min_area} px, output {out_dir}",
          flush=True)

    # every image is read and prepared once, then run through all models
    preds = [load_predictor(mp, "auto") for mp in a.model]
    tags = [Path(mp).stem for mp in a.model]
    if len(set(tags)) != len(tags):
        tags = [f"{i + 1}_{t}" for i, t in enumerate(tags)]
    for t, pr in zip(tags, preds):
        print(f"model {t}: {pr.kind}", flush=True)
    rows: list[list[dict]] = [[] for _ in preds]
    t0 = time.time()
    for i, im in enumerate(images):
        raw = cv2.imread(im["path"], cv2.IMREAD_COLOR)
        im["size"] = f"{raw.shape[1]}x{raw.shape[0]}"
        img = fit_image(raw, 512, 384, "roboviz")[0]
        for k, pr in enumerate(preds):
            p = pr.predict(img)
            top = float(p.scores.max()) if len(p.scores) else 0.0
            keep = p.keep(thr)
            areas = [int((p.masks[j] > 0.5).sum()) for j in keep]     # same count as RoboViz MaskPixelCounts
            n = sum(ar >= a.min_area for ar in areas)
            rows[k].append({**im, "model": tags[k], "top_score": round(top, 5), "n_det": n,
                            "verdict": "DEFECT" if n else "GOOD",
                            "det_scores": ";".join(f"{p.scores[j]:.3f}" for j in keep),
                            "det_areas": ";".join(map(str, areas))})
        if i % 100 == 0:
            print(f"  {i}/{len(images)}  {time.time() - t0:.0f}s", flush=True)
    print(f"{len(images)} images x {len(preds)} models in {time.time() - t0:.0f}s", flush=True)

    summaries = []
    for tag, mp, r in zip(tags, a.model, rows):
        path = out_dir / f"expected_{tag}.csv"
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(r[0].keys()))
            w.writeheader()
            w.writerows(r)
        summaries.append((tag, mp, r))

    text = summarize(summaries, thr, cams)
    print("\n" + text)
    (out_dir / "summary.txt").write_text(text, encoding="utf-8")
    print(f"written: {out_dir / 'summary.txt'} and expected_<model>.csv")
    return 0


def summarize(summaries, thr: float, cams: list[str]) -> str:
    L = [f"Flagged as defect = any detection with score >= {thr}.",
         "defect / bad_unlabelled: higher is better (found).  good: lower is better (false alarms).", ""]
    for tag, mp, rows in summaries:
        L.append(f"== {tag}   ({mp})")
        # headline on val + unseen
        for scope, keep in (("val + unseen", ("val", "unseen")), ("val only", ("val",)), ("train (seen)", ("train",))):
            sub = [r for r in rows if r["split"] in keep]
            if not sub:
                continue
            tp = sum(r["truth"] == "defect" and r["n_det"] > 0 for r in sub)
            fn = sum(r["truth"] == "defect" and r["n_det"] == 0 for r in sub)
            fp = sum(r["truth"] == "good" and r["n_det"] > 0 for r in sub)
            tn = sum(r["truth"] == "good" and r["n_det"] == 0 for r in sub)
            p = tp / max(tp + fp, 1)
            rc = tp / max(tp + fn, 1)
            L.append(f"  {scope:13s} labelled defects found {tp}/{tp + fn} (recall {rc:.3f}), good flagged {fp}/{fp + tn}"
                     f" (false-alarm rate {fp / max(fp + tn, 1):.3f}), precision {p:.3f}")
        # per folder
        L.append(f"  {'folder':28s} {'truth':15s} {'split':7s} {'n':>5s} {'flagged':>8s} {'rate':>6s}")
        groups = defaultdict(list)
        for r in rows:
            groups[(r["model_folder"], r["cam"], r["truth"], r["split"])].append(r)
        for (mf, cam, truth, split), g in sorted(groups.items(), key=lambda kv: (kv[0][0], (cams.index(kv[0][1]) if kv[0][1] in cams else 99, kv[0][1]),
                                                                                 TRUTHS.index(kv[0][2]), kv[0][3])):
            k = sum(r["n_det"] > 0 for r in g)
            L.append(f"  {mf + '/' + cam:28s} {truth:15s} {split:7s} {len(g):5d} {k:8d} {k / len(g):6.2f}")
        L.append("")
    if len(summaries) > 1:
        a_tag, _, a_rows = summaries[0]
        for b_tag, _, b_rows in summaries[1:]:
            diff = [(x, y) for x, y in zip(a_rows, b_rows) if (x["n_det"] > 0) != (y["n_det"] > 0)]
            L.append(f"== {a_tag} vs {b_tag}: {len(diff)} of {len(a_rows)} images get a different verdict")
            by = defaultdict(lambda: [0, 0])
            for x, y in diff:
                by[(x["model_folder"], x["cam"], x["truth"])][0 if x["n_det"] > 0 else 1] += 1
            for (mf, cam, truth), (a_only, b_only) in sorted(by.items()):
                L.append(f"  {mf + '/' + cam:28s} {truth:15s} only {a_tag[:24]} flags: {a_only:4d}   "
                         f"only {b_tag[:24]} flags: {b_only:4d}")
            L.append("")
    return "\n".join(L)


if __name__ == "__main__":
    sys.exit(main())
