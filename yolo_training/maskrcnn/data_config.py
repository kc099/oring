"""
Data sources described by a JSON file (data_config.json) for the camera-folder layout of G:\\se_data:

    <root>/<model folder>/good/<CAM>/<date>/*.bmp
    <root>/<model folder>/bad/<CAM>/<date>/*.bmp
    <root>/<model folder>/masks/<image name>_mask.json        (one flat mask folder per model)

For every model you choose which CAM folders of `good` and of `bad` are used (and optionally which dates). Every
chosen <CAM>/<date> folder becomes one source: `good` folders get role "good", `bad` folders role "defect" - so an
image in a bad folder WITHOUT a mask is skipped, never trained as good (see trainer_data.py).

Folder names are matched exactly as written (e.g. "Model-_1"); a name that does not exist stops the scan / build with
the list of names that do exist, so a typo can never silently drop data.

    {
      "root": "G:\\\\se_data",
      "fit": "letterbox",
      "models": [
        {"folder": "Model-_1", "tag": "M1", "include": true, "masks": "masks",
         "good": ["CAM2"], "bad": ["CAM2"], "dates": []}
      ]
    }

Folders that do not follow that layout, or keep their masks somewhere else, go in a "folders" list (read after
"models"); each entry is one folder with its own class and mask folder:

      "folders": [
        {"path": "Model_2/bad/CAM4", "class": "bad", "masks": "Model_2/bad/CAM4/Masks", "tag": "M2", "dates": []},
        {"path": "mODEL_2_SIDE/good/CAM3", "class": "good", "tag": "M2side"}
      ]

path   relative to root (or absolute): a CAM folder whose date sub-folders hold the images (sub-folders without
       images, e.g. "Masks", are ignored), or a folder that holds the images itself.
masks  folder of <image name>_mask.json, relative to root (or absolute); required for a bad folder, optional for a
       good one. May be a list - the first folder that has an image's mask is used (newest labels first).

fit    roboviz (default) | stretch | letterbox - how frames are fitted to 512x384 ("fit" in a model overrides the
       global one). roboviz = what RoboViz does: 2048x1536 (CAM3/CAM4) stretched = 4x4 bin, other sizes letterboxed.
tag    short name put in front of every output file name (with good/bad and the date) so names never collide.
dates  [] = every date folder; otherwise only these, e.g. ["2026-11-25"].
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from trainer_common import IMG_EXTS
from trainer_settings import SourceEntry

CLASSES = ("good", "bad")
FIT_CHOICES = ("roboviz", "stretch", "letterbox")


def _subdirs(p: Path) -> list[str]:
    return sorted(d for d in os.listdir(p) if (p / d).is_dir())


def _has_images(p: Path) -> bool:
    return any(Path(f).suffix.lower() in IMG_EXTS for f in os.listdir(p))


def _need_dir(p: Path, what: str) -> None:
    if not p.is_dir():
        parent = p.parent
        have = ", ".join(_subdirs(parent)) if parent.is_dir() else f"(parent folder {parent} does not exist either)"
        raise ValueError(f"data config: {what} '{p.name}' not found in {parent}. Existing folders: {have}")


def load_data_config(path: str | Path) -> dict:
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"data config file not found: {path}")
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"data config {path} is not valid JSON: {e}") from e
    for key in ("models", "folders"):
        if not isinstance(cfg.get(key, []), list):
            raise ValueError(f"data config {path}: '{key}' must be a list")
    if not cfg.get("models") and not cfg.get("folders"):
        raise ValueError(f"data config {path}: neither 'models' nor 'folders' lists anything")
    return cfg


def _image_folders(camdir: Path, want_dates: list[str]) -> list[tuple[str, Path]]:
    """(date, folder) for a CAM folder: its date sub-folders that hold images (a 'Masks' folder or other sub-folder
    without images is ignored), plus the CAM folder itself when images lie directly in it ('nodate')."""
    dated = [d for d in _subdirs(camdir) if _has_images(camdir / d)]
    if want_dates:
        if not any(d in dated for d in want_dates):
            raise ValueError(f"data config: none of the dates {want_dates} exists in {camdir} "
                             f"(folders with images: {', '.join(dated) or 'none'})")
        dated = [d for d in dated if d in want_dates]
    out = [(d, camdir / d) for d in dated]
    if _has_images(camdir):
        out.insert(0, ("nodate", camdir))
    if not out:
        raise ValueError(f"data config: no images in {camdir} or its date folders")
    return out


def mask_list(root: Path, masks) -> list[Path]:
    """'masks' of a folders entry: one folder or a list (relative to root, or absolute). For an image the first folder
    that holds its <name>_mask.json wins, so put the newest labels first."""
    if not masks:
        return []
    if isinstance(masks, str):
        masks = [masks]
    return [root / m for m in masks if m]


def _check_fit(fit: str, where: str) -> str:
    if fit not in FIT_CHOICES:
        raise ValueError(f"data config: {where}: fit must be one of {FIT_CHOICES}, not '{fit}'")
    return fit


def expand_data_config(path: str | Path) -> list[SourceEntry]:
    """One SourceEntry per chosen image folder: first the 'models' entries (model, good, bad, cam, date), then the
    'folders' entries in the order written."""
    cfg = load_data_config(path)
    root = Path(cfg.get("root", ""))
    if not root.is_dir():
        raise ValueError(f"data config: root folder not found: {root}")
    default_fit = cfg.get("fit", "roboviz")
    out: list[SourceEntry] = []
    tags: set[str] = set()
    for i, m in enumerate(cfg.get("models", [])):
        if not m.get("include", True):
            continue
        folder = m.get("folder", "")
        if not folder:
            raise ValueError(f"data config: models[{i}] has no 'folder'")
        mdir = root / folder
        _need_dir(mdir, "model folder")
        tag = m.get("tag") or folder
        if tag in tags:
            raise ValueError(f"data config: tag '{tag}' is used by two models - output names would collide")
        tags.add(tag)
        fit = _check_fit(m.get("fit", default_fit), folder)
        mask_dir = mdir / m.get("masks", "masks")
        _need_dir(mask_dir, f"{folder} mask folder")
        want_dates = [str(d) for d in m.get("dates") or []]
        for cls in CLASSES:
            cams = m.get(cls) or []
            if isinstance(cams, str):
                cams = [cams]
            if not cams:
                continue
            cdir = mdir / cls
            _need_dir(cdir, f"{folder} class folder")
            for cam in cams:
                camdir = cdir / cam
                _need_dir(camdir, f"{folder}/{cls} camera folder")
                for date, d in _image_folders(camdir, want_dates):
                    out.append(SourceEntry(
                        name=f"{folder}/{cls}/{cam}/{date}", image_dir=str(d), label_dir=str(mask_dir), handling=fit,
                        role="good" if cls == "good" else "defect", include=True, prefix=f"{tag}_{cls}_{date}_"))

    # 'folders': any folder with its own mask folder, e.g.
    #   {"path": "Model_2/bad/CAM4", "class": "bad", "masks": "Model_2/bad/CAM4/Masks", "tag": "M2", "dates": []}
    # path (relative to root, or absolute) is a CAM folder with date sub-folders, or a folder holding the images.
    for i, f in enumerate(cfg.get("folders", [])):
        if not f.get("include", True):
            continue
        rel = f.get("path", "")
        cls = f.get("class", "")
        if not rel or cls not in CLASSES:
            raise ValueError(f"data config: folders[{i}] needs 'path' and 'class' (good or bad)")
        d0 = root / rel
        _need_dir(d0, f"folders[{i}] path")
        mask_dirs = mask_list(root, f.get("masks"))
        for md in mask_dirs:
            _need_dir(md, f"folders[{i}] mask folder")
        if not mask_dirs and cls == "bad":
            raise ValueError(f"data config: folders[{i}] ({rel}) is a bad folder without 'masks' - "
                             "every image would be skipped")
        tag = f.get("tag") or Path(rel).parts[0]
        fit = _check_fit(f.get("fit", default_fit), rel)
        for date, d in _image_folders(d0, [str(x) for x in f.get("dates") or []]):
            out.append(SourceEntry(
                name=f"{rel}/{date}".replace("\\", "/"), image_dir=str(d), label_dir=";".join(map(str, mask_dirs)),
                handling=fit, role="good" if cls == "good" else "defect", include=True, prefix=f"{tag}_{cls}_{date}_"))
    return out
