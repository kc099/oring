"""
Dataset scanning and building for the Mask R-CNN trainer (no torch needed).

Sources are the rows of the Sources table followed by the folders chosen in the data config file (data_config.json,
see data_config.py). They are walked in order (an output name already seen is skipped), the images that are used are
shuffled with random.seed(seed), the first max(1, int(n * val_fraction)) become validation (with keep_split_from:
images of that earlier build keep their split, only new ones are split this way), every image is resized to the model
size and saved as PNG, and polygon labels are scaled with it.

What an image is trained as depends on its source's role and on whether it has a label (<name>_mask.json):

    role     with mask                               without mask
    defect   defect                                  SKIPPED - a bad image whose defect was not drawn is not good
    good     dataset.good_with_label (default skip)  good
    mixed    defect                                  good

An image whose label file cannot be read, or whose polygons are all dropped (unknown class + 'ignore the polygon'),
counts as "without mask" - except that an unreadable label file always skips the image.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2

from trainer_common import (IMG_EXTS, Callbacks, Cancelled, fit_image, load_label, map_category,
                            polygon_area, polygon_to_bbox, polygon_to_coco_segmentation, scale_points)
from trainer_settings import DatasetSettings, SourceEntry

MARKER = "manifest.json"   # a dataset folder is only ever cleaned if it contains this file (or is empty)

# what an image is used as (Record.status)
USE_DEFECT = "defect"
USE_GOOD = "good"
SKIP_BAD_NO_MASK = "skip: bad folder, no mask"
SKIP_GOOD_WITH_MASK = "skip: good folder, has a mask"
SKIP_LABEL_ERROR = "skip: label file unreadable"
SKIP_REASONS = (SKIP_BAD_NO_MASK, SKIP_GOOD_WITH_MASK, SKIP_LABEL_ERROR)


@dataclass
class Record:
    stem: str                    # file name without extension - the label is <stem>_mask.json
    img_path: Path
    label_path: Optional[Path]
    source: str
    source_index: int
    handling: str
    role: str
    out_stem: str = ""           # source prefix + stem: the output file name and the duplicate check
    status: str = ""             # USE_* / SKIP_* (set by scan / build)


def all_sources(ds: DatasetSettings) -> list[SourceEntry]:
    """The Sources table, then the folders chosen in the data config file (if one is set)."""
    out = list(ds.sources)
    if ds.data_config.strip():
        from data_config import expand_data_config
        out += expand_data_config(ds.data_config)
    return out


def collect_records(ds: DatasetSettings) -> tuple[list[Record], list[dict], list[tuple[str, str, str]]]:
    """Walk the sources in order. Returns (records, per-source info, duplicates skipped as (name, kept_in, skipped_in))."""
    records: list[Record] = []
    infos: list[dict] = []
    seen: dict[str, str] = {}
    dups: list[tuple[str, str, str]] = []
    for si, src in enumerate(all_sources(ds)):
        info = {"name": src.name or Path(src.image_dir).name, "include": src.include, "image_dir": src.image_dir,
                "label_dir": src.label_dir, "role": src.role, "folder_exists": False, "images": 0,
                "skipped_duplicates": 0, "dup_stems": []}
        infos.append(info)
        if not src.include:
            continue
        folder = Path(src.image_dir)
        if not folder.is_dir():
            continue
        info["folder_exists"] = True
        label_dirs = src.label_dirs()
        for f in sorted(os.listdir(folder)):
            if Path(f).suffix.lower() not in IMG_EXTS:
                continue
            stem = Path(f).stem
            out_stem = src.prefix + stem
            if out_stem in seen:
                dups.append((out_stem, seen[out_stem], info["name"]))
                info["skipped_duplicates"] += 1
                info["dup_stems"].append(stem)
                continue
            seen[out_stem] = info["name"]
            lp = next((p for p in (d / (stem + "_mask.json") for d in label_dirs) if p.exists()), None)
            records.append(Record(stem, folder / f, lp,
                                  info["name"], si, src.handling, src.role, out_stem))
            info["images"] += 1
    return records, infos, dups


def read_polygons(rec: Record, ds: DatasetSettings, strict: bool) -> tuple[list[tuple[int, list]], list[str], Optional[str]]:
    """(polygons mapped to class ids [(cat_id, points in source pixels)], raw category names, error text or None).
    strict=False never raises for unknown_label='error' (the scan reports it instead)."""
    if rec.label_path is None:
        return [], [], None
    try:
        polys, _ = load_label(rec.label_path)
    except Exception as e:                                  # noqa: BLE001 - reported per file
        return [], [], f"{rec.label_path.name}: {e}"
    classes = ds.class_list
    out, names = [], []
    for p in polys:
        names.append(p.category)
        if strict:
            cat = map_category(p.category, classes, ds.binary_mode, ds.unknown_label)
        else:
            policy = "first_class" if ds.unknown_label == "error" else ds.unknown_label
            cat = map_category(p.category, classes, ds.binary_mode, policy)
        if cat is not None:
            out.append((cat, p.points))
    return out, names, None


def decide(rec: Record, n_polys: int, error: Optional[str], ds: DatasetSettings) -> str:
    """What the image is trained as (see the table in the module docstring)."""
    if error:
        return SKIP_LABEL_ERROR
    if n_polys:
        if rec.role == "good":
            return {"use_label": USE_DEFECT, "ignore_label": USE_GOOD}.get(ds.good_with_label, SKIP_GOOD_WITH_MASK)
        return USE_DEFECT
    return SKIP_BAD_NO_MASK if rec.role == "defect" else USE_GOOD


def _shared_labels(records: list[Record]) -> dict[Path, list[Record]]:
    """Label files that more than one image would use (same name in two folders sharing one mask folder)."""
    users: dict[Path, list[Record]] = defaultdict(list)
    for r in records:
        if r.label_path is not None:
            users[r.label_path].append(r)
    return {p: rs for p, rs in users.items() if len(rs) > 1}


# ── Scan ───────────────────────────────────────────────────────────────────────────────────────────

def scan_sources(ds: DatasetSettings, cb: Optional[Callbacks] = None) -> dict:
    """Counts and warnings only - nothing is written. Includes the record list (with .status) for the image browser."""
    from PIL import Image

    cb = cb or Callbacks()
    sources = all_sources(ds)
    records, infos, dups = collect_records(ds)
    classes = ds.class_list
    by_name: Counter = Counter()
    unknown: Counter = Counter()
    warnings: list[str] = []
    per_source = {i["name"]: {"labelled": 0, "unlabelled": 0, "polygons": 0, "sizes": Counter(),
                              "label_size_mismatch": 0, "empty_labels": 0, "as_defect": 0, "as_good": 0,
                              "skipped": Counter(), "skipped_examples": defaultdict(list)} for i in infos}

    for n, rec in enumerate(records):
        st = per_source[rec.source]
        if n % 100 == 0:
            cb.progress("scan", n, len(records), rec.source)
        try:
            with Image.open(rec.img_path) as im:
                size = im.size
        except Exception:
            size = None
            warnings.append(f"cannot read image: {rec.img_path}")
        if size:
            st["sizes"][size] += 1
        polys, names, err = read_polygons(rec, ds, strict=False)
        if err:
            warnings.append(f"cannot read label {err}")
        rec.status = decide(rec, len(polys), err, ds)
        if rec.status == USE_DEFECT:
            st["as_defect"] += 1
        elif rec.status == USE_GOOD:
            st["as_good"] += 1
        else:
            st["skipped"][rec.status] += 1
            if len(st["skipped_examples"][rec.status]) < 3:
                st["skipped_examples"][rec.status].append(rec.img_path.name)
        if rec.label_path is None or err:
            st["unlabelled"] += 1
            continue
        if not names:
            st["empty_labels"] += 1
            st["unlabelled"] += 1
            continue
        st["labelled"] += 1
        st["polygons"] += len(names)
        for c in names:
            by_name[c.lower()] += 1
            if not ds.binary_mode and c.lower() not in [x.lower() for x in classes]:
                unknown[c.lower()] += 1
        try:
            head = load_label(rec.label_path)[1]
            if size and head["image_width"] and (head["image_width"], head["image_height"]) != size:
                st["label_size_mismatch"] += 1
        except Exception:
            pass
    cb.progress("scan", len(records), len(records), "done")

    # label files that no image of the included folders uses. A label of an image skipped as a duplicate name is not
    # unused - its image is simply taken from an earlier source. Counted once per label folder (se_data folders share one).
    # A label folder shared by several sources (e.g. the flat labeller folder) counts as used by any of them.
    stems_by_dir: dict[str, set] = defaultdict(set)
    for r in records:
        for d in sources[r.source_index].label_dirs():
            stems_by_dir[str(d)].add(r.stem)
    for src, info in zip(sources, infos):
        for d in src.label_dirs():
            stems_by_dir[str(d)].update(info["dup_stems"])
    checked: set[str] = set()
    for src, info in zip(sources, infos):
        for d in src.label_dirs():
            key = str(d)
            if not (src.include and info["folder_exists"] and d.is_dir()) or key in checked:
                continue
            checked.add(key)
            unused = sorted(f for f in os.listdir(key)
                            if f.endswith("_mask.json") and f[:-len("_mask.json")] not in stems_by_dir[key])
            if unused:
                warnings.append(f"{len(unused)} label files in {key} match no image of the included folders "
                                f"(image missing, or in a CAM / date / source not included), e.g. {', '.join(unused[:3])}")

    sources_out = []
    for src, info in zip(sources, infos):
        st = per_source[info["name"]]
        row = {**{k: v for k, v in info.items() if k != "dup_stems"},
               **{k: v for k, v in st.items() if k not in ("sizes", "skipped", "skipped_examples")},
               "sizes": {f"{w}x{h}": n for (w, h), n in st["sizes"].most_common()},
               "skipped": dict(st["skipped"]), "skipped_total": sum(st["skipped"].values())}
        sources_out.append(row)
        if not src.include:
            continue
        nm = info["name"]
        if not info["folder_exists"]:
            warnings.append(f"[{nm}] image folder not found: {src.image_dir}")
            continue
        for d in src.label_dirs():
            if not d.is_dir():
                warnings.append(f"[{nm}] label folder not found: {d}")
        ex = st["skipped_examples"]
        if st["skipped"][SKIP_BAD_NO_MASK]:
            warnings.append(f"[{nm}] bad folder: {st['skipped'][SKIP_BAD_NO_MASK]} of {info['images']} images have no mask "
                            + (f"({st['empty_labels']} of them a mask file without polygons) " if st["empty_labels"] else "")
                            + f"- SKIPPED (not used as good). Label them to use them. e.g. {', '.join(ex[SKIP_BAD_NO_MASK])}")
        if src.role == "good" and st["labelled"]:
            what = {"skip": "SKIPPED", "use_label": "trained as DEFECT (setting)",
                    "ignore_label": "trained as GOOD, mask ignored (setting)"}.get(ds.good_with_label, "")
            files = ex[SKIP_GOOD_WITH_MASK] or []
            warnings.append(f"[{nm}] good folder but {st['labelled']} images have a mask - {what}"
                            + (f": {', '.join(files)}" if files else "") + ". Move the image to bad, or delete the mask.")
        if src.role == "mixed" and st["unlabelled"]:
            warnings.append(f"[{nm}] mixed folder: {st['unlabelled']} images without a mask are trained as GOOD - "
                            "make sure none of them is defective")
        if st["label_size_mismatch"]:
            warnings.append(f"[{nm}] {st['label_size_mismatch']} label files were drawn on a different image "
                            "size than the image on disk - their polygons would be mis-scaled")
        if src.handling == "stretch" and len(st["sizes"]) > 1:
            warnings.append(f"[{nm}] mixed image sizes ({', '.join(f'{w}x{h}' for (w, h) in st['sizes'])}) "
                            "with 'stretch' - differing proportions get distorted differently")
    for p, rs in list(_shared_labels(records).items())[:5]:
        warnings.append(f"label {p.name} would be used by {len(rs)} images ({', '.join(r.source for r in rs)}) - "
                        "same file name in two folders sharing one mask folder; check it belongs to all of them")
    if dups:
        warnings.append(f"{len(dups)} images skipped because a file with the same name was already taken from an earlier "
                        f"source (e.g. '{dups[0][0]}': kept from '{dups[0][1]}', skipped in '{dups[0][2]}')")
    if unknown:
        warnings.append("label names not in the class list: " +
                        ", ".join(f"{k} ({n})" for k, n in unknown.most_common()) +
                        f" -> policy: {ds.unknown_label}")

    used = [r for r in records if r.status in (USE_DEFECT, USE_GOOD)]
    return {
        "sources": sources_out, "records": records, "duplicates": dups,
        "totals": {"images": len(records), "labelled": sum(s["labelled"] for s in sources_out),
                   "polygons": sum(s["polygons"] for s in sources_out),
                   "used": len(used), "as_defect": sum(r.status == USE_DEFECT for r in used),
                   "as_good": sum(r.status == USE_GOOD for r in used), "skipped": len(records) - len(used)},
        "labels_by_name": dict(by_name), "unknown_labels": dict(unknown), "warnings": warnings,
    }


# ── Build ──────────────────────────────────────────────────────────────────────────────────────────

def _file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def build_dataset(ds: DatasetSettings, out_dir: Path, cb: Optional[Callbacks] = None, workers: int = 8) -> dict:
    """Write images/{train,val}/*.png, annotations/{train,val}.json, manifest.json, build_info.json into out_dir."""
    cb = cb or Callbacks()
    out_dir = Path(out_dir)
    ow, oh = ds.out_width, ds.out_height
    classes = ds.class_list
    if not ds.binary_mode and not classes:
        raise ValueError("the class list is empty")

    records, _, dups = collect_records(ds)
    if not records:
        raise ValueError("no images found in the included sources")

    # decide what every image is used as BEFORE the split, so skipped images never take a train / val slot
    used: list[tuple[Record, list]] = []
    skipped: list[dict] = []
    errors: list[str] = []
    for rec in records:
        polys, _, err = read_polygons(rec, ds, strict=True)
        if err:
            errors.append(err)
        rec.status = decide(rec, len(polys), err, ds)
        if rec.status in SKIP_REASONS:
            skipped.append({"image": str(rec.img_path), "source": rec.source, "reason": rec.status})
        else:
            used.append((rec, polys if rec.status == USE_DEFECT else []))
    skip_counts = Counter(s["reason"] for s in skipped)
    cb.log(f"Collected {len(records)} images ({len(dups)} duplicate names skipped): {len(used)} used, "
           f"{len(skipped)} skipped" + (" (" + ", ".join(f"{k} {v}" for k, v in skip_counts.items()) + ")" if skipped else ""))
    if not used:
        raise ValueError("every image was skipped - nothing to train on (see the scan)")
    for p, rs in _shared_labels([r for r, _ in used]).items():
        cb.log(f"WARNING: label {p.name} is used by {len(rs)} images: {', '.join(r.source for r in rs)}")

    if out_dir.exists() and any(out_dir.iterdir()):
        if not (out_dir / MARKER).exists():
            raise ValueError(f"'{out_dir}' is not empty and was not created by this tool - choose another dataset name")
        if not ds.clean_output:
            raise ValueError(f"'{out_dir}' already holds a dataset - enable 'Replace an existing build' or pick another name")
        for sub in ("images", "annotations"):
            shutil.rmtree(out_dir / sub, ignore_errors=True)
        for f in (MARKER, "build_info.json"):
            (out_dir / f).unlink(missing_ok=True)

    random.seed(ds.seed)
    random.shuffle(used)
    splits = _assign_splits([r for r, _ in used], ds, cb)
    for split in ("train", "val"):
        (out_dir / "images" / split).mkdir(parents=True, exist_ok=True)
    (out_dir / "annotations").mkdir(parents=True, exist_ok=True)
    # marker first: a build that is stopped or fails half way still leaves a folder this tool may clean next time
    (out_dir / MARKER).write_text("[]", encoding="utf-8")

    if ds.binary_mode:
        categories = [{"id": 1, "name": "defect", "supercategory": "defect"}]
    else:
        categories = [{"id": i + 1, "name": n, "supercategory": "defect"} for i, n in enumerate(classes)]
    split_data = {s: {"images": [], "annotations": [], "categories": categories} for s in ("train", "val")}

    def process(idx_item):
        idx, (rec, _) = idx_item
        split = splits[idx]
        img = cv2.imread(str(rec.img_path), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(f"cannot read image: {rec.img_path}")
        h0, w0 = img.shape[:2]
        resized, tf = fit_image(img, ow, oh, rec.handling)
        cv2.imwrite(str(out_dir / "images" / split / (rec.out_stem + ".png")), resized)
        return split, w0, h0, resized.shape[1], resized.shape[0], tf

    ann_id = 1
    stats = {"train": 0, "val": 0, "labelled": 0, "unlabelled": 0}
    per_class: Counter = Counter()
    per_source: dict[str, Counter] = {}
    manifest: list[dict] = []
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for idx, ((rec, polys), res) in enumerate(zip(used, pool.map(process, enumerate(used)))):
            if cb.should_stop():
                raise Cancelled()
            split, w0, h0, w, h, tf = res
            if idx % 25 == 0:
                cb.progress("build", idx, len(used), rec.stem)
            img_idx = idx + 1
            stats[split] += 1
            fname = rec.out_stem + ".png"
            split_data[split]["images"].append({"id": img_idx, "file_name": fname, "width": w, "height": h})
            n_ann = 0
            for cat_id, points in polys:
                scaled = scale_points(points, tf)
                split_data[split]["annotations"].append({
                    "id": ann_id, "image_id": img_idx, "category_id": cat_id,
                    "segmentation": [polygon_to_coco_segmentation(scaled)],
                    "bbox": polygon_to_bbox(scaled), "area": polygon_area(scaled), "iscrowd": 0})
                ann_id += 1
                n_ann += 1
                per_class[categories[cat_id - 1]["name"]] += 1
            stats["labelled" if n_ann else "unlabelled"] += 1
            sc = per_source.setdefault(rec.source, Counter())
            sc[split] += 1
            sc["labelled" if n_ann else "unlabelled"] += 1
            manifest.append({"file": fname, "split": split, "source": rec.source, "handling": rec.handling,
                             "role": rec.role, "used_as": rec.status,
                             "orig_path": str(rec.img_path), "orig_size": [w0, h0], "labelled": bool(n_ann),
                             "label_file": str(rec.label_path) if rec.label_path else None})
    for s in skipped:
        per_source.setdefault(s["source"], Counter())["skipped"] += 1

    for split in ("train", "val"):
        with open(out_dir / "annotations" / f"{split}.json", "w") as f:
            json.dump(split_data[split], f, indent=2)

    info = {
        "built_at": time.strftime("%Y-%m-%d %H:%M:%S"), "seconds": round(time.time() - t0, 1),
        "train_images": stats["train"], "val_images": stats["val"],
        "labelled_images": stats["labelled"], "unlabelled_images": stats["unlabelled"],
        "annotations": ann_id - 1, "polygons_per_class": dict(per_class),
        "per_source": {k: dict(v) for k, v in per_source.items()}, "duplicates_skipped": len(dups),
        "skipped_images": len(skipped), "skipped_by_reason": dict(skip_counts), "skipped_files": skipped,
        "errors": errors, "out_size": [ow, oh], "classes": [c["name"] for c in categories],
        "sha": {s: _file_sha(out_dir / "annotations" / f"{s}.json") for s in ("train", "val")},
        "dataset_settings": json.loads(json.dumps(_ds_to_dict(ds))),
    }
    (out_dir / "build_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    (out_dir / MARKER).write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    cb.progress("build", len(used), len(used), "done")
    cb.log(f"Dataset ready at {out_dir}: train {stats['train']}, val {stats['val']}, labelled (defect) "
           f"{stats['labelled']}, good {stats['unlabelled']}, annotations {ann_id - 1}, skipped {len(skipped)}")
    return info


def _assign_splits(records: list[Record], ds: DatasetSettings, cb: Callbacks) -> list[str]:
    """'train' / 'val' per (already shuffled) record: the first max(1, int(n * val_fraction)) are validation - or, with
    keep_split_from, an image of that earlier build keeps its split and only the new images are split that way."""
    if not ds.keep_split_from.strip():
        n_val = max(1, int(len(records) * ds.val_fraction))
        return ["val" if i < n_val else "train" for i in range(len(records))]
    man = Path(ds.keep_split_from) / MARKER
    if not man.exists():
        raise ValueError(f"'Keep the split of': no {MARKER} in {ds.keep_split_from}")
    old = {str(Path(m["orig_path"])).lower(): m["split"] for m in json.loads(man.read_text(encoding="utf-8"))}
    new = [i for i, r in enumerate(records) if str(r.img_path).lower() not in old]
    new_val = set(new[:int(len(new) * ds.val_fraction)])
    splits = [old.get(str(r.img_path).lower()) or ("val" if i in new_val else "train") for i, r in enumerate(records)]
    kept = len(records) - len(new)
    cb.log(f"Split: {kept} images keep their split from {ds.keep_split_from} "
           f"({sum(s == 'val' for i, s in enumerate(splits) if i not in new)} val), {len(new)} new images: "
           f"{len(new_val)} val, {len(new) - len(new_val)} train; {len(old) - kept} images of that build are not used now")
    return splits


def _ds_to_dict(ds: DatasetSettings) -> dict:
    from dataclasses import asdict
    d = asdict(ds)
    if ds.data_config.strip():                     # record the expanded folders too, so the build is reproducible
        try:
            from data_config import load_data_config
            d["data_config_content"] = load_data_config(ds.data_config)
        except ValueError:
            pass
    return d


def load_dataset_info(dataset_dir: Path) -> Optional[dict]:
    """build_info.json if present, otherwise counts taken straight from the annotation files (e.g. the original dataset)."""
    d = Path(dataset_dir)
    p = d / "build_info.json"
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            pass
    ann = d / "annotations"
    if not (ann / "train.json").exists():
        return None
    try:
        tr, va = (json.loads((ann / f"{s}.json").read_text()) for s in ("train", "val"))
    except Exception:
        return None
    return {"train_images": len(tr["images"]), "val_images": len(va["images"]),
            "classes": [c["name"] for c in tr["categories"]], "annotations": len(tr["annotations"]) + len(va["annotations"])}


def load_manifest(dataset_dir: Path) -> dict[str, dict]:
    """file name -> manifest entry (source, split, ...). Empty when the dataset was not built by this tool."""
    p = Path(dataset_dir) / MARKER
    if not p.exists():
        return {}
    try:
        return {m["file"]: m for m in json.loads(p.read_text(encoding="utf-8"))}
    except Exception:
        return {}
