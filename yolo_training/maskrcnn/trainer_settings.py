"""
Settings for the Mask R-CNN trainer (GUI + headless).

ONE dataclass tree is the single source of truth: the GUI builds its forms from it (every field carries a
label / tooltip / limits in its metadata), it is saved as JSON next to every run, and the pipeline only reads it.
Defaults reproduce the model that is currently deployed in RoboViz (see MASKRCNN_TRAINER_GUI_PLAN.md, section 3).

Missing keys fall back to defaults and unknown keys are ignored, so older settings files keep loading.
"""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass, field, fields, is_dataclass, asdict
from pathlib import Path
from typing import Any, get_type_hints

SCRIPT_DIR = Path(__file__).resolve().parent            # yolo_training/maskrcnn
YOLO_TRAINING_DIR = SCRIPT_DIR.parent                   # yolo_training
PROJECT_ROOT = YOLO_TRAINING_DIR.parent                 # standard elastomers
DATASETS_ROOT = SCRIPT_DIR / "dataset" / "gui_datasets"
RUNS_ROOT = SCRIPT_DIR / "dataset" / "runs_gui"
SETTINGS_FILE = SCRIPT_DIR / "trainer_settings.json"
PROFILES_DIR = SCRIPT_DIR / "trainer_profiles"
LABELER_SCRIPT = PROJECT_ROOT / "image_segmentation_labeler_gui.py"
ROBOVIZ_ASSETS = Path(r"F:\lohith\standard_elastromers\inspection-feature-hardware-trigger\RoboViz\Assets")

DATA_CONFIG_FILE = SCRIPT_DIR / "data_config.json"     # G:\se_data style sources (see data_config.py)

SETTINGS_VERSION = 2


def M(label: str, tip: str = "", **kw) -> dict:
    """Field metadata used by the GUI form builder: label, tooltip, min/max/step/dec, choices, kind, special."""
    return {"label": label, "tip": tip, **kw}


# ── Data sources ────────────────────────────────────────────────────────────────

@dataclass
class SourceEntry:
    """One folder of images (+ optional folder of <stem>_mask.json polygon labels).

    role decides what an image WITHOUT a label means:
      good   - a good (negative) example. An image that does have a label is handled by DatasetSettings.good_with_label.
      defect - a bad folder: an unlabelled image is SKIPPED (never trained as good - its defect simply was not drawn).
      mixed  - the folder holds both: an unlabelled image is trained as good.
    prefix is put in front of the output file name (and the duplicate check) so folders whose files share names - e.g.
    the same time stamp on two dates or in two models - do not collide. Labels are still looked up by the bare name.
    label_dir may list several folders separated by ';' - the first one holding <stem>_mask.json is used."""
    name: str = ""
    image_dir: str = ""
    label_dir: str = ""
    handling: str = "stretch"      # stretch | letterbox
    role: str = "mixed"            # good | defect | mixed
    include: bool = True
    prefix: str = ""

    def label_dirs(self) -> list[Path]:
        return split_label_dirs(self.label_dir)


def split_label_dirs(label_dir: str) -> list[Path]:
    """'a;b' -> [Path(a), Path(b)] (empty parts dropped)."""
    return [Path(p.strip()) for p in (label_dir or "").split(";") if p.strip()]


HANDLING_CHOICES = [
    ("stretch", "Stretch to model size (as the current model was trained)"),
    ("letterbox", "Letterbox - keep proportions, black bars (like RoboViz feeds top views)"),
]
ROLE_CHOICES = [("good", "Good"), ("defect", "Defect"), ("mixed", "Mixed")]


def default_sources() -> list[SourceEntry]:
    """The nine folders the currently deployed model was trained on, in the order that determines the split."""
    data = YOLO_TRAINING_DIR / "data"
    binned = PROJECT_ROOT / "binned"
    out = [SourceEntry("side views (yolo_training/data)", str(data / "images"), str(data / "label"), "stretch", "mixed")]
    for n in ("good", "model1good"):
        out.append(SourceEntry(f"binned/{n}", str(binned / n), "", "stretch", "good"))
    for n in ("model1defect", "model1defect2", "model1defect3", "notok", "notok2", "notok3"):
        out.append(SourceEntry(f"binned/{n}", str(binned / n), str(binned / "masks" / n), "stretch", "defect"))
    return out


@dataclass
class DatasetSettings:
    dataset_name: str = field(default="current_model", metadata=M(
        "Dataset name", f"Folder name under {DATASETS_ROOT}. Several datasets can exist side by side."))
    sources: list[SourceEntry] = field(default_factory=default_sources, metadata={"hidden": True})
    data_config: str = field(default="", metadata=M(
        "Data config (se_data)", "Optional JSON file that adds the <root>/<model>/good|bad/<CAM>/<date> folders you pick "
        "(see data_config.json / data_config.py). Its folders are read AFTER the table above. Blank = table only.",
        kind="file", filter="JSON (*.json)"))
    good_with_label: str = field(default="skip", metadata=M(
        "Image in a Good folder that has a mask", "A mask on an image filed as good is a contradiction: either the image "
        "is misfiled or the mask is wrong. Skipped by default and listed in the scan so you can fix the files.",
        choices=[("skip", "Skip the image (listed in the scan)"), ("use_label", "Trust the mask - train it as a defect"),
                 ("ignore_label", "Trust the folder - train it as good")]))
    out_width: int = field(default=512, metadata=M(
        "Model input width", "Images are resized to this size when the dataset is built. RoboViz feeds 512 x 384.",
        min=64, max=4096, step=32))
    out_height: int = field(default=384, metadata=M("Model input height", "See width.", min=64, max=4096, step=32))
    val_fraction: float = field(default=0.10, metadata=M(
        "Validation share", "Share of images held out for validation (at least one image).", min=0.01, max=0.5, step=0.01, dec=2))
    seed: int = field(default=42, metadata=M(
        "Split seed", "Same sources + same seed = same train/validation split.", min=0, max=2**31 - 1))
    keep_split_from: str = field(default="", metadata=M(
        "Keep the split of", "Folder of an earlier build (the one the deployed model was trained on). Images that were "
        "in it keep their train / validation split, only new images are shuffled (seed) and split (share above) - so "
        "the new validation set holds no image the earlier model was trained on and the two can be compared. "
        "Blank = shuffle everything.", kind="dir"))
    classes: str = field(default="cut,deformation,hole,tear", metadata=M(
        "Defect classes", "Comma separated; the order sets the class numbers (1, 2, ...). Label names are matched ignoring case."))
    binary_mode: bool = field(default=False, metadata=M(
        "Single 'defect' class", "Merge all defect classes into one. RoboViz ignores the class today, only 'any defect'."))
    unknown_label: str = field(default="first_class", metadata=M(
        "Label name not in the class list", "What to do with polygons whose category is not listed above "
        "(e.g. foreign_object, or the legacy 'defect'). The current model mapped them to class 1.",
        choices=[("first_class", "Use the first class (as today)"), ("skip_polygon", "Ignore the polygon"),
                 ("error", "Stop with an error")]))
    clean_output: bool = field(default=True, metadata=M(
        "Replace an existing build", "Rebuild into the dataset folder (only folders created by this tool are ever cleaned)."))

    @property
    def class_list(self) -> list[str]:
        return [c.strip() for c in self.classes.split(",") if c.strip()]

    @property
    def num_classes(self) -> int:
        """Including background."""
        return 2 if self.binary_mode else len(self.class_list) + 1

    @property
    def dataset_dir(self) -> Path:
        return DATASETS_ROOT / self.dataset_name


# ── Model ───────────────────────────────────────────────────────────────────────

ARCH_CHOICES = [
    ("maskrcnn_resnet50_fpn", "Mask R-CNN ResNet-50 FPN (current model)"),
    ("maskrcnn_resnet50_fpn_v2", "Mask R-CNN ResNet-50 FPN v2 (experimental - slower, untested in RoboViz)"),
]
INIT_CHOICES = [
    ("coco", "Fresh start - COCO pretrained weights (default)"),
    ("imagenet", "Fresh start - ImageNet backbone only, random detection heads"),
    ("checkpoint", "Fine-tune from a checkpoint (.pth below)"),
]


@dataclass
class ModelSettings:
    arch: str = field(default="maskrcnn_resnet50_fpn", metadata=M("Architecture", choices=ARCH_CHOICES))
    init_mode: str = field(default="coco", metadata=M(
        "Start weights", "Fresh start (default): torchvision's public COCO weights - none of your own checkpoints is loaded. "
        "ImageNet: only the backbone is pretrained, the detection heads start random. Checkpoint: fine-tune from the .pth "
        "below. (Resume is separate: it always continues the chosen run's latest.pth.)",
        choices=INIT_CHOICES))
    init_from: str = field(default="", metadata=M(
        "  checkpoint to fine-tune from", "Only used when 'Start weights' is 'Fine-tune from a checkpoint'.",
        kind="file", filter="PyTorch checkpoint (*.pth *.pt)"))
    trainable_backbone_layers: int = field(default=3, metadata=M(
        "Trainable backbone layers", "How many ResNet stages are fine-tuned (0-5). Used with the COCO and ImageNet starts.", min=0, max=5))
    min_size: int = field(default=800, metadata=M(
        "Internal resize: short side", "The network rescales every image so its short side is this many pixels (torchvision "
        "default 800, so a 512 x 384 image is upscaled ~2x inside the model). Smaller = much faster, but a DIFFERENT model that "
        "needs full re-validation.", min=128, max=2000, step=32))
    max_size: int = field(default=1333, metadata=M("Internal resize: long side limit", "See above.", min=128, max=4000, step=32))
    box_score_thresh: float = field(default=0.05, metadata=M(
        "Box score floor", "Detections below this are dropped inside the model (torchvision default 0.05). "
        "RoboViz applies its own 0.5 on top.", min=0.0, max=1.0, step=0.01, dec=2))
    box_nms_thresh: float = field(default=0.5, metadata=M(
        "Box NMS IoU", "Overlap above which duplicate detections are merged. Baked into the exported ONNX.",
        min=0.05, max=1.0, step=0.05, dec=2))
    box_detections_per_img: int = field(default=100, metadata=M("Max detections per image", min=1, max=1000))


# ── Training ────────────────────────────────────────────────────────────────────

@dataclass
class TrainSettings:
    run_name: str = field(default="maskrcnn", metadata=M("Run name", "Used in the run folder name."))
    dataset_dir: str = field(default="", metadata=M(
        "Dataset folder (blank = the Dataset tab's)", kind="dir"))
    epochs: int = field(default=100, metadata=M("Epochs", "Upper limit; early stopping usually ends sooner.", min=1, max=1000))
    batch_size: int = field(default=4, metadata=M("Batch size", min=1, max=64))
    num_workers: int = field(default=4, metadata=M("Data-loader workers", "0 = load in the main process.", min=0, max=32))
    learning_rate: float = field(default=0.005, metadata=M("Learning rate", min=1e-5, max=1.0, step=0.001, dec=5))
    momentum: float = field(default=0.9, metadata=M("Momentum", min=0.0, max=0.999, step=0.01, dec=3))
    weight_decay: float = field(default=0.0005, metadata=M("Weight decay", min=0.0, max=0.1, step=0.0001, dec=5))
    lr_step_size: int = field(default=15, metadata=M("LR step (epochs)", "Learning rate is multiplied by gamma every this many epochs.", min=1, max=1000))
    lr_gamma: float = field(default=0.1, metadata=M("LR gamma", min=0.01, max=1.0, step=0.05, dec=2))
    amp: bool = field(default=True, metadata=M("Mixed precision (AMP)", "Faster and lighter on the GPU."))
    patience: int = field(default=10, metadata=M("Early-stopping patience", "Stop after this many epochs without improvement.", min=1, max=1000))
    best_by: str = field(default="val_loss", metadata=M(
        "Pick best model by", "val_loss = lowest validation loss (as today). f1 = best image-level F1, ties by loss.",
        choices=[("val_loss", "Validation loss (as today)"), ("f1", "Image-level F1")]))
    device: str = field(default="auto", metadata=M(
        "Device", choices=[("auto", "Auto (GPU if available)"), ("cuda", "GPU (CUDA)"), ("cpu", "CPU")]))
    train_seed: int = field(default=42, metadata=M("Training seed", min=0, max=2**31 - 1))
    max_train_images: int = field(default=0, metadata=M(
        "Use only first N training images", "Quick smoke tests. 0 = all.", min=0, max=1_000_000, special="All"))
    max_val_images: int = field(default=0, metadata=M("Use only first N validation images", "0 = all.", min=0, max=1_000_000, special="All"))


@dataclass
class AugmentSettings:
    hflip: bool = field(default=True, metadata=M("Horizontal flip"))
    hflip_p: float = field(default=0.5, metadata=M("  probability", min=0.0, max=1.0, step=0.05, dec=2))
    vflip: bool = field(default=True, metadata=M("Vertical flip"))
    vflip_p: float = field(default=0.5, metadata=M("  probability", min=0.0, max=1.0, step=0.05, dec=2))
    rotate: bool = field(default=True, metadata=M("Random rotation"))
    rotate_deg: int = field(default=180, metadata=M("  max angle (+/- degrees)", min=1, max=180))
    brightness: float = field(default=0.2, metadata=M("Brightness jitter", "0 = off", min=0.0, max=1.0, step=0.05, dec=2))
    contrast: float = field(default=0.2, metadata=M("Contrast jitter", "0 = off", min=0.0, max=1.0, step=0.05, dec=2))


# ── Evaluation / export ─────────────────────────────────────────────────────────

@dataclass
class EvalSettings:
    score_threshold: float = field(default=0.5, metadata=M(
        "Score threshold", "A detection counts when its score is at least this. RoboViz uses 0.5.", min=0.0, max=1.0, step=0.05, dec=2))
    mask_threshold: float = field(default=0.5, metadata=M("Mask threshold", "Pixels of a mask above this are 'defect'.", min=0.0, max=1.0, step=0.05, dec=2))
    match_iou: float = field(default=0.3, metadata=M(
        "Match IoU", "A labelled defect counts as found when a predicted mask overlaps it at least this much.", min=0.05, max=1.0, step=0.05, dec=2))
    preprocess: str = field(default="stretch", metadata=M(
        "Raw image preprocessing", "How full camera frames are fitted to the model size when testing a folder.",
        choices=[("stretch", "Stretch (training transform)"),
                 ("letterbox", "Letterbox (keeps proportions)"),
                 ("roboviz", "RoboViz rule: 2048x1536 stretched (= 4x4 bin), other sizes letterboxed"),
                 ("none", "None - images are already model size")]))


@dataclass
class ExportSettings:
    file_name: str = field(default="maskrcnn_defect", metadata=M("ONNX file name", "Without extension."))
    out_dir: str = field(default="", metadata=M("Output folder (blank = <run>/export)", kind="dir"))
    opset: int = field(default=15, metadata=M(
        "ONNX opset", "15 lets ONNX Runtime run RoiAlign on the GPU (RoboViz needs this for speed). 17 = old format.",
        min=11, max=18))
    score_floor: float = field(default=0.3, metadata=M(
        "Exported: drop detections below score",
        "Replaces the training 'Box score floor' (0.05) in the exported file only. RoboViz counts only scores >= 0.5 "
        "and reads at most 5 detections, but the model computes a full-size mask for every detection it returns - "
        "dropping the low ones saves ~20% GPU time with identical verdicts. Never above the evaluation score threshold "
        "(it is capped there). 0.05 = keep everything, as trained.", min=0.0, max=1.0, step=0.05, dec=2))
    max_detections: int = field(default=10, metadata=M(
        "Exported: max detections per image",
        "Replaces 'Max detections per image' (100) in the exported file only. RoboViz reads at most 5.", min=1, max=1000))
    verify: bool = field(default=True, metadata=M("Verify against PyTorch", "Compares detections on sample images after exporting."))
    verify_images: int = field(default=8, metadata=M("  images to compare", min=1, max=100))
    benchmark: bool = field(default=True, metadata=M("Measure ONNX speed", "20 timed runs on the GPU if available."))
    copy_to: str = field(default="", metadata=M(
        "Also copy the .onnx to folder (optional)", "Never overwrites: an existing file gets a numbered name.", kind="dir"))


@dataclass
class TrainerSettings:
    version: int = SETTINGS_VERSION
    dataset: DatasetSettings = field(default_factory=DatasetSettings)
    model: ModelSettings = field(default_factory=ModelSettings)
    train: TrainSettings = field(default_factory=TrainSettings)
    augment: AugmentSettings = field(default_factory=AugmentSettings)
    eval: EvalSettings = field(default_factory=EvalSettings)
    export: ExportSettings = field(default_factory=ExportSettings)
    runs_root: str = str(RUNS_ROOT)
    labeler_script: str = str(LABELER_SCRIPT)

    # ---- persistence -------------------------------------------------------
    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "TrainerSettings":
        # version 1 had model.pretrained (bool) and fine-tuned whenever model.init_from was filled in. Version 2 starts
        # fresh unless model.init_mode == "checkpoint", so an old file with init_from set is NOT silently fine-tuned.
        return _from_dict(cls, data or {})

    def save(self, path: str | Path = SETTINGS_FILE) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path = SETTINGS_FILE) -> "TrainerSettings":
        path = Path(path)
        if not path.exists():
            return cls()
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def copy(self) -> "TrainerSettings":
        return copy.deepcopy(self)

    # ---- derived paths -------------------------------------------------------
    def training_dataset_dir(self) -> Path:
        return Path(self.train.dataset_dir) if self.train.dataset_dir.strip() else self.dataset.dataset_dir


def _from_dict(cls, data: dict):
    hints = get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    for f in fields(cls):
        if f.name not in data:
            continue
        value, tp = data[f.name], hints.get(f.name)
        try:
            if is_dataclass(tp):
                kwargs[f.name] = _from_dict(tp, value)
            elif getattr(tp, "__origin__", None) is list and is_dataclass(tp.__args__[0]):
                kwargs[f.name] = [_from_dict(tp.__args__[0], v) for v in value]
            elif tp is bool:
                kwargs[f.name] = bool(value)
            elif tp in (int, float, str):
                kwargs[f.name] = tp(value)
            else:
                kwargs[f.name] = value
        except (TypeError, ValueError):
            pass  # keep the default for a malformed value
    return cls(**kwargs)
