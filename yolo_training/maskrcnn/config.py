"""
Configuration for Mask R-CNN defect detection.

Reads images from  yolo_training/data/images/  and JSON polygon masks from
yolo_training/data/label/.  Uses 4x4 binning (2048x1536 -> 512x384).
"""

from pathlib import Path
from dataclasses import dataclass

SCRIPT_DIR = Path(__file__).resolve().parent          # yolo_training/maskrcnn
YOLO_TRAINING_DIR = SCRIPT_DIR.parent                 # yolo_training
PROJECT_ROOT = YOLO_TRAINING_DIR.parent               # standard elastomers
RAW_IMAGES_DIR = YOLO_TRAINING_DIR / "data" / "images"
RAW_LABELS_DIR = YOLO_TRAINING_DIR / "data" / "label"
BINNED_DIR = PROJECT_ROOT / "binned"                  # 720x720 cropped data
DATASET_DIR = SCRIPT_DIR / "dataset"                  # prepared COCO dataset

# Target output resolution
DST_W, DST_H = 512, 384

# Original data source resolution & binning
SRC_W, SRC_H = 2048, 1536
BIN_FACTOR = 4  # 2048/512 = 4

# Binned data folders
BINNED_GOOD_FOLDERS = ["good", "model1good"]
BINNED_DEFECT_FOLDERS = ["model1defect", "model1defect2", "model1defect3",
                         "notok", "notok2", "notok3"]

# Category mapping (alphabetical, 1-indexed for COCO; 0 = background)
DEFECT_CATEGORIES = {
    "cut": 1,
    "deformation": 2,
    "hole": 3,
    "tear": 4,
}
CATEGORY_NAMES = {v: k for k, v in DEFECT_CATEGORIES.items()}
NUM_CLASSES = len(DEFECT_CATEGORIES) + 1  # +1 for background


@dataclass
class TrainingConfig:
    # Data
    val_ratio: float = 0.10
    binary_mode: bool = False      # False = multi-class (cut/deform/hole/tear)

    # Training
    batch_size: int = 4
    num_workers: int = 4
    num_epochs: int = 100
    learning_rate: float = 0.005
    momentum: float = 0.9
    weight_decay: float = 0.0005
    lr_step_size: int = 15
    lr_gamma: float = 0.1

    # Backbone
    pretrained: bool = True
    trainable_backbone_layers: int = 3

    # Augmentation
    horizontal_flip_prob: float = 0.5
    vertical_flip_prob: float = 0.5
    rotation_degrees: int = 180
    brightness_jitter: float = 0.2
    contrast_jitter: float = 0.2

    # Inference
    score_threshold: float = 0.5
    nms_threshold: float = 0.3
    mask_threshold: float = 0.5

    # Early stopping
    patience: int = 10

    # Misc
    seed: int = 42
    device: str = "cuda"
    mixed_precision: bool = True


TRAINING_CONFIG = TrainingConfig()


def effective_num_classes(cfg: TrainingConfig = TRAINING_CONFIG) -> int:
    return 2 if cfg.binary_mode else NUM_CLASSES
