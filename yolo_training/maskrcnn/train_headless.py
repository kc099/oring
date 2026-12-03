"""
Headless Mask R-CNN trainer - the same pipeline the GUI runs, driven by a settings JSON.

    python train_headless.py --settings trainer_settings.json --steps build,train,export
                             [--run-dir DIR] [--resume latest.pth] [--checkpoint best_model.pth]
                             [--stop-file PATH] [--set train.epochs=50 --set model.trainable_backbone_layers=2 ...]

Steps (run in this order): build  = write the COCO dataset named in the settings
                           train  = train into <runs_root>/<timestamp>_<run_name>/ (or --run-dir)
                           export = checkpoint -> ONNX + model card (default: the run's best_model.pth)

stdout carries ONLY protocol JSON, one object per line (this is what the GUI reads):
    {"event": "run", "run_dir": ...}   {"event": "log", "text": ...}   {"event": "progress", "stage", "done", "total", "text"}
    {"event": "epoch", "metrics": {...}}   {"event": "result", "step": ..., "result": {...}}   {"event": "error", "text": ...}
Everything else (torch warnings, prints) goes to stderr. To stop cleanly create the stop file (default <run-dir>/STOP):
training saves latest.pth and exits with status 3.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import sys
import time
import traceback
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from trainer_common import Callbacks, Cancelled           # noqa: E402
from trainer_settings import TrainerSettings              # noqa: E402


class JsonCallbacks(Callbacks):
    def __init__(self, proto, stop_file: Path, log_file: Path | None):
        self.proto, self.stop_file, self.log_file = proto, stop_file, log_file

    def emit(self, obj: dict) -> None:
        self.proto.write(json.dumps(obj, default=str) + "\n")
        self.proto.flush()

    def log(self, text: str) -> None:
        self.emit({"event": "log", "text": text})
        if self.log_file:
            with open(self.log_file, "a", encoding="utf-8") as f:
                f.write(f"{time.strftime('%H:%M:%S')}  {text}\n")

    def progress(self, stage, done, total, text=""):
        self.emit({"event": "progress", "stage": stage, "done": done, "total": total, "text": text})

    def epoch(self, metrics):
        self.emit({"event": "epoch", "metrics": metrics})

    def should_stop(self) -> bool:
        return self.stop_file.exists()


def apply_overrides(settings: TrainerSettings, items: list[str]) -> None:
    for it in items:
        key, _, raw = it.partition("=")
        parts = key.split(".")
        obj = settings
        for p in parts[:-1]:
            obj = getattr(obj, p)
        cur = getattr(obj, parts[-1])
        val = (raw.lower() in ("1", "true", "yes", "on")) if isinstance(cur, bool) else type(cur)(raw)
        setattr(obj, parts[-1], val)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--settings", default=str(SCRIPT_DIR / "trainer_settings.json"))
    ap.add_argument("--steps", default="build,train")
    ap.add_argument("--run-dir", default="")
    ap.add_argument("--resume", default="")
    ap.add_argument("--checkpoint", default="")
    ap.add_argument("--stop-file", default="")
    ap.add_argument("--set", action="append", default=[], metavar="section.key=value")
    args = ap.parse_args()

    proto, sys.stdout = sys.stdout, sys.stderr          # protocol on the real stdout, everything else to stderr
    settings = TrainerSettings.load(args.settings)
    apply_overrides(settings, args.set)
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]

    run_dir = Path(args.run_dir) if args.run_dir else Path(settings.runs_root) / \
        f"{time.strftime('%Y%m%d_%H%M%S')}_{settings.train.run_name}"
    needs_run = "train" in steps or "export" in steps
    if needs_run:
        run_dir.mkdir(parents=True, exist_ok=True)
    stop_file = Path(args.stop_file) if args.stop_file else run_dir / "STOP"
    stop_file.unlink(missing_ok=True)
    cb = JsonCallbacks(proto, stop_file, run_dir / "train.log" if needs_run else None)
    if needs_run:
        settings.save(run_dir / "settings.json")        # exactly what this run used
        cb.emit({"event": "run", "run_dir": str(run_dir)})

    try:
        checkpoint = args.checkpoint
        if "build" in steps:
            from trainer_data import build_dataset
            cb.emit({"event": "result", "step": "build",
                     "result": build_dataset(settings.dataset, settings.dataset.dataset_dir, cb)})
        if "train" in steps:
            from trainer_train import train_model
            res = train_model(settings, run_dir, cb, resume=args.resume or None)
            cb.emit({"event": "result", "step": "train", "result": res})
            checkpoint = checkpoint or res.get("best_checkpoint") or res.get("latest_checkpoint")
            if res["stopped"]:
                return 3
        if "export" in steps:
            from trainer_eval import export_onnx
            ckpt = checkpoint or str(run_dir / "checkpoints" / "best_model.pth")
            out_dir = Path(settings.export.out_dir) if settings.export.out_dir.strip() else run_dir / "export"
            cb.emit({"event": "result", "step": "export", "result": export_onnx(settings, ckpt, out_dir, cb)})
        return 0
    except Cancelled:
        cb.emit({"event": "log", "text": "Stopped."})
        cb.emit({"event": "result", "step": "stopped", "result": {}})
        return 3
    except Exception as e:                               # noqa: BLE001 - reported to the GUI
        tb = traceback.format_exc()
        sys.stderr.write(tb)
        cb.emit({"event": "error", "text": f"{type(e).__name__}: {e}", "traceback": tb})
        return 1


if __name__ == "__main__":
    multiprocessing.freeze_support()
    sys.exit(main())
