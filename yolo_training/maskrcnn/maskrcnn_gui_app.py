"""
Mask R-CNN Trainer - GUI
========================
Build the dataset, train, test and export the Mask R-CNN defect model used by RoboViz, with every setting editable.
Layout follows the Aptar Pharma trainer (image panes + charts left, controls right); the pipeline underneath is the
Mask R-CNN pipeline of this folder (see MASKRCNN_TRAINER_GUI_PLAN.md).

    conda activate dl
    python maskrcnn_gui_app.py            (or double-click run_trainer_gui.bat)

Training / dataset build / export run in a separate process (train_headless.py); scan and test run in background threads.
"""

from __future__ import annotations

import csv
import sys
import time
from collections import deque
from pathlib import Path

import torch  # noqa: F401  - import BEFORE onnxruntime-gpu (cuDNN DLL load order), see trainer_eval.OnnxPredictor
import cv2
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from trainer_common import (Callbacks, draw_instances, class_color, fit_image, load_label, map_category,   # noqa: E402
                            scale_points)
from trainer_data import collect_records, load_dataset_info, scan_sources                                    # noqa: E402
from trainer_eval import FolderItems, ValSplitItems, evaluate, format_result, load_predictor                 # noqa: E402
from trainer_settings import (PROFILES_DIR, SETTINGS_FILE, TrainerSettings)                                  # noqa: E402
from trainer_widgets import (ImageView, PathEdit, SettingsForm, SourcesTable, TrainCharts, fit_combo, titled)           # noqa: E402
from trainer_workers import HeadlessRunner, Job                                                              # noqa: E402

HEADLESS = str(SCRIPT_DIR / "train_headless.py")


def scrolled(widget: QtWidgets.QWidget) -> QtWidgets.QScrollArea:
    sa = QtWidgets.QScrollArea()
    sa.setWidgetResizable(True)
    sa.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
    sa.setWidget(widget)
    return sa


def group(title: str, inner: QtWidgets.QWidget) -> QtWidgets.QGroupBox:
    g = QtWidgets.QGroupBox(title)
    lay = QtWidgets.QVBoxLayout(g)
    lay.setContentsMargins(6, 6, 6, 6)
    lay.addWidget(inner)
    return g


def note(text: str) -> QtWidgets.QLabel:
    lbl = QtWidgets.QLabel(text)
    lbl.setWordWrap(True)
    lbl.setStyleSheet("color:#888;")
    return lbl


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Mask R-CNN Trainer - O-ring defect model")
        self.settings = TrainerSettings.load(SETTINGS_FILE)
        self.runner = HeadlessRunner(self)
        self.runner.event.connect(self._on_event)
        self.runner.stderr_text.connect(self._on_stderr)
        self.runner.finished.connect(self._on_runner_finished)
        self.job: Job | None = None
        self.run_dir: Path | None = None
        self._stderr_tail: deque = deque(maxlen=30)
        self._pred_cache: dict = {}
        self._epoch_times: list[float] = []
        self._train_epochs = 0
        self._scan = None
        self._browser: list = []
        self._batch: dict | None = None
        self._close_after_stop = False
        self._had_error = False
        self._kind = ""
        self._actions: list[QtWidgets.QAbstractButton] = []
        self._forms: list[SettingsForm] = []
        self._build_ui()
        self._bind_all()
        self._refresh_dataset_status()
        self._status("Ready")

    # ═══════════════════════════════════════════ layout ═══════════════════════════════════════════

    def _build_ui(self) -> None:
        split = QtWidgets.QSplitter(Qt.Orientation.Horizontal)

        # ---- left: images, charts, log ----
        left = QtWidgets.QSplitter(Qt.Orientation.Vertical)
        self.view_in = ImageView("Model input (what the network sees)")
        self.view_out = ImageView("Labels / prediction overlay")
        imgs = QtWidgets.QSplitter(Qt.Orientation.Horizontal)
        imgs.addWidget(titled("Model input", self.view_in))
        imgs.addWidget(titled("Labels / prediction", self.view_out))
        imgs.setChildrenCollapsible(False)
        left.addWidget(imgs)
        self.charts = TrainCharts()
        left.addWidget(self.charts)
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(5000)
        self.log.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont))
        left.addWidget(self.log)
        left.setStretchFactor(0, 4)
        left.setStretchFactor(1, 3)
        left.setStretchFactor(2, 2)
        left.setSizes([420, 290, 200])
        split.addWidget(left)

        # ---- right: profile bar, tabs, progress ----
        right = QtWidgets.QWidget()
        rl = QtWidgets.QVBoxLayout(right)
        rl.setContentsMargins(4, 6, 8, 6)
        rl.addLayout(self._build_profile_bar())
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(scrolled(self._build_dataset_tab()), "Dataset")
        self.tabs.addTab(scrolled(self._build_train_tab()), "Train")
        self.tabs.addTab(scrolled(self._build_test_tab()), "Test")
        self.tabs.addTab(scrolled(self._build_export_tab()), "Export")
        rl.addWidget(self.tabs, 1)

        self.progress = QtWidgets.QProgressBar()
        self.progress.setTextVisible(True)
        self.progress.setValue(0)
        rl.addWidget(self.progress)
        row = QtWidgets.QHBoxLayout()
        self.lbl_prog = QtWidgets.QLabel("")
        self.lbl_prog.setStyleSheet("color:#888;")
        row.addWidget(self.lbl_prog, 1)
        self.btn_stop = QtWidgets.QPushButton("Stop")
        self.btn_stop.setEnabled(False)
        self.btn_stop.setToolTip("Training: saves latest.pth and stops cleanly. Other steps: cancels.")
        self.btn_stop.clicked.connect(self._stop)
        row.addWidget(self.btn_stop)
        rl.addLayout(row)
        self.lbl_best = QtWidgets.QLabel("")
        self.lbl_best.setWordWrap(True)
        rl.addWidget(self.lbl_best)
        self.lbl_status = QtWidgets.QLabel("")
        self.lbl_status.setWordWrap(True)
        rl.addWidget(self.lbl_status)
        right.setMinimumWidth(540)
        split.addWidget(right)
        split.setStretchFactor(0, 6)
        split.setStretchFactor(1, 4)
        split.setCollapsible(0, False)
        split.setCollapsible(1, False)
        self.setCentralWidget(split)
        self.resize(1640, 960)

    def _build_profile_bar(self) -> QtWidgets.QHBoxLayout:
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Settings profile:"))
        self.cmb_profile = fit_combo(QtWidgets.QComboBox())
        self.cmb_profile.setMinimumWidth(180)
        self.cmb_profile.activated.connect(self._profile_selected)
        row.addWidget(self.cmb_profile, 1)
        for text, slot, tip in (("Save as…", self._profile_save, "Save all current settings as a named profile"),
                                ("Reset", self._profile_reset, "Back to the settings that reproduce the current RoboViz model")):
            b = QtWidgets.QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(slot)
            row.addWidget(b)
        self._refresh_profiles()
        return row

    def _build_dataset_tab(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.addWidget(note("Sources are read in order (this table, then the folders of the data config file below); a file "
                           "name already taken from an earlier source is skipped. Without a <name>_mask.json label an image "
                           "is: Good / Mixed role -> trained as GOOD; Defect role (bad folder) -> SKIPPED, never good."))
        self.sources = SourcesTable(self.settings.dataset)
        lay.addWidget(self.sources)
        self.form_dataset = SettingsForm(self.settings.dataset)
        self._forms.append(self.form_dataset)
        lay.addWidget(group("Dataset build settings", self.form_dataset))
        row = QtWidgets.QHBoxLayout()
        self.btn_scan = QtWidgets.QPushButton("Scan sources")
        self.btn_scan.setToolTip("Counts images, labels and problems. Writes nothing.")
        self.btn_scan.clicked.connect(self._scan_sources)
        self.btn_build = QtWidgets.QPushButton("Build dataset")
        self.btn_build.setToolTip("Resize every image, split train / validation, write COCO annotations into the dataset folder.")
        self.btn_build.clicked.connect(self._build_dataset)
        self.btn_label = QtWidgets.QPushButton("Open labeling tool")
        self.btn_label.setToolTip("Starts image_segmentation_labeler_gui.py (unchanged) in its own window.")
        self.btn_label.clicked.connect(self._open_labeler)
        for b in (self.btn_scan, self.btn_build):
            row.addWidget(b)
            self._actions.append(b)
        row.addWidget(self.btn_label)
        lay.addLayout(row)
        self.lbl_ds_status = QtWidgets.QLabel("")
        self.lbl_ds_status.setWordWrap(True)
        lay.addWidget(self.lbl_ds_status)
        self.txt_scan = QtWidgets.QPlainTextEdit()
        self.txt_scan.setReadOnly(True)
        self.txt_scan.setMinimumHeight(150)
        self.txt_scan.setPlaceholderText("Scan results appear here.")
        self.txt_scan.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont))
        lay.addWidget(self.txt_scan)
        brow = QtWidgets.QHBoxLayout()
        brow.addWidget(QtWidgets.QLabel("Browse images:"))
        self.cmb_src = fit_combo(QtWidgets.QComboBox())
        self.cmb_src.currentIndexChanged.connect(self._fill_browser)
        self.cmb_lab = fit_combo(QtWidgets.QComboBox())
        for t in ("all", "with labels", "without labels", "skipped"):
            self.cmb_lab.addItem(t)
        self.cmb_lab.currentIndexChanged.connect(self._fill_browser)
        brow.addWidget(self.cmb_src, 1)
        brow.addWidget(self.cmb_lab)
        lay.addLayout(brow)
        self.list_images = QtWidgets.QListWidget()
        self.list_images.setMinimumHeight(170)
        self.list_images.currentRowChanged.connect(self._browser_show)
        lay.addWidget(self.list_images)
        lay.addStretch()
        return w

    def _build_train_tab(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        self.lbl_train_ds = QtWidgets.QLabel("")
        self.lbl_train_ds.setWordWrap(True)
        lay.addWidget(self.lbl_train_ds)
        self.form_train = SettingsForm(self.settings.train)
        self.form_model = SettingsForm(self.settings.model)
        self.form_aug = SettingsForm(self.settings.augment)
        self._forms += [self.form_train, self.form_model, self.form_aug]
        lay.addWidget(group("Run and training", self.form_train))
        lay.addWidget(group("Model", self.form_model))
        aug = QtWidgets.QWidget()
        al = QtWidgets.QVBoxLayout(aug)
        al.setContentsMargins(0, 0, 0, 0)
        al.addWidget(self.form_aug)
        self.btn_aug = QtWidgets.QPushButton("Preview augmentations")
        self.btn_aug.setToolTip("Shows 8 augmented copies of a random training image with their masks.")
        self.btn_aug.clicked.connect(self._preview_aug)
        al.addWidget(self.btn_aug)
        lay.addWidget(group("Augmentation", aug))
        self.chk_rebuild = QtWidgets.QCheckBox("Rebuild the dataset first (settings from the Dataset tab)")
        self.chk_rebuild.setChecked(True)   # otherwise an older build is trained on after the sources / data config changed
        lay.addWidget(self.chk_rebuild)
        lay.addWidget(QtWidgets.QLabel("Resume from checkpoint (optional):"))
        self.pick_resume = PathEdit("file", "Checkpoint (*.pth)", "e.g. <run>\\checkpoints\\latest.pth")
        lay.addWidget(self.pick_resume)
        row = QtWidgets.QHBoxLayout()
        self.btn_train = QtWidgets.QPushButton("Start training (new run)")
        self.btn_train.setToolTip("Always a new run folder. Weights: Model > 'Start weights' - a fresh start from COCO by "
                                  "default; the checkpoint box above is NOT used (only Resume uses it).")
        self.btn_train.setMinimumHeight(38)
        self.btn_train.clicked.connect(lambda: self._start_training(resume=False))
        self.btn_resume = QtWidgets.QPushButton("Resume")
        self.btn_resume.setMinimumHeight(38)
        self.btn_resume.setToolTip("Continue the run of the checkpoint above (its folder, history and epoch count).")
        self.btn_resume.clicked.connect(lambda: self._start_training(resume=True))
        row.addWidget(self.btn_train, 2)
        row.addWidget(self.btn_resume, 1)
        lay.addLayout(row)
        self._actions += [self.btn_train, self.btn_resume, self.btn_aug]
        lay.addWidget(note("Every training gets its own folder under dataset\\runs_gui\\ (settings, dataset annotations, "
                           "checkpoints, history, log). The checkpoint behind the deployed model is never touched."))
        lay.addStretch()
        return w

    def _build_test_tab(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.addWidget(QtWidgets.QLabel("Model A (.pth checkpoint or .onnx):"))
        self.pick_a = PathEdit("file", "Model (*.pth *.pt *.onnx)")
        lay.addWidget(self.pick_a)
        b1 = QtWidgets.QPushButton("Use newest run's best model")
        b1.clicked.connect(lambda: self._use_latest(self.pick_a))
        lay.addWidget(b1)
        lay.addWidget(QtWidgets.QLabel("Model B to compare (optional):"))
        self.pick_b = PathEdit("file", "Model (*.pth *.pt *.onnx)")
        lay.addWidget(self.pick_b)
        self.form_eval = SettingsForm(self.settings.eval)
        self._forms.append(self.form_eval)
        lay.addWidget(group("Evaluation", self.form_eval))

        one = QtWidgets.QWidget()
        ol = QtWidgets.QVBoxLayout(one)
        ol.setContentsMargins(0, 0, 0, 0)
        self.pick_img = PathEdit("file", "Images (*.bmp *.png *.jpg *.jpeg)")
        ol.addWidget(self.pick_img)
        self.btn_one = QtWidgets.QPushButton("Run on this image")
        self.btn_one.clicked.connect(self._test_single)
        ol.addWidget(self.btn_one)
        lay.addWidget(group("Single image", one))

        batch = QtWidgets.QWidget()
        bl = QtWidgets.QFormLayout(batch)
        bl.setContentsMargins(0, 0, 0, 0)
        self.cmb_src_test = fit_combo(QtWidgets.QComboBox())
        self.cmb_src_test.addItem("Validation split of the dataset", "val")
        self.cmb_src_test.addItem("A folder of images", "folder")
        bl.addRow("Images:", self.cmb_src_test)
        self.pick_folder = PathEdit("dir", placeholder="folder of images (when 'A folder' is chosen)")
        bl.addRow("Folder:", self.pick_folder)
        self.pick_labels = PathEdit("dir", placeholder="optional; else the label folders of the sources are searched")
        bl.addRow("Label folder:", self.pick_labels)
        self.cmb_truth = fit_combo(QtWidgets.QComboBox())
        for val, text in (("labels", "Use label files (no label = good; in a bad source folder = not counted)"),
                          ("all_good", "All images are good"),
                          ("all_defect", "All images are defective"), ("none", "Unknown - just predict")):
            self.cmb_truth.addItem(text, val)
        bl.addRow("Ground truth:", self.cmb_truth)
        self.btn_batch = QtWidgets.QPushButton("Run batch")
        self.btn_batch.clicked.connect(self._test_batch)
        bl.addRow(self.btn_batch)
        lay.addWidget(group("Batch (precision / recall, compare two models)", batch))
        self.txt_result = QtWidgets.QPlainTextEdit()
        self.txt_result.setReadOnly(True)
        self.txt_result.setMinimumHeight(170)
        self.txt_result.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont))
        lay.addWidget(self.txt_result)
        frow = QtWidgets.QHBoxLayout()
        self.cmb_filter = fit_combo(QtWidgets.QComboBox())
        for t in ("All images", "Errors of model A", "A and B differ", "Predicted defect (A)"):
            self.cmb_filter.addItem(t)
        self.cmb_filter.currentIndexChanged.connect(self._fill_table)
        btn_csv = QtWidgets.QPushButton("Export CSV…")
        btn_csv.clicked.connect(self._export_csv)
        frow.addWidget(self.cmb_filter, 1)
        frow.addWidget(btn_csv)
        lay.addLayout(frow)
        self.table = QtWidgets.QTableWidget(0, 0)
        self.table.setMinimumHeight(230)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.currentCellChanged.connect(lambda r, *_: self._table_row(r))
        lay.addWidget(self.table)
        self._actions += [self.btn_one, self.btn_batch]
        lay.addStretch()
        return w

    def _build_export_tab(self) -> QtWidgets.QWidget:
        w = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(w)
        lay.addWidget(QtWidgets.QLabel("Checkpoint to export (.pth):"))
        self.pick_export = PathEdit("file", "Checkpoint (*.pth *.pt)")
        lay.addWidget(self.pick_export)
        b = QtWidgets.QPushButton("Use newest run's best model")
        b.clicked.connect(lambda: self._use_latest(self.pick_export))
        lay.addWidget(b)
        self.form_export = SettingsForm(self.settings.export)
        self._forms.append(self.form_export)
        lay.addWidget(group("ONNX export", self.form_export))
        self.btn_export = QtWidgets.QPushButton("Export ONNX")
        self.btn_export.setMinimumHeight(38)
        self.btn_export.clicked.connect(self._export)
        lay.addWidget(self.btn_export)
        self._actions.append(self.btn_export)
        self.txt_export = QtWidgets.QPlainTextEdit()
        self.txt_export.setReadOnly(True)
        self.txt_export.setMinimumHeight(180)
        self.txt_export.setFont(QtGui.QFontDatabase.systemFont(QtGui.QFontDatabase.SystemFont.FixedFont))
        lay.addWidget(self.txt_export)
        lay.addWidget(note("Deploying to RoboViz stays a manual step: back up the files in RoboViz\\Assets, copy the new .onnx "
                           "over maskrcnn_oring_combined.onnx (the only model file RoboViz loads), then run RoboViz.Bench and "
                           "compare verdicts. The model card (.json) next to the export repeats these notes."))
        lay.addStretch()
        return w

    # ═══════════════════════════════════════════ settings / profiles ═══════════════════════════════════════════

    def _bind_all(self) -> None:
        s = self.settings
        self.sources.ds = s.dataset
        for form, obj in zip(self._forms, (s.dataset, s.train, s.model, s.augment, s.eval, s.export)):
            form.obj = obj
            form.refresh()
        self.sources.refresh()

    def _collect(self) -> TrainerSettings:
        for f in self._forms:
            f.apply()
        self.sources.apply()
        return self.settings

    def _refresh_profiles(self) -> None:
        self.cmb_profile.clear()
        self.cmb_profile.addItem("(last used settings)")
        for p in sorted(PROFILES_DIR.glob("*.json")) if PROFILES_DIR.exists() else []:
            self.cmb_profile.addItem(p.stem, str(p))

    def _profile_selected(self, i: int) -> None:
        path = self.cmb_profile.itemData(i)
        if path:
            self.settings = TrainerSettings.load(path)
            self._bind_all()
            self._refresh_dataset_status()
            self._status(f"Loaded profile '{Path(path).stem}'.")

    def _profile_save(self) -> None:
        name, ok = QtWidgets.QInputDialog.getText(self, "Save profile", "Profile name:")
        name = "".join(c for c in name if c.isalnum() or c in "-_ ").strip()
        if ok and name:
            self._collect().save(PROFILES_DIR / f"{name}.json")
            self._refresh_profiles()
            self.cmb_profile.setCurrentIndex(self.cmb_profile.findText(name))
            self._status(f"Saved profile '{name}'.")

    def _profile_reset(self) -> None:
        if QtWidgets.QMessageBox.question(self, "Reset", "Reset every setting to the values that reproduce the current model?") \
                == QtWidgets.QMessageBox.StandardButton.Yes:
            self.settings = TrainerSettings()
            self._bind_all()
            self._refresh_dataset_status()

    # ═══════════════════════════════════════════ helpers ═══════════════════════════════════════════

    def _log(self, text: str) -> None:
        self.log.appendPlainText(f"{time.strftime('%H:%M:%S')}  {text}")

    def _status(self, text: str, error: bool = False) -> None:
        self.lbl_status.setText(text)
        self.lbl_status.setStyleSheet("color:#c0392b;" if error else "color:#888;")

    def _busy(self, on: bool, text: str = "") -> None:
        for b in self._actions:
            b.setEnabled(not on)
        self.btn_stop.setEnabled(on)
        if on:
            self.progress.setValue(0)
            self.progress.setMaximum(100)
            self._status(text)
        else:
            self.lbl_prog.setText("")

    def _running(self) -> bool:
        return self.runner.is_running() or (self.job is not None and self.job.isRunning())

    def _on_progress(self, stage: str, done: int, total: int, text: str) -> None:
        self.progress.setMaximum(max(total, 1))
        self.progress.setValue(min(done, max(total, 1)))
        self.progress.setFormat(f"{stage}  %v / %m")
        self.lbl_prog.setText(text)

    def _run_job(self, fn, on_done, label: str) -> None:
        if self._running():
            return
        self._busy(True, label)
        self.job = Job(fn, self)
        self.job.cb.logged.connect(self._log)
        self.job.cb.progressed.connect(self._on_progress)
        self.job.done.connect(lambda r: (self._busy(False), self._status("Done."), on_done(r)))   # on_done may set its own status
        self.job.failed.connect(lambda m: (self._busy(False), self._status(m.splitlines()[0], True), self._log(m)))
        self.job.start()

    def _use_latest(self, target: PathEdit) -> None:
        runs = Path(self.settings.runs_root)
        best = sorted(runs.glob("*/checkpoints/best_model.pth"), key=lambda p: p.stat().st_mtime) if runs.exists() else []
        if best:
            target.setText(str(best[-1]))
        else:
            self._status("No training run with a best_model.pth found yet.", True)

    def _stop(self) -> None:
        if self.runner.is_running():
            self.runner.stop()
            self._status("Stopping… the trainer saves latest.pth and exits.")
        elif self.job is not None and self.job.isRunning():
            self.job.cancel()
            self._status("Cancelling…")

    # ═══════════════════════════════════════════ dataset tab ═══════════════════════════════════════════

    def _refresh_dataset_status(self) -> None:
        s = self.settings
        d = s.dataset.dataset_dir
        info = load_dataset_info(d)
        self.lbl_ds_status.setText(
            f"Dataset '{s.dataset.dataset_name}': " + (
                f"built - train {info['train_images']}, validation {info['val_images']}, "
                f"classes {', '.join(info['classes'])}" + (f" ({info['built_at']})" if info.get("built_at") else "")
                if info else "not built yet - press Build dataset.") + f"\n{d}")
        td = s.training_dataset_dir()
        ti = load_dataset_info(td)
        self.lbl_train_ds.setText(f"Training data: {td}\n" + (f"train {ti['train_images']} / validation {ti['val_images']} images, "
                                                              f"classes {', '.join(ti['classes'])}" if ti
                                                              else "NOT BUILT - start training will build it first."))

    def _scan_sources(self) -> None:
        ds = self._collect().dataset
        self.txt_scan.setPlainText("Scanning…")
        self._run_job(lambda cb: scan_sources(ds, cb), self._on_scan_done, "Scanning sources…")

    def _on_scan_done(self, rep: dict) -> None:
        self._scan = rep
        t = rep["totals"]
        lines = [f"{t['images']} images, {t['labelled']} with labels, {t['polygons']} polygons  ->  used {t['used']} "
                 f"({t['as_defect']} as defect, {t['as_good']} as good), skipped {t['skipped']}", ""]
        for s in rep["sources"]:
            if not s["include"]:
                continue
            lines.append(f"{s['name'][:40]:40s} [{s['role']:6s}] {s['images']:5d} images  {s['as_defect']:4d} defect  "
                         f"{s['as_good']:4d} good  {s['skipped_total']:4d} skipped"
                         + (f"  ({s['skipped_duplicates']} duplicates skipped)" if s["skipped_duplicates"] else "")
                         + (f"  sizes {s['sizes']}" if s["sizes"] else ""))
        lines += ["", "label names: " + ", ".join(f"{k} {v}" for k, v in sorted(rep["labels_by_name"].items()))]
        if rep["warnings"]:
            lines += ["", "WARNINGS"] + [f"- {w}" for w in rep["warnings"]]
        self.txt_scan.setPlainText("\n".join(lines))
        self.cmb_src.blockSignals(True)
        self.cmb_src.clear()
        self.cmb_src.addItem("all sources")
        for s in rep["sources"]:
            if s["include"] and s["images"]:
                self.cmb_src.addItem(s["name"])
        self.cmb_src.blockSignals(False)
        self._fill_browser()

    def _fill_browser(self) -> None:
        if not self._scan:
            return
        src, lab = self.cmb_src.currentText(), self.cmb_lab.currentIndex()
        self._browser = [r for r in self._scan["records"]
                         if (src == "all sources" or r.source == src)
                         and (lab == 0 or (lab == 3 and r.status.startswith("skip"))
                              or (lab in (1, 2) and (lab == 1) == (r.label_path is not None)))]
        self.list_images.blockSignals(True)
        self.list_images.clear()
        self.list_images.addItems([f"{r.stem}   [{r.source}]" + ("  *" if r.label_path else "")
                                   + (f"   ({r.status})" if r.status.startswith("skip") else "") for r in self._browser])
        self.list_images.blockSignals(False)

    def _browser_show(self, row: int) -> None:
        if not 0 <= row < len(self._browser):
            return
        ds = self.settings.dataset
        rec = self._browser[row]
        raw = cv2.imread(str(rec.img_path), cv2.IMREAD_COLOR)
        if raw is None:
            self._status(f"cannot read {rec.img_path}", True)
            return
        img, tf = fit_image(raw, ds.out_width, ds.out_height, rec.handling)
        over = img.copy()
        n = 0
        if rec.label_path is not None:
            for p in load_label(rec.label_path)[0]:
                cid = map_category(p.category, ds.class_list, ds.binary_mode, "first_class") or 1
                pts = np.array(scale_points(p.points, tf), dtype=np.int32).reshape(-1, 1, 2)
                col = class_color(cid)
                layer = over.copy()
                cv2.fillPoly(layer, [pts], col)
                over = cv2.addWeighted(layer, 0.35, over, 0.65, 0)
                cv2.polylines(over, [pts], True, col, 1, cv2.LINE_AA)
                cv2.putText(over, p.category, tuple(int(v) for v in pts[0, 0]), cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
                n += 1
        self.view_in.set_image(img)
        self.view_out.set_image(over)
        self._status(f"{rec.stem} - {raw.shape[1]}x{raw.shape[0]} from '{rec.source}', {rec.handling}, {n} label polygons"
                     f" -> {'trained as ' + rec.status if rec.status in ('defect', 'good') else rec.status.upper()}")

    def _build_dataset(self) -> None:
        if self._running():
            return
        s = self._collect()
        d = s.dataset.dataset_dir
        if (d / "annotations").exists() and QtWidgets.QMessageBox.question(
                self, "Rebuild dataset", f"'{s.dataset.dataset_name}' already exists and will be replaced.\n\n{d}") \
                != QtWidgets.QMessageBox.StandardButton.Yes:
            return
        s.save(SETTINGS_FILE)
        self._start_headless("build", ["--settings", str(SETTINGS_FILE), "--steps", "build"],
                             Path(s.runs_root) / "_STOP_build", "Building the dataset…")

    def _open_labeler(self) -> None:
        script = Path(self.settings.labeler_script)
        if not script.exists():
            self._status(f"Labeling tool not found: {script}", True)
            return
        QtCore.QProcess.startDetached(sys.executable, [str(script)], str(script.parent))
        self._status("Labeling tool started (unchanged, separate window).")

    # ═══════════════════════════════════════════ training / headless runs ═══════════════════════════════════════════

    def _start_headless(self, kind: str, args: list[str], stop_file: Path, label: str) -> None:
        self._kind = kind
        self._had_error = False
        self._stderr_tail.clear()
        self._busy(True, label)
        self.runner.start(sys.executable, HEADLESS, args, stop_file)

    def _start_training(self, resume: bool) -> None:
        if self._running():
            return
        s = self._collect()
        ckpt = self.pick_resume.text()
        if resume:
            if not ckpt or not Path(ckpt).exists():
                self._status("Choose the checkpoint to resume from (e.g. a run's checkpoints\\latest.pth).", True)
                return
            run_dir = Path(ckpt).parent.parent
        else:
            run_dir = Path(s.runs_root) / f"{time.strftime('%Y%m%d_%H%M%S')}_{s.train.run_name}"
        override = bool(s.train.dataset_dir.strip())
        built = (s.training_dataset_dir() / "annotations" / "train.json").exists()
        steps = "build,train" if (self.chk_rebuild.isChecked() or not built) and not override and not resume else "train"
        if not built and override:
            self._status(f"The dataset folder has no annotations: {s.training_dataset_dir()}", True)
            return
        s.save(SETTINGS_FILE)
        args = ["--settings", str(SETTINGS_FILE), "--steps", steps, "--run-dir", str(run_dir)]
        if resume:
            args += ["--resume", ckpt]
            hist = run_dir / "history.json"
            self.charts.clear()
            self._epoch_times.clear()
            if hist.exists():
                import json
                for m in json.loads(hist.read_text()):
                    self.charts.add_epoch(m)
        else:
            self.charts.clear()
            self._epoch_times.clear()
        self._train_epochs = s.train.epochs
        start = (f"RESUME from {ckpt}" if resume else
                 {"coco": "fresh start (COCO weights)", "imagenet": "fresh start (ImageNet backbone)",
                  "checkpoint": f"fine-tune from {s.model.init_from}"}.get(s.model.init_mode, s.model.init_mode))
        self._log(f"Training: {start}; steps {steps}")
        self.lbl_best.setText("")
        self.run_dir = run_dir
        self._start_headless("train", args, run_dir / "STOP", "Training…")

    def _preview_aug(self) -> None:
        s = self._collect()
        d = s.training_dataset_dir()
        if not (d / "annotations" / "train.json").exists():
            self._status("Build the dataset first.", True)
            return
        import random
        from trainer_train import augmentation_preview

        def work(cb: Callbacks):
            import json
            n = len(json.loads((d / "annotations" / "train.json").read_text())["images"])
            idx = random.randrange(max(n, 1))
            return augmentation_preview(s, idx, 8, seed=random.randrange(10**6))

        def done(tiles):
            th, tw = 192, 256
            tiles = [cv2.resize(t, (tw, th)) for t in tiles]
            grid = np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, 8, 4)])
            self.view_out.set_image(grid)
            self.view_in.set_image(None)
            self._status("8 augmented copies of one training image (masks drawn). Re-press for another image.")

        self._run_job(work, done, "Rendering augmentation preview…")

    def _on_event(self, e: dict) -> None:
        ev = e.get("event")
        if ev == "log":
            self._log(e["text"])
        elif ev == "progress":
            self._on_progress(e["stage"], e["done"], e["total"], e.get("text", ""))
        elif ev == "run":
            self.run_dir = Path(e["run_dir"])
            self._log(f"Run folder: {self.run_dir}")
        elif ev == "epoch":
            self._on_epoch(e["metrics"])
        elif ev == "result":
            self._on_result(e["step"], e["result"])
        elif ev == "error":
            self._had_error = True
            self._log("ERROR: " + e["text"])
            self._status(e["text"], True)
            QtWidgets.QMessageBox.critical(self, "Error", e["text"])

    def _on_epoch(self, m: dict) -> None:
        self.charts.add_epoch(m)
        self._epoch_times.append(m["time"])
        left = max(self._train_epochs - m["epoch"], 0)
        recent = self._epoch_times[-3:]
        eta = left * sum(recent) / len(recent)
        self.lbl_best.setText(
            f"Epoch {m['epoch']}/{self._train_epochs}: val loss {m['val_loss']:.4f}, P {m['precision']:.2f} R {m['recall']:.2f} "
            f"F1 {m['f1']:.2f}{'  * best' if m['best'] else ''}   |  {m['time']:.0f} s/epoch, up to {eta / 60:.0f} min left, "
            f"GPU {m['gpu_mb']:.0f} MB")

    def _on_result(self, step: str, r: dict) -> None:
        if step == "build":
            self._refresh_dataset_status()
            self._status(f"Dataset built: train {r['train_images']}, validation {r['val_images']}, {r['annotations']} polygons.")
        elif step == "train":
            if r.get("best_checkpoint"):
                self.pick_a.setText(r["best_checkpoint"])
                self.pick_export.setText(r["best_checkpoint"])
            self.pick_resume.setText(r.get("latest_checkpoint", ""))
            bm = r.get("best_metrics") or {}
            self._status(("Stopped - resume with the checkpoint above. " if r["stopped"] else "Training finished. ")
                         + (f"Best epoch {r['best_epoch']} (val loss {r['best_val_loss']:.4f}, P {bm.get('precision', 0):.2f} "
                            f"R {bm.get('recall', 0):.2f}). Test and Export tabs now point at it." if r.get("best_epoch") else ""))
        elif step == "export":
            lines = [f"ONNX: {r['onnx']}", f"method: {r['method']}", f"opset: {r['ops']['opset']}",
                     f"RoiAlign nodes with the opset-16 attribute: {r['ops']['roialign_with_mode_attr']}"]
            v = r.get("verify")
            if v and "ok" in v:
                lines.append(f"verify vs PyTorch ({v['images']} images, {v['provider']}): {v['detection_count_mismatches']} count "
                             f"mismatches, max score diff {v['max_score_diff']:.5f}, max box diff {v['max_box_diff_px']:.3f} px -> "
                             f"{'OK' if v['ok'] else 'CHECK'}")
            if r.get("speed"):
                lines.append("speed: " + r["speed"])
            lines += [f"model card: {r['card']}"] + ([f"copied to: {', '.join(r['copied_to'])}"] if r.get("copied_to") else [])
            self.txt_export.setPlainText("\n".join(lines))
            self.pick_a.setText(r["onnx"])
            self._status("ONNX exported (also set as Model A in the Test tab).")

    def _on_stderr(self, text: str) -> None:
        self._stderr_tail.extend(text.strip().splitlines())

    def _on_runner_finished(self, code: int) -> None:
        self._busy(False)
        self._refresh_dataset_status()
        if code not in (0, 3):
            tail = "\n".join(list(self._stderr_tail)[-8:])
            self._log(f"Process ended with exit code {code}.\n{tail}")
            if not self._had_error:
                self._status(f"The {self._kind} step failed (exit code {code}) - see the log.", True)
        elif code == 3:
            self._log("Stopped by user.")
        if self._close_after_stop:
            self.close()

    # ═══════════════════════════════════════════ test tab ═══════════════════════════════════════════

    def _predictor(self, path: str):
        key = (path, Path(path).stat().st_mtime)
        if key not in self._pred_cache:
            if len(self._pred_cache) >= 3:
                self._pred_cache.pop(next(iter(self._pred_cache)))
                import gc
                gc.collect()
                torch.cuda.empty_cache()
            self._pred_cache[key] = load_predictor(path, "auto")
        return self._pred_cache[key]

    def _test_single(self) -> None:
        s = self._collect()
        model, img_path = self.pick_a.text(), self.pick_img.text()
        if not (model and Path(model).exists()):
            self._status("Choose Model A.", True)
            return
        if not (img_path and Path(img_path).exists()):
            self._status("Choose an image.", True)
            return

        def work(cb):
            pr = self._predictor(model)
            item = FolderItems(Path(img_path).parent, s, "labels", only_file=Path(img_path).name).get(0)
            p = pr.predict(item.image)
            keep = p.keep(s.eval.score_threshold)
            over = draw_instances(item.image, p.masks[keep], p.boxes[keep], p.labels[keep], p.scores[keep], pr.names,
                                  s.eval.mask_threshold, [pts for _, pts in item.gt_polys] if item.gt_polys else None)
            dets = [f"{pr.names[int(p.labels[j]) - 1] if 0 < int(p.labels[j]) <= len(pr.names) else int(p.labels[j])} {p.scores[j]:.2f}"
                    for j in keep]
            truth = "" if item.truth_defect is None else (f"   labelled: {'DEFECT' if item.truth_defect else 'good (no label)'}")
            top = f"{p.scores.max():.2f}" if len(p.scores) else "-"
            text = (f"{'DEFECT' if len(keep) else 'GOOD'}   {len(keep)} detection(s) >= {s.eval.score_threshold:.2f}"
                    f"   (highest score {top}){truth}   " + ", ".join(dets) + f"   [{pr.kind}]")
            return item.image, over, text

        def done(r):
            self.view_in.set_image(r[0])
            self.view_out.set_image(r[1])
            self._status(r[2])
            self._log(r[2])

        self._run_job(work, done, "Running the model…")

    def _test_batch(self) -> None:
        s = self._collect()
        a, b = self.pick_a.text(), self.pick_b.text()
        if not (a and Path(a).exists()):
            self._status("Choose Model A.", True)
            return
        if b and not Path(b).exists():
            self._status("Model B was not found.", True)
            return
        source, truth = self.cmb_src_test.currentData(), self.cmb_truth.currentData()
        folder, labels = self.pick_folder.text(), self.pick_labels.text()
        if source == "folder" and not Path(folder).is_dir():
            self._status("Choose the folder of images.", True)
            return
        ds_dir = s.training_dataset_dir()
        if source == "val" and not (ds_dir / "annotations" / "val.json").exists():
            self._status("The dataset has no validation split - build it first.", True)
            return

        def work(cb):
            preds = [self._predictor(a)] + ([self._predictor(b)] if b else [])
            items = ValSplitItems(ds_dir, s.dataset.binary_mode, s.train.max_val_images) if source == "val" \
                else FolderItems(Path(folder), s, truth, labels)
            return {"results": evaluate(preds, items, s.eval, cb), "items": items, "preds": preds, "eval": s.eval}

        def done(r):
            self._batch = r
            self.txt_result.setPlainText("\n\n".join(format_result(x, r["eval"]) for x in r["results"]))
            self._fill_table()

        self._run_job(work, done, "Testing…")

    def _fill_table(self) -> None:
        r = self._batch
        if not r:
            return
        ra = r["results"][0]["rows"]
        rb = r["results"][1]["rows"] if len(r["results"]) > 1 else None
        mode = self.cmb_filter.currentIndex()
        heads = ["Image", "Source", "Truth", "A", "A score", "A outcome"] + (["B", "B score", "B outcome"] if rb else [])
        self.table.clear()
        self.table.setColumnCount(len(heads))
        self.table.setHorizontalHeaderLabels(heads)
        shown = []
        for i, x in enumerate(ra):
            y = rb[i] if rb else None
            if (mode == 1 and x["outcome"] not in ("FP", "FN")) or (mode == 2 and (not y or x["pred"] == y["pred"])) \
                    or (mode == 3 and not x["pred"]):
                continue
            shown.append((x, y))
        self.table.setRowCount(len(shown))
        truth_txt = {True: "defect", False: "good", None: "?"}
        for row, (x, y) in enumerate(shown):
            vals = [x["name"], x["source"], truth_txt[x["truth"]], "DEFECT" if x["pred"] else "good", f"{x['top_score']:.2f}", x["outcome"]]
            if y:
                vals += ["DEFECT" if y["pred"] else "good", f"{y['top_score']:.2f}", y["outcome"]]
            colour = None
            if x["outcome"] == "FP":
                colour = QtGui.QColor("#ffd9d9")
            elif x["outcome"] == "FN":
                colour = QtGui.QColor("#ffe7bf")
            elif y and x["pred"] != y["pred"]:
                colour = QtGui.QColor("#fff7b3")
            for c, v in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(v)
                if c == 0:
                    it.setData(Qt.ItemDataRole.UserRole, x["index"])
                if colour:
                    it.setBackground(colour)
                self.table.setItem(row, c, it)
        self.table.resizeColumnsToContents()
        self._status(f"{len(shown)} of {len(ra)} images shown. Click a row to see it.")

    def _table_row(self, row: int) -> None:
        r = self._batch
        if not r or row < 0 or self.table.item(row, 0) is None:
            return
        idx = self.table.item(row, 0).data(Qt.ItemDataRole.UserRole)
        s = self.settings
        pr = r["preds"][0]
        item = r["items"].get(idx)
        p = pr.predict(item.image)
        keep = p.keep(s.eval.score_threshold)
        over = draw_instances(item.image, p.masks[keep], p.boxes[keep], p.labels[keep], p.scores[keep], pr.names,
                              s.eval.mask_threshold, [pts for _, pts in item.gt_polys] if item.gt_polys else None)
        self.view_in.set_image(item.image)
        self.view_out.set_image(over)
        self._status(f"{item.name}: model A {'DEFECT' if len(keep) else 'good'}, highest score "
                     f"{p.scores.max() if len(p.scores) else 0:.2f}  (green outline = label)")

    def _export_csv(self) -> None:
        r = self._batch
        if not r:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Export CSV", str(SCRIPT_DIR / "test_results.csv"), "CSV (*.csv)")
        if not path:
            return
        with open(path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            head = ["image", "source", "truth"]
            for k in range(len(r["results"])):
                head += [f"model{'AB'[k]}_pred", f"model{'AB'[k]}_top_score", f"model{'AB'[k]}_n_det", f"model{'AB'[k]}_outcome",
                         f"model{'AB'[k]}_classes"]
            w.writerow(head)
            for i, x in enumerate(r["results"][0]["rows"]):
                row = [x["name"], x["source"], x["truth"]]
                for res in r["results"]:
                    y = res["rows"][i]
                    row += [y["pred"], f"{y['top_score']:.4f}", y["n_det"], y["outcome"], y["classes"]]
                w.writerow(row)
        self._status(f"Saved {path}")

    # ═══════════════════════════════════════════ export tab ═══════════════════════════════════════════

    def _export(self) -> None:
        if self._running():
            return
        s = self._collect()
        ckpt = self.pick_export.text()
        if not (ckpt and Path(ckpt).exists() and ckpt.lower().endswith((".pth", ".pt"))):
            self._status("Choose a .pth checkpoint to export.", True)
            return
        p = Path(ckpt)
        run_dir = p.parent.parent if p.parent.name == "checkpoints" else \
            Path(s.runs_root) / f"{time.strftime('%Y%m%d_%H%M%S')}_export"
        s.save(SETTINGS_FILE)
        self.txt_export.setPlainText("Exporting…")
        self._start_headless("export", ["--settings", str(SETTINGS_FILE), "--steps", "export", "--run-dir", str(run_dir),
                                        "--checkpoint", ckpt], run_dir / "STOP_export", "Exporting ONNX…")

    # ═══════════════════════════════════════════ closing ═══════════════════════════════════════════

    def closeEvent(self, ev: QtGui.QCloseEvent) -> None:
        if self.runner.is_running():
            if QtWidgets.QMessageBox.question(self, "Busy", "A step is still running. Stop it (training saves latest.pth) and close?") \
                    == QtWidgets.QMessageBox.StandardButton.Yes:
                self._close_after_stop = True
                self.runner.stop()
                self._status("Stopping before closing…")
            ev.ignore()
            return
        if self.job is not None and self.job.isRunning():
            self.job.cancel()
            self.job.wait(5000)
        try:
            self._collect().save(SETTINGS_FILE)
        except Exception:                                    # noqa: BLE001 - never block closing
            pass
        ev.accept()


def main() -> int:
    app = QtWidgets.QApplication(sys.argv)
    app.setStyle("Fusion")
    win = MainWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
