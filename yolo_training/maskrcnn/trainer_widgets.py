"""
Reusable widgets for the Mask R-CNN trainer GUI:
  ImageView      scaled image display          PathEdit      line edit + browse button
  SettingsForm   a form generated from a settings dataclass (label / tooltip / limits come from the field metadata)
  SourcesTable   the editable list of image/label source folders
  TrainCharts    live loss and precision / recall / F1 charts
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import cv2
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCharts import QChart, QChartView, QLineSeries, QValueAxis
from PySide6.QtCore import Qt, Signal

from trainer_settings import HANDLING_CHOICES, ROLE_CHOICES, DatasetSettings, SourceEntry, default_sources


def bgr_to_qimage(img: np.ndarray) -> QtGui.QImage:
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    return QtGui.QImage(rgb.data, w, h, 3 * w, QtGui.QImage.Format.Format_RGB888).copy()


class ImageView(QtWidgets.QLabel):
    def __init__(self, placeholder: str = ""):
        super().__init__(placeholder)
        self.placeholder = placeholder
        self._pix: QtGui.QPixmap | None = None
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setMinimumSize(160, 120)
        self.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Ignored)
        self.setStyleSheet("background:#1e1e1e; color:#888; border:1px solid #444;")

    def set_image(self, img: np.ndarray | None) -> None:
        self._pix = QtGui.QPixmap.fromImage(bgr_to_qimage(img)) if img is not None else None
        self._rescale()

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        self._rescale()

    def _rescale(self) -> None:
        if self._pix is None:
            self.setPixmap(QtGui.QPixmap())
            self.setText(self.placeholder)
        else:
            self.setPixmap(self._pix.scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio,
                                            Qt.TransformationMode.SmoothTransformation))


def fit_combo(cb: QtWidgets.QComboBox) -> QtWidgets.QComboBox:
    """Let a combo shrink below its longest entry (long descriptions must not force a horizontal scrollbar)."""
    cb.setSizeAdjustPolicy(QtWidgets.QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
    cb.setMinimumContentsLength(18)
    cb.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored, QtWidgets.QSizePolicy.Policy.Fixed)
    return cb


def titled(title: str, widget: QtWidgets.QWidget) -> QtWidgets.QWidget:
    box = QtWidgets.QWidget()
    lay = QtWidgets.QVBoxLayout(box)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(2)
    lbl = QtWidgets.QLabel(title)
    lbl.setStyleSheet("font-weight:bold;")
    lay.addWidget(lbl)
    lay.addWidget(widget, 1)
    return box


class PathEdit(QtWidgets.QWidget):
    changed = Signal(str)

    def __init__(self, kind: str = "dir", filt: str = "All files (*)", placeholder: str = ""):
        super().__init__()
        self.kind, self.filt = kind, filt
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(3)
        self.edit = QtWidgets.QLineEdit()
        self.edit.setPlaceholderText(placeholder)
        self.edit.editingFinished.connect(lambda: self.changed.emit(self.edit.text()))
        btn = QtWidgets.QToolButton()
        btn.setText("…")
        btn.clicked.connect(self._browse)
        lay.addWidget(self.edit, 1)
        lay.addWidget(btn)

    def _browse(self) -> None:
        start = self.edit.text() or str(Path.home())
        if self.kind == "dir":
            p = QtWidgets.QFileDialog.getExistingDirectory(self, "Select folder", start)
        elif self.kind == "save":
            p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save as", start, self.filt)
        else:
            p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Select file", start, self.filt)
        if p:
            self.setText(p)
            self.changed.emit(p)

    def text(self) -> str:
        return self.edit.text().strip()

    def setText(self, t: str) -> None:
        self.edit.setText(str(Path(t)) if t else "")


class SettingsForm(QtWidgets.QWidget):
    """Form for one settings dataclass. refresh() loads the object into the widgets, apply() writes them back."""

    def __init__(self, obj, parent=None):
        super().__init__(parent)
        self.obj = obj
        self._get: dict[str, callable] = {}
        self._set: dict[str, callable] = {}
        form = QtWidgets.QFormLayout(self)
        form.setContentsMargins(4, 2, 4, 2)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        form.setRowWrapPolicy(QtWidgets.QFormLayout.RowWrapPolicy.WrapLongRows)   # long labels get their own line
        for f in dataclasses.fields(obj):
            meta = f.metadata
            if meta.get("hidden") or "label" not in meta:
                continue
            w = self._make(f.name, getattr(obj, f.name), meta)
            tip = meta.get("tip", "")
            w.setToolTip(tip)
            if isinstance(w, QtWidgets.QCheckBox):
                w.setText(meta["label"])
                form.addRow(w)
            else:
                lbl = QtWidgets.QLabel(meta["label"])
                lbl.setToolTip(tip)
                form.addRow(lbl, w)

    def _make(self, name: str, value, meta: dict) -> QtWidgets.QWidget:
        if isinstance(value, bool):
            w = QtWidgets.QCheckBox()
            self._get[name], self._set[name] = w.isChecked, w.setChecked
        elif isinstance(value, int):
            w = QtWidgets.QSpinBox()
            w.setRange(meta.get("min", 0), meta.get("max", 1_000_000))
            w.setSingleStep(meta.get("step", 1))
            if "special" in meta:
                w.setSpecialValueText(meta["special"])
            w.setKeyboardTracking(False)
            self._get[name], self._set[name] = w.value, w.setValue
        elif isinstance(value, float):
            w = QtWidgets.QDoubleSpinBox()
            w.setDecimals(meta.get("dec", 3))
            w.setRange(meta.get("min", 0.0), meta.get("max", 1e6))
            w.setSingleStep(meta.get("step", 0.1))
            w.setKeyboardTracking(False)
            self._get[name], self._set[name] = w.value, w.setValue
        elif "choices" in meta:
            w = QtWidgets.QComboBox()
            for val, text in meta["choices"]:
                w.addItem(text, val)
            fit_combo(w)
            self._get[name] = w.currentData
            self._set[name] = lambda v, w=w: w.setCurrentIndex(max(0, w.findData(v)))
        elif meta.get("kind") in ("dir", "file"):
            w = PathEdit(meta["kind"], meta.get("filter", "All files (*)"))
            self._get[name], self._set[name] = w.text, w.setText
        else:
            w = QtWidgets.QLineEdit()
            self._get[name], self._set[name] = w.text, w.setText
        self._set[name](value)
        return w

    def refresh(self) -> None:
        for name, setter in self._set.items():
            setter(getattr(self.obj, name))

    def apply(self) -> None:
        for name, getter in self._get.items():
            setattr(self.obj, name, getter())


class SourcesTable(QtWidgets.QWidget):
    """Editable list of sources: use, name, image folder, label folder, how images are fitted, role."""
    COLS = ["Use", "Name", "Image folder", "Label folder", "Fit to model size", "Role"]

    def __init__(self, ds: DatasetSettings):
        super().__init__()
        self.ds = ds
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.table = QtWidgets.QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Interactive)
        hh.setStretchLastSection(False)
        for i, w in enumerate((40, 170, 300, 300, 200, 90)):
            self.table.setColumnWidth(i, w)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setMinimumHeight(200)
        lay.addWidget(self.table)
        row = QtWidgets.QHBoxLayout()
        for text, slot, tip in (("Add folder…", self._add, "Add an image folder as a new source"),
                                ("Label folder…", self._set_labels, "Choose the folder of <image>_mask.json files for the selected source"),
                                ("Remove", self._remove, "Remove the selected source"),
                                ("Up", lambda: self._move(-1), "Earlier sources win when two have the same file name"),
                                ("Down", lambda: self._move(1), ""),
                                ("Reset", self._reset, "Back to the nine sources of the current model")):
            b = QtWidgets.QPushButton(text)
            b.setToolTip(tip)
            b.clicked.connect(slot)
            row.addWidget(b)
        row.addStretch()
        lay.addLayout(row)
        self.refresh()

    # ---- rows ----
    def _add_row(self, s: SourceEntry) -> None:
        r = self.table.rowCount()
        self.table.insertRow(r)
        use = QtWidgets.QTableWidgetItem()
        use.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
        use.setCheckState(Qt.CheckState.Checked if s.include else Qt.CheckState.Unchecked)
        self.table.setItem(r, 0, use)
        for c, text in ((1, s.name), (2, s.image_dir), (3, s.label_dir)):
            it = QtWidgets.QTableWidgetItem(text)
            it.setToolTip(text)
            self.table.setItem(r, c, it)
        for c, choices, cur in ((4, HANDLING_CHOICES, s.handling), (5, ROLE_CHOICES, s.role)):
            cb = fit_combo(QtWidgets.QComboBox())
            for val, text in choices:
                cb.addItem(text, val)
            cb.setCurrentIndex(max(0, cb.findData(cur)))
            if c == 4:
                cb.setToolTip("Stretch fills the model size (distorts non-4:3 images). Letterbox keeps proportions with black bars.")
            self.table.setCellWidget(r, c, cb)

    def refresh(self) -> None:
        self.table.setRowCount(0)
        for s in self.ds.sources:
            self._add_row(s)

    def apply(self) -> None:
        out = []
        for r in range(self.table.rowCount()):
            out.append(SourceEntry(
                name=self.table.item(r, 1).text().strip(), image_dir=self.table.item(r, 2).text().strip(),
                label_dir=self.table.item(r, 3).text().strip(),
                handling=self.table.cellWidget(r, 4).currentData(), role=self.table.cellWidget(r, 5).currentData(),
                include=self.table.item(r, 0).checkState() == Qt.CheckState.Checked))
        self.ds.sources = out

    # ---- buttons ----
    def _add(self) -> None:
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Image folder")
        if d:
            self._add_row(SourceEntry(Path(d).name, str(Path(d)), "", "stretch", "mixed"))

    def _set_labels(self) -> None:
        r = self.table.currentRow()
        if r < 0:
            return
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Label folder (<image>_mask.json files)")
        if d:
            self.table.item(r, 3).setText(str(Path(d)))

    def _remove(self) -> None:
        r = self.table.currentRow()
        if r >= 0:
            self.table.removeRow(r)

    def _move(self, d: int) -> None:
        self.apply()
        r, n = self.table.currentRow(), self.table.rowCount()
        if r < 0 or not 0 <= r + d < n:
            return
        self.ds.sources[r], self.ds.sources[r + d] = self.ds.sources[r + d], self.ds.sources[r]
        self.refresh()
        self.table.selectRow(r + d)

    def _reset(self) -> None:
        self.ds.sources = default_sources()
        self.refresh()


class _Chart(QChartView):
    def __init__(self, title: str, series: list[tuple[str, str]], y_fixed: tuple[float, float] | None = None):
        chart = QChart()
        chart.setTitle(title)
        chart.legend().setVisible(True)
        chart.legend().setAlignment(Qt.AlignmentFlag.AlignBottom)
        chart.setMargins(QtCore.QMargins(2, 2, 2, 2))
        super().__init__(chart)
        self.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        self.ax, self.ay = QValueAxis(), QValueAxis()
        self.ax.setLabelFormat("%d")
        self.ax.setTitleText("epoch")
        chart.addAxis(self.ax, Qt.AlignmentFlag.AlignBottom)
        chart.addAxis(self.ay, Qt.AlignmentFlag.AlignLeft)
        self.series: dict[str, QLineSeries] = {}
        for name, color in series:
            s = QLineSeries()
            s.setName(name)
            s.setPen(QtGui.QPen(QtGui.QColor(color), 2))
            chart.addSeries(s)
            s.attachAxis(self.ax)
            s.attachAxis(self.ay)
            self.series[name] = s
        self.y_fixed = y_fixed
        self.setMinimumHeight(190)
        self.ax.setRange(1, 2)
        self.ay.setRange(*(y_fixed or (0, 1)))

    def clear(self) -> None:
        for s in self.series.values():
            s.clear()
        self.ax.setRange(1, 2)
        self.ay.setRange(*(self.y_fixed or (0, 1)))

    def add(self, x: int, values: dict[str, float]) -> None:
        for name, v in values.items():
            self.series[name].append(x, v)
        n = max(2, x)
        self.ax.setRange(1, n)
        self.ax.setTickCount(min(n, 11))      # ticks on whole epochs while there are few
        if not self.y_fixed:
            ys = [p.y() for s in self.series.values() for p in s.points()]
            lo, hi = min(ys), max(ys)
            pad = (hi - lo) * 0.08 or 0.1
            self.ay.setRange(max(0.0, lo - pad), hi + pad)


class TrainCharts(QtWidgets.QWidget):
    def __init__(self):
        super().__init__()
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.loss = _Chart("Loss", [("train", "#d9822b"), ("validation", "#2b7bd9")])
        self.metrics = _Chart("Validation (image level)", [("precision", "#2e9e5b"), ("recall", "#d9382b"), ("F1", "#7a4fd1")],
                              y_fixed=(0.0, 1.0))
        lay.addWidget(self.loss, 1)
        lay.addWidget(self.metrics, 1)

    def clear(self) -> None:
        self.loss.clear()
        self.metrics.clear()

    def add_epoch(self, m: dict) -> None:
        self.loss.add(m["epoch"], {"train": m["train_loss"], "validation": m["val_loss"]})
        self.metrics.add(m["epoch"], {"precision": m["precision"], "recall": m["recall"], "F1": m["f1"]})
