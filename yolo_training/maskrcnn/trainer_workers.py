"""
Background work for the trainer GUI.

  Job            runs a function on a QThread (scan, test, predict ...) with progress/log signals and a Stop flag.
  HeadlessRunner runs train_headless.py in a separate process (build / train / export) and turns its JSON lines into
                 Qt signals. Training lives in its own process so a CUDA out-of-memory or crash can never take the GUI
                 down, and Stop is a clean 'save latest.pth and exit' request (a STOP file the trainer polls).
"""

from __future__ import annotations

import json
import threading
import traceback
from pathlib import Path
from typing import Callable

from PySide6 import QtCore
from PySide6.QtCore import QObject, QProcess, QProcessEnvironment, QThread, QTimer, Signal

from trainer_common import Callbacks, Cancelled


class QtCallbacks(QObject, Callbacks):
    """Callbacks that forward to Qt signals (emitted from the worker thread, delivered queued to the GUI thread)."""
    logged = Signal(str)
    progressed = Signal(str, int, int, str)
    epoched = Signal(dict)

    def __init__(self):
        QObject.__init__(self)
        self._stop = threading.Event()

    def log(self, text: str) -> None:
        self.logged.emit(text)

    def progress(self, stage: str, done: int, total: int, text: str = "") -> None:
        self.progressed.emit(stage, done, total, text)

    def epoch(self, metrics: dict) -> None:
        self.epoched.emit(metrics)

    def should_stop(self) -> bool:
        return self._stop.is_set()

    def stop(self) -> None:
        self._stop.set()


class Job(QThread):
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, fn: Callable[[QtCallbacks], object], parent=None):
        super().__init__(parent)
        self.fn = fn
        self.cb = QtCallbacks()

    def run(self) -> None:
        try:
            self.done.emit(self.fn(self.cb))
        except Cancelled:
            self.failed.emit("Stopped.")
        except Exception as e:                              # noqa: BLE001 - shown to the user
            self.failed.emit(f"{type(e).__name__}: {e}\n\n{traceback.format_exc()}")

    def cancel(self) -> None:
        self.cb.stop()


class HeadlessRunner(QObject):
    event = Signal(dict)          # one decoded JSON protocol line
    stderr_text = Signal(str)
    finished = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.proc = QProcess(self)
        self.proc.setProcessChannelMode(QProcess.ProcessChannelMode.SeparateChannels)
        self.proc.readyReadStandardOutput.connect(self._read_out)
        self.proc.readyReadStandardError.connect(self._read_err)
        self.proc.finished.connect(self._finished)
        self.proc.errorOccurred.connect(self._error)
        self._buf = b""
        self._stop_file: Path | None = None

    def is_running(self) -> bool:
        return self.proc.state() != QProcess.ProcessState.NotRunning

    def start(self, python: str, script: str, args: list[str], stop_file: Path) -> None:
        self._buf = b""
        self._stop_file = Path(stop_file)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONUNBUFFERED", "1")
        env.insert("PYTHONIOENCODING", "utf-8")
        self.proc.setProcessEnvironment(env)
        self.proc.setWorkingDirectory(str(Path(script).parent))
        self.proc.start(python, ["-u", script, *args, "--stop-file", str(stop_file)])

    def stop(self) -> None:
        """Ask the trainer to save and exit; kill it if it has not obeyed after two minutes."""
        if self._stop_file is not None:
            self._stop_file.parent.mkdir(parents=True, exist_ok=True)
            self._stop_file.write_text("stop", encoding="utf-8")
        QTimer.singleShot(120_000, self._kill_if_running)

    def _kill_if_running(self) -> None:
        if self.is_running():
            self.proc.kill()

    def _read_out(self) -> None:
        self._buf += bytes(self.proc.readAllStandardOutput())
        *lines, self._buf = self._buf.split(b"\n")
        for line in lines:
            line = line.strip()
            if not line:
                continue
            try:
                self.event.emit(json.loads(line.decode("utf-8", "replace")))
            except json.JSONDecodeError:
                self.stderr_text.emit(line.decode("utf-8", "replace"))

    def _read_err(self) -> None:
        text = bytes(self.proc.readAllStandardError()).decode("utf-8", "replace")
        if text.strip():
            self.stderr_text.emit(text)

    def _finished(self, code: int, _status) -> None:
        self._read_out()
        self.finished.emit(code)

    def _error(self, err) -> None:
        if err == QProcess.ProcessError.FailedToStart:
            self.event.emit({"event": "error", "text": f"could not start the trainer process: {self.proc.program()}"})
            self.finished.emit(-1)
