"""
Inference GUI for YOLO Segmentation Defect Detection.

Upload a 2048x1536 image, apply 4x4 binning (-> 512x384), and run the
trained YOLO segmentation model.  Displays annotated results with defect
masks, class names, and confidence scores.

Usage:
    python inference_gui.py                           # auto-find best.pt
    python inference_gui.py --model path/to/best.pt   # specific weights
"""

import argparse
import os
import sys
import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
from pathlib import Path

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# Binning parameters (must match train_yolo.py)
BIN_FACTOR = 4
DST_W, DST_H = 2048 // BIN_FACTOR, 1536 // BIN_FACTOR  # 512 x 384

CATEGORIES = {0: 'cut', 1: 'deformation', 2: 'hole', 3: 'tear'}


def find_best_pt() -> str | None:
    """Search for the most recent best.pt under yolo_training/runs/."""
    runs_dir = os.path.join(SCRIPT_DIR, 'runs')
    if not os.path.isdir(runs_dir):
        return None
    candidates = []
    for root, dirs, files in os.walk(runs_dir):
        if 'best.pt' in files:
            candidates.append(os.path.join(root, 'best.pt'))
    if not candidates:
        return None
    candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return candidates[0]


class InferenceGUI:
    def __init__(self, model_path: str):
        from ultralytics import YOLO
        import torch

        self.model = YOLO(model_path)
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.current_image_path = None
        self.result_image = None  # numpy BGR

        # ── Window ───────────────────────────────────────────────────────
        self.root = tk.Tk()
        self.root.title('YOLO Defect Detection  -  Inference')
        self.root.configure(bg='#2b2b2b')
        self.root.minsize(900, 600)

        # Top toolbar
        toolbar = tk.Frame(self.root, bg='#3c3c3c', pady=6)
        toolbar.pack(fill=tk.X)

        btn_open = tk.Button(toolbar, text='Open Image', command=self._open_image,
                             bg='#4a90d9', fg='white', font=('Segoe UI', 11, 'bold'),
                             padx=12, pady=4, relief=tk.FLAT)
        btn_open.pack(side=tk.LEFT, padx=8)

        btn_run = tk.Button(toolbar, text='Run Inference', command=self._run_inference,
                            bg='#27ae60', fg='white', font=('Segoe UI', 11, 'bold'),
                            padx=12, pady=4, relief=tk.FLAT)
        btn_run.pack(side=tk.LEFT, padx=8)

        btn_save = tk.Button(toolbar, text='Save Result', command=self._save_result,
                             bg='#8e44ad', fg='white', font=('Segoe UI', 11, 'bold'),
                             padx=12, pady=4, relief=tk.FLAT)
        btn_save.pack(side=tk.LEFT, padx=8)

        # Confidence slider
        tk.Label(toolbar, text='Conf:', bg='#3c3c3c', fg='white',
                 font=('Segoe UI', 10)).pack(side=tk.LEFT, padx=(16, 2))
        self.conf_var = tk.DoubleVar(value=0.30)
        conf_slider = tk.Scale(toolbar, from_=0.05, to=0.95, resolution=0.05,
                               orient=tk.HORIZONTAL, variable=self.conf_var,
                               bg='#3c3c3c', fg='white', highlightthickness=0,
                               length=120, troughcolor='#555')
        conf_slider.pack(side=tk.LEFT)

        # Status label
        self.status_var = tk.StringVar(value='Ready  -  open an image to begin')
        status_lbl = tk.Label(toolbar, textvariable=self.status_var,
                              bg='#3c3c3c', fg='#aaa', font=('Segoe UI', 10))
        status_lbl.pack(side=tk.RIGHT, padx=12)

        # Main content: image canvas + sidebar
        body = tk.PanedWindow(self.root, orient=tk.HORIZONTAL, bg='#2b2b2b',
                              sashwidth=4, sashrelief=tk.FLAT)
        body.pack(fill=tk.BOTH, expand=True)

        # Canvas for image
        canvas_frame = tk.Frame(body, bg='#1e1e1e')
        self.canvas = tk.Canvas(canvas_frame, bg='#1e1e1e', highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        body.add(canvas_frame, stretch='always')

        # Sidebar: detection results
        sidebar = tk.Frame(body, bg='#2b2b2b', width=260)
        tk.Label(sidebar, text='Detections', bg='#2b2b2b', fg='white',
                 font=('Segoe UI', 12, 'bold')).pack(pady=(10, 4))
        self.results_text = tk.Text(sidebar, bg='#1e1e1e', fg='#ddd',
                                    font=('Consolas', 10), wrap=tk.WORD,
                                    state=tk.DISABLED, relief=tk.FLAT,
                                    padx=8, pady=8)
        self.results_text.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)
        body.add(sidebar, stretch='never')

        self.canvas.bind('<Configure>', self._on_resize)

    # ── Actions ──────────────────────────────────────────────────────────

    def _open_image(self):
        path = filedialog.askopenfilename(
            title='Select Image',
            filetypes=[('Images', '*.bmp *.jpg *.jpeg *.png *.tif *.tiff'),
                       ('All files', '*.*')])
        if not path:
            return
        self.current_image_path = path
        self.result_image = None
        self._clear_results()
        self._show_image_from_path(path)
        self.status_var.set(f'Loaded: {os.path.basename(path)}')

    def _run_inference(self):
        if not self.current_image_path:
            messagebox.showwarning('No image', 'Open an image first.')
            return

        self.status_var.set('Running inference ...')
        self.root.update_idletasks()

        # Read and bin the image (4x4 area-averaging)
        img = cv2.imread(self.current_image_path, cv2.IMREAD_COLOR)
        if img is None:
            messagebox.showerror('Error', f'Cannot read image:\n{self.current_image_path}')
            return
        binned = cv2.resize(img, (DST_W, DST_H), interpolation=cv2.INTER_AREA)

        conf = self.conf_var.get()
        results = self.model.predict(binned, conf=conf, iou=0.45,
                                     verbose=False, device=self.device)
        result = results[0]

        # Annotated image
        annotated = result.plot()
        self.result_image = annotated
        self._display_cv_image(annotated)

        # Build textual results
        lines = []
        n = len(result.boxes) if result.boxes is not None else 0
        if n == 0:
            lines.append('No defects detected.')
        else:
            lines.append(f'{n} defect(s) found:\n')
            for i in range(n):
                cls_id = int(result.boxes.cls[i])
                score = float(result.boxes.conf[i])
                name = CATEGORIES.get(cls_id, f'class_{cls_id}')
                lines.append(f'  {i+1}. {name}  ({score:.1%})')
        self._set_results('\n'.join(lines))
        self.status_var.set(f'Done  -  {n} detection(s)')

    def _save_result(self):
        if self.result_image is None:
            messagebox.showwarning('Nothing to save', 'Run inference first.')
            return
        path = filedialog.asksaveasfilename(
            title='Save annotated image',
            defaultextension='.png',
            filetypes=[('PNG', '*.png'), ('JPEG', '*.jpg')])
        if path:
            cv2.imwrite(path, self.result_image)
            self.status_var.set(f'Saved: {os.path.basename(path)}')

    # ── Display helpers ──────────────────────────────────────────────────

    def _show_image_from_path(self, path: str):
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            return
        # Show binned preview
        binned = cv2.resize(img, (DST_W, DST_H), interpolation=cv2.INTER_AREA)
        self._display_cv_image(binned)

    def _display_cv_image(self, bgr: np.ndarray):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        # Fit to canvas
        cw = max(self.canvas.winfo_width(), 400)
        ch = max(self.canvas.winfo_height(), 300)
        scale = min(cw / pil_img.width, ch / pil_img.height, 1.0)
        new_w = int(pil_img.width * scale)
        new_h = int(pil_img.height * scale)
        pil_img = pil_img.resize((new_w, new_h), Image.LANCZOS)
        self._tk_img = ImageTk.PhotoImage(pil_img)
        self.canvas.delete('all')
        self.canvas.create_image(cw // 2, ch // 2, image=self._tk_img, anchor=tk.CENTER)

    def _on_resize(self, event):
        if self.result_image is not None:
            self._display_cv_image(self.result_image)
        elif self.current_image_path:
            self._show_image_from_path(self.current_image_path)

    def _set_results(self, text: str):
        self.results_text.config(state=tk.NORMAL)
        self.results_text.delete('1.0', tk.END)
        self.results_text.insert(tk.END, text)
        self.results_text.config(state=tk.DISABLED)

    def _clear_results(self):
        self._set_results('')

    def run(self):
        self.root.mainloop()


def main():
    parser = argparse.ArgumentParser(description='YOLO Defect Detection GUI')
    parser.add_argument('--model', type=str, default=None,
                        help='Path to YOLO .pt weights (default: auto-find best.pt)')
    args = parser.parse_args()

    model_path = args.model or find_best_pt()
    if not model_path or not os.path.exists(model_path):
        print('ERROR: No trained model found.')
        print('  Train first:  python train_yolo.py')
        print('  Or specify:   python inference_gui.py --model path/to/best.pt')
        sys.exit(1)

    print(f'Loading model: {model_path}')
    gui = InferenceGUI(model_path)
    gui.run()


if __name__ == '__main__':
    main()
