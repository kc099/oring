"""
Inference GUI for YOLO Segmentation Defect Detection - Contour Dataset.

RESOLUTION NOTE:
  Source images:   2448 × 2048
  4×4 binning:     612 × 512  (not a multiple of 32!)
  YOLO training:   640 × 512  (auto-rounded; 612 → 640 with 14px letterbox padding)
  ONNX input:      640 × 512  (fixed, compiled at training size)

  When YOLO (.pt) receives the 612×512 binned image it internally letterboxes
  it to 640×512 (14 px gray padding each side) and then scales all bbox
  coordinates back to 612×512 space.  When YOLO loads the .onnx file it does
  the same preprocessing, so coordinates from both backends are in the same
  612×512 space — any numerical difference is float32 rounding only.

Backends:
  PyTorch  – loads best.pt via ultralytics YOLO
  ONNX     – loads best.onnx via ultralytics YOLO (same pre/post-processing)
  Compare  – runs both and shows per-detection coordinate difference

Usage:
    python inference_gui_contour.py                           # auto-find best.pt
    python inference_gui_contour.py --model path/to/best.pt   # specific weights
    python inference_gui_contour.py --onnx  path/to/best.onnx # specific onnx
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
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

# 4×4 binning parameters (2448×2048 → 612×512).
# NOTE: YOLO internally letterboxes 612→640 (14px each side) during inference.
#       All bbox coordinates returned are in 612×512 space for both .pt and .onnx.
BIN_FACTOR = 4
SRC_W, SRC_H = 2448, 2048
DST_W, DST_H = SRC_W // BIN_FACTOR, SRC_H // BIN_FACTOR   # 612 × 512
# Scale factors back to original pixels
SCALE_X = SRC_W / DST_W   # 4.0  (exact because 2448/612 = 4)
SCALE_Y = SRC_H / DST_H   # 4.0  (exact because 2048/512 = 4)

CATEGORIES = {0: 'cut', 1: 'deformation', 2: 'hole', 3: 'tear'}


def find_best_pt() -> str | None:
    """Search for the most recent best.pt under yolo_training/runs_contour/."""
    runs_dir = os.path.join(SCRIPT_DIR, 'runs_contour')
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


def find_onnx_model() -> str | None:
    """Search for yolo11n_seg_contour.onnx in the onnx_export folder."""
    onnx_path = os.path.join(PROJECT_ROOT, 'onnx_export', 'yolo11n_seg_contour.onnx')
    if os.path.exists(onnx_path):
        return onnx_path
    # Fallback: search runs_contour for exported .onnx
    runs_dir = os.path.join(SCRIPT_DIR, 'runs_contour')
    if os.path.isdir(runs_dir):
        candidates = []
        for root, dirs, files in os.walk(runs_dir):
            for f in files:
                if f.endswith('.onnx'):
                    candidates.append(os.path.join(root, f))
        if candidates:
            candidates.sort(key=lambda p: os.path.getmtime(p), reverse=True)
            return candidates[0]
    return None


def _extract_detections(result) -> list[dict]:
    """Extract detection info (bbox + mask metrics) from a YOLO result."""
    detections = []
    if result.boxes is None or len(result.boxes) == 0:
        return detections

    masks_data = result.masks.data.cpu().numpy() if result.masks is not None else None

    for idx, (box, cls_id, conf_val) in enumerate(zip(result.boxes.xyxy,
                                                       result.boxes.cls,
                                                       result.boxes.conf)):
        cls_name = CATEGORIES.get(int(cls_id), 'unknown')
        box_coords = box.cpu().numpy()

        # Bounding box in binned (612×512) space
        x1, y1, x2, y2 = box_coords
        w_binned = x2 - x1
        h_binned = y2 - y1

        # Mask contour metrics in binned space (very fast with OpenCV)
        area_binned = 0.0
        perim_binned = 0.0
        if masks_data is not None and idx < len(masks_data):
            mask_uint8 = (masks_data[idx] * 255).astype(np.uint8)
            contours, _ = cv2.findContours(mask_uint8, cv2.RETR_EXTERNAL,
                                           cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                c = max(contours, key=cv2.contourArea)
                area_binned = cv2.contourArea(c)
                perim_binned = cv2.arcLength(c, closed=True)

        detections.append({
            'class':        cls_name,
            'confidence':   float(conf_val),
            'box':          box_coords,
            # ── binned (612×512) ──
            'w_binned':     w_binned,
            'h_binned':     h_binned,
            'area_binned':  area_binned,
            'perim_binned': perim_binned,
            # ── original (2448×2048) ──
            'w_orig':       w_binned  * SCALE_X,
            'h_orig':       h_binned  * SCALE_Y,
            'area_orig':    area_binned  * (SCALE_X * SCALE_Y),
            'perim_orig':   perim_binned * SCALE_X,   # isotropic → same factor
        })
    return detections


class InferenceGUI:
    def __init__(self, pt_path: str, onnx_path: str | None = None):
        from ultralytics import YOLO
        import torch

        self.pt_path   = pt_path
        self.onnx_path = onnx_path
        self.device    = 'cuda' if torch.cuda.is_available() else 'cpu'

        # Lazy-load models on first use to keep startup fast
        self._models: dict[str, object] = {}

        self.current_image_path = None
        self.result_image       = None   # numpy BGR

        # ── Window ───────────────────────────────────────────────────────
        self.root = tk.Tk()
        self.root.title('YOLO Contour Defect Detection  -  Inference')
        self.root.configure(bg='#2b2b2b')
        self.root.minsize(960, 620)

        # ── Toolbar ───────────────────────────────────────────────────────
        toolbar = tk.Frame(self.root, bg='#3c3c3c', pady=6)
        toolbar.pack(fill=tk.X)

        tk.Button(toolbar, text='Open Image', command=self._open_image,
                  bg='#4a90d9', fg='white', font=('Segoe UI', 11, 'bold'),
                  padx=12, pady=4, relief=tk.FLAT).pack(side=tk.LEFT, padx=8)

        tk.Button(toolbar, text='Run Inference', command=self._run_inference,
                  bg='#27ae60', fg='white', font=('Segoe UI', 11, 'bold'),
                  padx=12, pady=4, relief=tk.FLAT).pack(side=tk.LEFT, padx=8)

        tk.Button(toolbar, text='Save Result', command=self._save_result,
                  bg='#8e44ad', fg='white', font=('Segoe UI', 11, 'bold'),
                  padx=12, pady=4, relief=tk.FLAT).pack(side=tk.LEFT, padx=8)

        # Backend selector
        tk.Label(toolbar, text='Backend:', bg='#3c3c3c', fg='white',
                 font=('Segoe UI', 10)).pack(side=tk.LEFT, padx=(16, 2))

        backend_choices = ['PyTorch']
        if onnx_path:
            backend_choices += ['ONNX', 'Compare Both']
        self.backend_var = tk.StringVar(value=backend_choices[0])
        backend_menu = tk.OptionMenu(toolbar, self.backend_var, *backend_choices)
        backend_menu.config(bg='#555', fg='white', font=('Segoe UI', 10),
                            relief=tk.FLAT, highlightthickness=0, bd=0,
                            activebackground='#666', activeforeground='white')
        backend_menu['menu'].config(bg='#555', fg='white')
        backend_menu.pack(side=tk.LEFT, padx=4)

        # Confidence slider
        tk.Label(toolbar, text='Conf:', bg='#3c3c3c', fg='white',
                 font=('Segoe UI', 10)).pack(side=tk.LEFT, padx=(12, 2))
        self.conf_var = tk.DoubleVar(value=0.30)
        tk.Scale(toolbar, from_=0.05, to=0.95, resolution=0.05,
                 orient=tk.HORIZONTAL, variable=self.conf_var,
                 bg='#3c3c3c', fg='white', highlightthickness=0,
                 length=120, troughcolor='#555').pack(side=tk.LEFT)

        # Status label
        self.status_var = tk.StringVar(value='Ready  -  open an image to begin')
        tk.Label(toolbar, textvariable=self.status_var,
                 bg='#3c3c3c', fg='#aaa',
                 font=('Segoe UI', 10)).pack(side=tk.RIGHT, padx=12)

        # ── Body ──────────────────────────────────────────────────────────
        body = tk.PanedWindow(self.root, orient=tk.HORIZONTAL, bg='#2b2b2b',
                              sashwidth=4, sashrelief=tk.FLAT)
        body.pack(fill=tk.BOTH, expand=True)

        canvas_frame = tk.Frame(body, bg='#1e1e1e')
        body.add(canvas_frame, stretch='always')
        self.canvas = tk.Canvas(canvas_frame, bg='#1e1e1e', highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)

        sidebar = tk.Frame(body, bg='#2b2b2b', width=300)
        body.add(sidebar, stretch='never')
        tk.Label(sidebar, text='Detection Info', bg='#2b2b2b', fg='#fff',
                 font=('Segoe UI', 13, 'bold')).pack(pady=12, anchor=tk.W, padx=12)

        self.info_text = tk.Text(sidebar, bg='#1e1e1e', fg='#ddd',
                                 font=('Consolas', 10), wrap=tk.WORD,
                                 relief=tk.FLAT, padx=8, pady=8)
        self.info_text.pack(fill=tk.BOTH, expand=True, padx=12, pady=(0, 12))
        self.info_text.insert('1.0', 'No detections yet.\n\nOpen an image and run inference.')
        self.info_text.config(state=tk.DISABLED)

    # ── Model loading ─────────────────────────────────────────────────────

    def _get_model(self, key: str):
        """Lazy-load and cache model by key ('pt' or 'onnx')."""
        from ultralytics import YOLO
        if key not in self._models:
            path = self.pt_path if key == 'pt' else self.onnx_path
            self.status_var.set(f'Loading {key.upper()} model...')
            self.root.update_idletasks()
            self._models[key] = YOLO(path)
        return self._models[key]

    # ── Inference ─────────────────────────────────────────────────────────

    def _open_image(self):
        path = filedialog.askopenfilename(
            title='Select Image',
            filetypes=[('Image Files', '*.bmp *.jpg *.jpeg *.png'), ('All Files', '*.*')]
        )
        if not path:
            return
        self.current_image_path = path
        self.result_image = None
        img = cv2.imread(path)
        if img is None:
            messagebox.showerror('Error', f'Could not read image:\n{path}')
            return
        h, w = img.shape[:2]
        self.status_var.set(f'Loaded: {Path(path).name}  ({w}×{h})')
        self._display_image(img)

    def _preprocess(self, image_path: str) -> np.ndarray:
        """Load image, normalise to SRC resolution, apply 4×4 binning → 612×512."""
        img = cv2.imread(image_path)
        h, w = img.shape[:2]
        if (w, h) != (SRC_W, SRC_H):
            img = cv2.resize(img, (SRC_W, SRC_H), interpolation=cv2.INTER_AREA)
        return cv2.resize(img, (DST_W, DST_H), interpolation=cv2.INTER_AREA)

    def _infer(self, model, binned: np.ndarray) -> tuple:
        """Run predict and return (annotated_image, detections_list)."""
        conf = self.conf_var.get()
        results = model.predict(binned, conf=conf, iou=0.45, verbose=False,
                                device=self.device)
        result = results[0]
        annotated = result.plot()
        annotated_full = cv2.resize(annotated, (SRC_W, SRC_H), interpolation=cv2.INTER_LINEAR)
        detections = _extract_detections(result)
        return annotated_full, detections

    def _run_inference(self):
        if not self.current_image_path:
            messagebox.showwarning('No Image', 'Please open an image first.')
            return

        self.status_var.set('Running inference...')
        self.root.update_idletasks()

        binned  = self._preprocess(self.current_image_path)
        backend = self.backend_var.get()

        if backend == 'Compare Both':
            self._run_compare(binned)
        else:
            key = 'pt' if backend == 'PyTorch' else 'onnx'
            model = self._get_model(key)
            annotated, detections = self._infer(model, binned)
            self.result_image = annotated
            self._display_image(annotated)
            self._update_sidebar_single(detections, backend)
            self.status_var.set(
                f'{backend} inference done  —  {len(detections)} defect(s)')

    def _run_compare(self, binned: np.ndarray):
        """Run both backends and display side-by-side coordinate differences."""
        pt_model   = self._get_model('pt')
        onnx_model = self._get_model('onnx')

        self.status_var.set('Running PyTorch...')
        self.root.update_idletasks()
        pt_annotated, pt_dets = self._infer(pt_model, binned)

        self.status_var.set('Running ONNX...')
        self.root.update_idletasks()
        _, onnx_dets = self._infer(onnx_model, binned)

        self.result_image = pt_annotated   # display PyTorch result
        self._display_image(pt_annotated)
        self._update_sidebar_compare(pt_dets, onnx_dets)
        self.status_var.set(
            f'Compare done  —  PT:{len(pt_dets)} det  ONNX:{len(onnx_dets)} det')

    # ── Sidebar formatting ────────────────────────────────────────────────

    def _fmt_detection(self, det: dict, label: str = '') -> str:
        prefix = f'[{label}] ' if label else ''
        return (
            f'{prefix}{det["class"]}  conf={det["confidence"]:.2%}\n'
            f'  BBox  (orig px):  {det["w_orig"]:.1f} × {det["h_orig"]:.1f}\n'
            f'  Mask area (orig): {det["area_orig"]:.0f} px²\n'
            f'  Mask perim(orig): {det["perim_orig"]:.0f} px\n'
        )

    def _update_sidebar_single(self, detections: list[dict], backend: str):
        self.info_text.config(state=tk.NORMAL)
        self.info_text.delete('1.0', tk.END)
        if detections:
            self.info_text.insert('1.0',
                f'Backend: {backend}\nFound {len(detections)} defect(s):\n\n')
            for i, det in enumerate(detections, 1):
                self.info_text.insert(tk.END, self._fmt_detection(det, str(i)) + '\n')
        else:
            self.info_text.insert('1.0',
                f'Backend: {backend}\nNo detections above {self.conf_var.get():.0%}\n')
        self.info_text.config(state=tk.DISABLED)

    def _update_sidebar_compare(self, pt_dets: list[dict], onnx_dets: list[dict]):
        self.info_text.config(state=tk.NORMAL)
        self.info_text.delete('1.0', tk.END)

        n_pt, n_onnx = len(pt_dets), len(onnx_dets)
        self.info_text.insert('1.0',
            f'── COMPARE: PyTorch vs ONNX ──\n'
            f'Detections  PT={n_pt}  ONNX={n_onnx}\n\n')

        n_common = min(n_pt, n_onnx)
        for i in range(n_common):
            pt, ox = pt_dets[i], onnx_dets[i]

            # Pixel-level differences in bbox coords (in binned 612×512 space)
            dx1 = abs(pt['box'][0] - ox['box'][0])
            dy1 = abs(pt['box'][1] - ox['box'][1])
            dx2 = abs(pt['box'][2] - ox['box'][2])
            dy2 = abs(pt['box'][3] - ox['box'][3])
            dw  = abs(pt['w_binned'] - ox['w_binned'])
            dh  = abs(pt['h_binned'] - ox['h_binned'])

            self.info_text.insert(tk.END,
                f'── Detection {i+1} ──\n'
                f'  PT  : {pt["class"]}  {pt["confidence"]:.2%}\n'
                f'  ONNX: {ox["class"]}  {ox["confidence"]:.2%}\n'
                f'\n'
                f'  BBox W×H (orig px):\n'
                f'    PT  : {pt["w_orig"]:.2f} × {pt["h_orig"]:.2f}\n'
                f'    ONNX: {ox["w_orig"]:.2f} × {ox["h_orig"]:.2f}\n'
                f'    Δ   : {dw * SCALE_X:.3f} × {dh * SCALE_Y:.3f} px\n'
                f'\n'
                f'  Corner coords (binned px):\n'
                f'    Δx1={dx1:.4f}  Δy1={dy1:.4f}\n'
                f'    Δx2={dx2:.4f}  Δy2={dy2:.4f}\n'
                f'\n'
                f'  Mask area  (orig):\n'
                f'    PT  : {pt["area_orig"]:.0f} px²\n'
                f'    ONNX: {ox["area_orig"]:.0f} px²\n'
                f'    Δ   : {abs(pt["area_orig"] - ox["area_orig"]):.0f} px²\n'
                f'\n'
                f'  Mask perim (orig):\n'
                f'    PT  : {pt["perim_orig"]:.1f} px\n'
                f'    ONNX: {ox["perim_orig"]:.1f} px\n'
                f'    Δ   : {abs(pt["perim_orig"] - ox["perim_orig"]):.2f} px\n'
                f'\n'
            )

        if n_pt != n_onnx:
            self.info_text.insert(tk.END,
                f'⚠ Detection count mismatch '
                f'(PT={n_pt}, ONNX={n_onnx})\n'
                f'  Try lowering confidence or adjusting IOU.\n')

        self.info_text.config(state=tk.DISABLED)

    # ── Save / Display ────────────────────────────────────────────────────

    def _save_result(self):
        if self.result_image is None:
            messagebox.showwarning('No Result', 'Run inference first.')
            return
        path = filedialog.asksaveasfilename(
            title='Save Result', defaultextension='.png',
            filetypes=[('PNG', '*.png'), ('JPEG', '*.jpg'), ('All Files', '*.*')])
        if path:
            cv2.imwrite(path, self.result_image)
            self.status_var.set(f'Saved: {Path(path).name}')

    def _display_image(self, img_bgr: np.ndarray):
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(img_rgb)
        cw = self.canvas.winfo_width()
        ch = self.canvas.winfo_height()
        if cw < 10 or ch < 10:
            cw, ch = 640, 480
        scale = min(cw / pil_img.width, ch / pil_img.height)
        pil_img = pil_img.resize(
            (int(pil_img.width * scale), int(pil_img.height * scale)),
            Image.Resampling.LANCZOS)
        tk_img = ImageTk.PhotoImage(pil_img)
        self.canvas.delete('all')
        self.canvas.create_image(cw // 2, ch // 2, image=tk_img, anchor=tk.CENTER)
        self.canvas.image = tk_img

    def run(self):
        self.root.mainloop()


# ── CLI ───────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description='YOLO Contour Defect Detection Inference GUI')
    p.add_argument('--model', type=str,
                   help='Path to best.pt (auto-detect if omitted)')
    p.add_argument('--onnx', type=str,
                   help='Path to best.onnx (auto-detect if omitted)')
    return p.parse_args()


def main():
    args = parse_args()

    pt_path = args.model or find_best_pt()
    if not pt_path or not os.path.exists(pt_path):
        print('[ERROR] PyTorch model not found. Use --model path/to/best.pt')
        sys.exit(1)

    onnx_path = args.onnx or find_onnx_model()
    if onnx_path:
        print(f'[INFO] ONNX model: {onnx_path}  (Compare mode available)')
    else:
        print('[INFO] No ONNX model found — Compare mode disabled.')
        print('       Export with: python onnx_export/export_yolo_contour_onnx.py')

    print(f'[INFO] PyTorch model : {pt_path}')
    print(f'[INFO] Input pipeline: {SRC_W}×{SRC_H} → 4×4 bin → {DST_W}×{DST_H} '
          f'→ YOLO letterbox → 640×512')
    print('[INFO] Starting GUI...')

    app = InferenceGUI(pt_path, onnx_path)
    app.run()


if __name__ == '__main__':
    main()
