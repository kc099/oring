"""
Inference GUI for Mask R-CNN Defect Detection.

Upload a 2048x1536 image, apply 4x4 binning (-> 512x384), and run the
trained Mask R-CNN model.  Displays annotated results with defect masks,
class names, and confidence scores.

Usage:
    python inference_gui.py                                # auto-find best_model.pth
    python inference_gui.py --model path/to/best_model.pth # specific weights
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
sys.path.insert(0, SCRIPT_DIR)

# Binning parameters (must match config.py)
BIN_FACTOR = 4
DST_W, DST_H = 2048 // BIN_FACTOR, 1536 // BIN_FACTOR  # 512 x 384

CATEGORY_NAMES = {1: "cut", 2: "deformation", 3: "hole", 4: "tear"}


def find_best_model() -> str | None:
    """Search for best_model.pth under maskrcnn/dataset/checkpoints/."""
    ckpt = os.path.join(SCRIPT_DIR, "dataset", "checkpoints", "best_model.pth")
    if os.path.isfile(ckpt):
        return ckpt
    return None


class MaskRCNNInferenceGUI:
    def __init__(self, checkpoint_path: str):
        import torch
        from train import build_maskrcnn

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.score_threshold = 0.5
        self.mask_threshold = 0.5

        # Load model
        ckpt = torch.load(checkpoint_path, map_location=self.device)
        num_classes = ckpt.get("config", {}).get("num_classes", 5)
        self.binary_mode = ckpt.get("config", {}).get("binary_mode", False)
        self.model = build_maskrcnn(num_classes=num_classes)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        self.current_image_path = None
        self.result_image = None  # BGR numpy

        # ── Window ───────────────────────────────────────────────────────
        self.root = tk.Tk()
        self.root.title("Mask R-CNN Defect Detection  -  Inference")
        self.root.configure(bg="#2b2b2b")
        self.root.minsize(900, 600)

        # Top toolbar
        toolbar = tk.Frame(self.root, bg="#3c3c3c", pady=6)
        toolbar.pack(fill=tk.X)

        btn_open = tk.Button(toolbar, text="Open Image", command=self._open_image,
                             bg="#4a90d9", fg="white", font=("Segoe UI", 11, "bold"),
                             padx=12, pady=4, relief=tk.FLAT)
        btn_open.pack(side=tk.LEFT, padx=8)

        btn_run = tk.Button(toolbar, text="Run Inference", command=self._run_inference,
                            bg="#27ae60", fg="white", font=("Segoe UI", 11, "bold"),
                            padx=12, pady=4, relief=tk.FLAT)
        btn_run.pack(side=tk.LEFT, padx=8)

        btn_save = tk.Button(toolbar, text="Save Result", command=self._save_result,
                             bg="#8e44ad", fg="white", font=("Segoe UI", 11, "bold"),
                             padx=12, pady=4, relief=tk.FLAT)
        btn_save.pack(side=tk.LEFT, padx=8)

        # Confidence slider
        tk.Label(toolbar, text="Conf:", bg="#3c3c3c", fg="white",
                 font=("Segoe UI", 10)).pack(side=tk.LEFT, padx=(16, 2))
        self.conf_var = tk.DoubleVar(value=0.50)
        conf_slider = tk.Scale(toolbar, from_=0.05, to=0.95, resolution=0.05,
                               orient=tk.HORIZONTAL, variable=self.conf_var,
                               bg="#3c3c3c", fg="white", highlightthickness=0,
                               length=120, troughcolor="#555")
        conf_slider.pack(side=tk.LEFT)

        # Status label
        self.status_var = tk.StringVar(value="Ready  -  open an image to begin")
        tk.Label(toolbar, textvariable=self.status_var,
                 bg="#3c3c3c", fg="#aaa", font=("Segoe UI", 10)).pack(side=tk.RIGHT, padx=12)

        # Main content: canvas + sidebar
        body = tk.PanedWindow(self.root, orient=tk.HORIZONTAL, bg="#2b2b2b",
                              sashwidth=4, sashrelief=tk.FLAT)
        body.pack(fill=tk.BOTH, expand=True)

        # Canvas
        canvas_frame = tk.Frame(body, bg="#1e1e1e")
        self.canvas = tk.Canvas(canvas_frame, bg="#1e1e1e", highlightthickness=0)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        body.add(canvas_frame, stretch="always")

        # Sidebar
        sidebar = tk.Frame(body, bg="#2b2b2b", width=260)
        tk.Label(sidebar, text="Detections", bg="#2b2b2b", fg="white",
                 font=("Segoe UI", 12, "bold")).pack(pady=(10, 4))
        self.results_text = tk.Text(sidebar, bg="#1e1e1e", fg="#ddd",
                                    font=("Consolas", 10), wrap=tk.WORD,
                                    state=tk.DISABLED, relief=tk.FLAT,
                                    padx=8, pady=8)
        self.results_text.pack(fill=tk.BOTH, expand=True, padx=4, pady=4)
        body.add(sidebar, stretch="never")

        self.canvas.bind("<Configure>", self._on_resize)
        self._torch = torch

    # ── Actions ──────────────────────────────────────────────────────────

    def _open_image(self):
        path = filedialog.askopenfilename(
            title="Select Image",
            filetypes=[("Images", "*.bmp *.jpg *.jpeg *.png *.tif *.tiff"),
                       ("All files", "*.*")])
        if not path:
            return
        self.current_image_path = path
        self.result_image = None
        self._clear_results()
        self._show_image_from_path(path)
        self.status_var.set(f"Loaded: {os.path.basename(path)}")

    def _predict(self, image_bgr):
        """Run Mask R-CNN prediction on a BGR image."""
        with self._torch.no_grad():
            img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            t = self._torch.as_tensor(img_rgb, dtype=self._torch.float32).permute(2, 0, 1) / 255.0
            t = t.to(self.device)
            outputs = self.model([t])[0]

        conf = self.conf_var.get()
        keep = outputs["scores"] >= conf
        boxes = outputs["boxes"][keep].cpu().numpy()
        scores = outputs["scores"][keep].cpu().numpy()
        labels = outputs["labels"][keep].cpu().numpy()

        if "masks" in outputs and keep.sum() > 0:
            masks = outputs["masks"][keep]
            masks = (masks.squeeze(1) > self.mask_threshold).cpu().numpy().astype(np.uint8)
        else:
            masks = np.zeros((0, image_bgr.shape[0], image_bgr.shape[1]), dtype=np.uint8)

        return boxes, scores, labels, masks

    def _run_inference(self):
        if not self.current_image_path:
            messagebox.showwarning("No image", "Open an image first.")
            return

        self.status_var.set("Running inference ...")
        self.root.update_idletasks()

        img = cv2.imread(self.current_image_path, cv2.IMREAD_COLOR)
        if img is None:
            messagebox.showerror("Error", f"Cannot read image:\n{self.current_image_path}")
            return

        binned = cv2.resize(img, (DST_W, DST_H), interpolation=cv2.INTER_AREA)
        boxes, scores, labels, masks = self._predict(binned)

        # Draw results
        vis = binned.copy()
        colors = [(0, 0, 255), (0, 165, 255), (255, 0, 0), (0, 255, 255), (255, 0, 255)]
        for i in range(len(scores)):
            color = colors[i % len(colors)]
            if i < len(masks):
                mask = masks[i]
                overlay = vis.copy()
                overlay[mask > 0] = color
                vis = cv2.addWeighted(vis, 0.6, overlay, 0.4, 0)
            if i < len(boxes):
                x1, y1, x2, y2 = boxes[i].astype(int)
                cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
                name = CATEGORY_NAMES.get(int(labels[i]), "defect")
                txt = f"{name} {scores[i]:.2f}"
                cv2.putText(vis, txt, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        self.result_image = vis
        self._display_cv_image(vis)

        # Sidebar text
        n = len(scores)
        lines = []
        if n == 0:
            lines.append("No defects detected.")
        else:
            lines.append(f"{n} defect(s) found:\n")
            for i in range(n):
                name = CATEGORY_NAMES.get(int(labels[i]), "defect")
                lines.append(f"  {i + 1}. {name}  ({scores[i]:.1%})")
        self._set_results("\n".join(lines))
        self.status_var.set(f"Done  -  {n} detection(s)")

    def _save_result(self):
        if self.result_image is None:
            messagebox.showwarning("Nothing to save", "Run inference first.")
            return
        path = filedialog.asksaveasfilename(
            title="Save annotated image", defaultextension=".png",
            filetypes=[("PNG", "*.png"), ("JPEG", "*.jpg")])
        if path:
            cv2.imwrite(path, self.result_image)
            self.status_var.set(f"Saved: {os.path.basename(path)}")

    # ── Display helpers ──────────────────────────────────────────────────

    def _show_image_from_path(self, path):
        img = cv2.imread(path, cv2.IMREAD_COLOR)
        if img is None:
            return
        binned = cv2.resize(img, (DST_W, DST_H), interpolation=cv2.INTER_AREA)
        self._display_cv_image(binned)

    def _display_cv_image(self, bgr):
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(rgb)
        cw = max(self.canvas.winfo_width(), 400)
        ch = max(self.canvas.winfo_height(), 300)
        scale = min(cw / pil_img.width, ch / pil_img.height, 1.0)
        pil_img = pil_img.resize((int(pil_img.width * scale), int(pil_img.height * scale)),
                                 Image.LANCZOS)
        self._tk_img = ImageTk.PhotoImage(pil_img)
        self.canvas.delete("all")
        self.canvas.create_image(cw // 2, ch // 2, image=self._tk_img, anchor=tk.CENTER)

    def _on_resize(self, event):
        if self.result_image is not None:
            self._display_cv_image(self.result_image)
        elif self.current_image_path:
            self._show_image_from_path(self.current_image_path)

    def _set_results(self, text):
        self.results_text.config(state=tk.NORMAL)
        self.results_text.delete("1.0", tk.END)
        self.results_text.insert(tk.END, text)
        self.results_text.config(state=tk.DISABLED)

    def _clear_results(self):
        self._set_results("")

    def run(self):
        self.root.mainloop()


def main():
    parser = argparse.ArgumentParser(description="Mask R-CNN Defect Detection GUI")
    parser.add_argument("--model", type=str, default=None,
                        help="Path to best_model.pth (default: auto-find)")
    args = parser.parse_args()

    model_path = args.model or find_best_model()
    if not model_path or not os.path.exists(model_path):
        print("ERROR: No trained model found.")
        print("  Train first:  cd maskrcnn && python run_pipeline.py")
        print("  Or specify:   python inference_gui.py --model path/to/best_model.pth")
        sys.exit(1)

    print(f"Loading model: {model_path}")
    gui = MaskRCNNInferenceGUI(model_path)
    gui.run()


if __name__ == "__main__":
    main()
