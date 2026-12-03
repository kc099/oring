# Mask R-CNN Trainer GUI

**Status: implemented and tested** (see section 7 for exactly what was and was not tested).

A desktop app to **build the dataset, train, test and export** the Mask R-CNN defect model that RoboViz uses
(`maskrcnn_oring_combined.onnx`), with **every setting editable in the window** and saved to a settings file.

**Scope: Mask R-CNN only.** Only the look and layout come from the Aptar Pharma trainer
(`F:\lohith\Aptar_pharma\VisionInspection\model_training\Train\patchcore_gui_app.py`); none of its code or pipeline is used.
The training pipeline in this app is the Mask R-CNN pipeline that produced the current RoboViz model. The labeling tool
(`F:\standard elastomers\image_segmentation_labeler_gui.py`) is **not modified**; the app only starts it from a button.

---

## 0. Changes of 2026-11-27 (supersede the text below where they differ)

1. **New data from `data_config.json`** (`data_config.py`). Layout `<root>/<model>/good|bad/<CAM>/<date>/*.bmp` with masks
   in `<root>/<model>/masks/`. For each model you list the CAM folders to use for `good` and for `bad` (and optionally the
   dates). Set the file under Dataset > *Data config (se_data)*; its folders are read after the Sources table. Folder names
   must match exactly (`Model-_1`, `Model_2`); a wrong name stops the scan with the list of names that exist. Output
   files are named `<tag>_<good|bad>_<date>_<name>.png`, so equal names in two models or on two dates never collide.
2. **A bad image without a mask is no longer trained as good.** Role *Defect* (every `bad` folder, and the old
   `binned/model1defect*`, `binned/notok*` rows): an unlabelled image is **skipped** and listed in the scan and in
   `build_info.json` (`skipped_files`). Role *Good* with a mask: setting *Image in a Good folder that has a mask*
   (default: skip). Role *Mixed*: unchanged (no mask = good), with a warning. The Test tab no longer counts an unlabelled
   image in a bad source folder as good (its truth is "unknown"). Consequence: rebuilding the old nine-source dataset now
   drops the unlabelled `model1defect` / `notok` images, so it is no longer byte-identical to the deployed model's data.
3. **Fresh start is explicit.** Model > *Start weights*: `coco` (default, fresh), `imagenet` (fresh, backbone only) or
   `checkpoint` (fine-tune from the file given). Old settings files with *Fine-tune from checkpoint* filled in now start
   fresh. *Start training* always makes a new run folder and never reads the resume box; a run folder that already holds
   a training is refused unless you Resume. *Rebuild the dataset first* is on by default.

## 1. Start it

```
conda activate dl
python "F:\standard elastomers\yolo_training\maskrcnn\maskrcnn_gui_app.py"
```
or double-click `run_trainer_gui.bat` in the same folder. It uses the existing conda env `dl` (PyTorch 2.8 + CUDA 12.6,
torchvision 0.23, PySide6 6.9, onnxruntime-gpu); nothing to install.

Command line (same pipeline, same settings file, no window):
```
python train_headless.py --settings trainer_settings.json --steps build,train,export
                         [--run-dir DIR] [--resume latest.pth] [--set train.epochs=50 --set model.trainable_backbone_layers=2]
```

## 2. Where everything is

All files live next to the training code they drive: `F:\standard elastomers\yolo_training\maskrcnn\`

| File | Role |
|---|---|
| `maskrcnn_gui_app.py` | The window (PySide6). Launch this. |
| `trainer_settings.py` | One dataclass tree with **all** settings (label, tooltip, limits per field; the forms are generated from it). JSON load/save. Defaults reproduce the deployed model. |
| `trainer_common.py` | Label files, class mapping, image-fitting transform, drawing. No torch. |
| `trainer_data.py` | Scan sources, build the COCO dataset (no torch). |
| `trainer_train.py` | Model builder, dataset class, augmentation, training loop. |
| `trainer_eval.py` | Predictors for `.pth` **and** `.onnx`, evaluation / compare, ONNX export + verification. |
| `trainer_workers.py` | Background threads and the process runner (GUI side). |
| `trainer_widgets.py` | Form generator, sources table, charts, image view. |
| `train_headless.py` | Command-line runner; the GUI starts it as a separate process for build / train / export. |
| `run_trainer_gui.bat` | Double-click launcher. |
| `trainer_settings.json` | Last-used settings (written on close and before each run). |
| `trainer_profiles\*.json` | Named profiles ("Save as…" in the window). |
| **unchanged:** `config.py, train.py, dataset.py, utils.py, preprocess_to_coco.py, inference*.py, run_pipeline.py` | Still work exactly as before. |

Outputs (nothing under the original `dataset\annotations|images|checkpoints` is ever written):
```
dataset\gui_datasets\<dataset name>\        images\train|val\*.png, annotations\train.json|val.json,
                                            manifest.json (source of every image), build_info.json
dataset\runs_gui\<yyyyMMdd_HHmmss>_<name>\  settings.json   (exact settings used)
                                            dataset_ref\    (copy of the annotations trained on)
                                            checkpoints\best_model.pth, latest.pth
                                            history.json    (every epoch; continues after Stop / Resume)
                                            train.log, export\<name>.onnx + <name>_card.json
```
A dataset folder is only ever replaced if it was created by this tool (marker file); any other non-empty folder is refused.

## 3. The four tabs

- **Dataset** - editable table of source folders (image folder, label folder, *Stretch* or *Letterbox* fit, role). **Scan**
  counts images / labels and lists problems, writes nothing. **Build dataset** writes the COCO set. Click any scanned image
  to see it at model size (512x384) with its label polygons. *Open labeling tool* starts the existing labeler.
- **Train** - run name, all training settings, model, augmentation (with **Preview augmentations**), Start / Resume.
  Live loss and precision / recall / F1 charts, ETA, GPU memory. **Stop** saves `latest.pth` and exits cleanly; Resume
  continues the same run folder and history.
- **Test** - Model A (`.pth` or `.onnx`), optional Model B to compare. **Single image** or **Batch** on the dataset's
  validation split or any folder (truth from label files / all good / all defective / unknown). Precision, recall, F1,
  per-class "labelled defects found", per-source table, click any row to see the image with masks and the green label
  outline, filter to errors or to images where A and B disagree, export CSV.
- **Export** - checkpoint -> ONNX at opset 15 by default (RoiAlign then runs on the GPU in RoboViz), checked against
  PyTorch on sample images, speed test, `_card.json` with everything needed to reproduce the file.

Every setting has a tooltip. "Settings profile" saves / loads all settings under a name; **Reset** returns to the values that
reproduce the current model.

## 4. Decisions taken (defaults - all changeable in the window)

1. **Top-view preprocessing:** default is today's (stretch to 512x384) so the current model is reproducible. A per-source
   *Letterbox* option exists to train on full top-view frames the way RoboViz actually feeds them (see 6.1).
2. **Classes:** the 4 current classes (cut, deformation, hole, tear); a *Single 'defect' class* switch merges them.
3. **Copy to RoboViz:** no automatic deploy. *Also copy the .onnx to folder* is optional, empty by default and never overwrites.
4. **Location:** this folder, as requested.

## 5. Deploying a new model to RoboViz (manual, on purpose)

RoboViz loads `Assets\maskrcnn_oring_combined.onnx` (since 2026-12-03 it no longer uses a `maskrcnn_oring_combined_op15.onnx`
copy). Back it up, copy the new export over it, then run `RoboViz.Bench` and compare verdicts with the old model before using
it on the line. The same notes are written into the export's `_card.json`.

## 6. Findings about the data and the deployed model

1. **Top views are fed differently in training and in RoboViz.** Training used tight crops around the O-ring
   (`binning_pipeline\bin_and_crop.py`), stretched to 512x384. RoboViz sends the whole 2448x2048 frame shrunk with black
   bars, so the ring is about half the size and a different shape. Side views (CAM3/CAM4) match. This probably explains why
   CAM2 scores sit close to the 0.5 threshold. The Test tab can show both preprocessings; Letterbox training is the experiment.
2. **58 of 125 `model1defect` and 69 of 130 `notok` images have no label file**, so they are trained as GOOD examples
   (also 3 each in `model1defect2` / `notok2`). If any of them are really defective, they teach the model the wrong thing.
   Scan lists this per source.
3. **Label names:** 24 polygons are the legacy `defect` and 1 is `foreign_object`; neither is in the class list, so both were
   mapped to class 1 (`cut`). Scan flags them; the policy is a setting.
4. **Duplicates:** `model1defect3` and `notok3` hold only images whose names already exist in `model1defect2` / `notok2`
   (102 skipped); their own label files are therefore unused.
5. **The deployed `maskrcnn_oring_combined.onnx` is not a re-export of either checkpoint now in `dataset\checkpoints`.**
   In exact FP32 on CPU its scores differ from `best_model.pth` (epoch 39) by up to 0.021 (mean 0.0065) and from `latest.pth`
   (epoch 49) by up to 0.046, whereas a true re-export differs by about 0.0003. On the 195 validation images the two give
   the **same verdicts** (identical TP / FP / FN / TN), so it is very close to epoch 39, but its exact source checkpoint is unknown.
6. Current model on its validation split (image level, score >= 0.5): TP 90, FP 10, FN 7, TN 88 -> precision 0.900,
   recall 0.928. Per labelled defect (mask overlap >= 0.3): cut 19/30, deformation 44/80, hole 13/17, tear 42/58.

## 7. What was verified

| Check | Result |
|---|---|
| Rebuild the dataset with default settings | **byte-identical** `train.json` / `val.json` (1,757 / 195 images, 1,916 polygons) |
| Test tab on the current `best_model.pth`, validation split | reproduces TP 90 / FP 10 / FN 7 / TN 88 exactly |
| Export `best_model.pth` at opset 15 (direct) | 4 s, 0 RoiAlign-16 attributes, 0 detection-count mismatches vs PyTorch, ~100 ms / image on the GPU; same verdicts as the deployed op15 file on all 195 images |
| Training through the GUI (24-image subset, 3 epochs) | loss falls 2.3 -> 0.7, charts / ETA / progress update |
| Stop, then Resume (GUI and command line) | exit code 3, `latest.pth` saved, history continuous 1..5 |
| Cancelled dataset build, then rebuild | recovers; a foreign folder is refused and left untouched |
| Compare two models (new `.pth` vs deployed `.onnx`) | table, filter and click-through work |
| Letterbox fit | polygon-vs-image overlap 0.992 (same as stretch); 2448x2048 -> 26 px bars, identical to RoboViz's geometry |
| Fine-tune from the current checkpoint | starts at train loss 0.50 (COCO start: 2.3), P 0.88 / R 1.0 on the 12-image subset |
| Mask R-CNN v1 and v2 builders | both build and run a forward pass with a smaller internal size (no weights downloaded) |
| Windows quirk found and handled | PyTorch must be imported before onnxruntime-gpu or its cuDNN fails to load (`WinError 127`); done in the app |

**Not tested:** a full-length training (expect about 256 s per epoch on this PC's RTX 3060 - the mean of the original log - so
roughly 3 hours for 40 epochs); training v2 with COCO weights (its weight file is not cached here, so it would be downloaded
on first use); the *Open labeling tool* button was not clicked (the script path exists and the script was not touched); the
GUI was exercised on this PC only, in a window parked off-screen.

## 8. Known limits

- Mask R-CNN v2 is offered but untested in RoboViz.
- The Test tab's raw-image preprocessing matches RoboViz bit-exactly for CAM2 (both OpenCV INTER_AREA since 2026-12-02). CAM1
  is **not bit-exact**: RoboViz still resizes it with Windows GDI+ bicubic (no CAM1 verdict differed in a 2026-12-02 test).
  Side views differ by at most 1 grey level (RoboViz's 4x4 bin rounds down). The final check of any new model is `RoboViz.Bench`.
- Checkpoints are read with `torch.load(weights_only=False)` (they hold the optimizer state); only open checkpoint files you trust.
