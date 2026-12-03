# Deploy tests - new Mask R-CNN model -> ONNX -> RoboViz

## Fixed pipeline: v3 (decided 2026-11-30)

Train and deploy every new model with this pipeline. Change it only after an A/B test like the ones below shows a gain.

| | Setting |
|---|---|
| Model input | 512 x 384. CAM3/CAM4 2048x1536: 4x4 average. CAM1/CAM2 2448x2048: letterboxed to 459x384 with black bars, as RoboViz `ImagePrep.PrepareMaskRcnnInput` does. |
| Network size | `model.min_size` 704, `max_size` 1333. torchvision scales the 512x384 input to 938x704 inside the model; this step is part of the ONNX. |
| Augmentation | h-flip 0.5, v-flip 0.5, random rotation +/-180 on every image, brightness 0.2, contrast 0.4; the same for every camera |
| Training | COCO start weights, batch 4, lr 0.005, 100 epochs max, patience 20, best by F1, train seed 42; split seed 43, validation share 0.2 |
| Export | opset 15; detections below 0.3 dropped, at most 10 kept |
| RoboViz | threshold 0.5; `MinDefectAreaPx` 80 |

Reference settings: `dataset/runs_gui/20261129_132905_se_data_v3_no_gamma/settings.json`.

**Deployed model (since 2026-12-03 evening): v9**, `dataset/runs_gui/20261203_144246_se_data_v9` (this pipeline, data from
`data_config_e.json` = `E:\StandardElastomersData`, v8's data + the 452 labelled 12-01 side views). It is in
`E:\inspection-feature-hardware-trigger\RoboViz\Assets` as `maskrcnn_oring_combined.onnx` (in git, Git LFS),
and in RoboViz Debug / Release and RoboViz.Bench Release. Its comparison with v8 is in that run's `export/se_data_eval_vs_v8`,
the RoboViz.Bench check in `export/bench_v9`. v8 is kept in
`E:\inspection-feature-hardware-trigger_backups\RoboViz\Assets\backup_2026-12-03_before_v9`.
For the next model, set *Keep the split of* to `dataset/gui_datasets/se_data_v9`.

Alternatives tested 2026-11-29/30. Each run used v3's data, split and seeds and changed one thing. Figures are for images none of the models trained on, at threshold 0.5:
- **Camera-aware augmentation (v4).** Top views: flips and 90-degree turns only. Side views: left-right flip and +/-5 degree tilt. Neutral: with the threshold set so both have the same number of false alarms, it finds the same defects. At 0.5 it gives more side-view false alarms. The code was removed.
- **960x720 input from the raw frames, `min_size` 720 (v5).** No gain: 27 vs 26 false alarms of 368 good images, 147 vs 144 of 215 defects. It does not fix the CAM4 bottom-edge false alarms. About 10% slower.
- **Network at 384, no internal upscale (v6).** About 45% faster: 43 vs 74 ms per image, 106 vs 196 ms for 3 cameras. But it finds 36 instead of 42 of 64 CAM2 defects and gives 26 instead of 16 side-view false alarms of 259 good images.

**Adding newly labelled images:** set *Keep the split of* (`dataset.keep_split_from`) to the dataset folder of the deployed model. Its images keep their train / validation split, and only the new images are split. The new validation set then holds no image the deployed model was trained on, so the two models can be compared fairly in step 2.

## Scripts

Three scripts (run from `F:\standard elastomers\yolo_training\maskrcnn`, `conda activate dl`):

| Script | What it answers |
|---|---|
| `deploy_tests/test_onnx_export.py` | Is the .onnx file what RoboViz expects, and does it give the same answers as the PyTorch checkpoint? (pass / fail) |
| `deploy_tests/evaluate_se_data.py` | How do the new and the deployed model do on every camera folder of `G:\se_data`? Also writes the per-image "expected" CSV. |
| `deploy_tests/compare_with_roboviz_bench.py` | Does RoboViz (RoboViz.Bench) decide the same as Python for the same images? |

## 1. Check the exported file

```
python deploy_tests\test_onnx_export.py --onnx <run>\export\<name>.onnx --out <run>\export\onnx_test.json
```
The checkpoint is taken from the model card next to the .onnx. Every line must be PASS:
- **Contract:** one input [batch,3,H,W]; outputs boxes, labels, scores and masks, in that order.
- **Opset:** opset 15, with no RoiAlign-16 attribute.
- **CUDA:** the model runs on CUDA.
- **PyTorch match:** 0 verdict differences against the PyTorch checkpoint on the raw frames of the validation split and of every camera.
- **Export exact:** ONNX on the CPU matches PyTorch to within 0.005.
- **GPU score drift (TF32):** WARN only. On RTX 30xx-class and newer GPUs, ONNX Runtime's CUDA provider uses TF32 maths by default, and RoboViz does too. Scores can then differ from PyTorch by about 0.02–0.04 on a few images. This is not an export error, but a verdict can flip if a score lies within that distance of 0.5. Setting `use_tf32=0` in the CUDA provider options makes the GPU match exactly, at some cost in speed.
- **CPU vs GPU:** 0 verdict differences between CPU and GPU.

## 2. Expected results on all cameras (new vs deployed model)

```
python deploy_tests\evaluate_se_data.py ^
    --model <run>\export\<name>.onnx ^
    --model "E:\inspection-feature-hardware-trigger\RoboViz\Assets\maskrcnn_oring_combined.onnx" ^
    --out-dir <run>\export\se_data_eval
```
`summary.txt` gives the following per model, camera and truth (labelled defect, bad without mask, good):
- how many images are flagged
- train / val / unseen shown separately
- the images on which the two models disagree

Read **val + unseen** only; train images were seen in training. `expected_<name>.csv` is the input for step 3.

**RoboViz runs one Mask R-CNN on CAM1, CAM2, CAM3 and CAM4.** Before replacing the deployed model, compare it with the new one on the false-alarm rate of the good folders of **every camera**. This matters most for cameras the new model was not trained on.

## 3. Same images through RoboViz (RoboViz.Bench)

RoboViz.Bench reads its models from its **own** `bin\...\Assets` folder, so this does not touch the RoboViz app.

```
set BENCH=E:\inspection-feature-hardware-trigger\RoboViz.Bench\bin\Release\net10.0-windows
mkdir %BENCH%\Assets\backup
copy %BENCH%\Assets\maskrcnn_oring_combined*.onnx %BENCH%\Assets\backup\
copy /Y <run>\export\<name>.onnx %BENCH%\Assets\maskrcnn_oring_combined.onnx

rem one run per folder; --data needs cam2, cam3 and cam4 sub-folders (G:\se_data\<model>\<good|bad> has them)
%BENCH%\RoboViz.Bench.exe --data G:\se_data\Model-_1\bad  --model model1 --sets 2000 --warmup 3 --out bench_M1_bad.csv
%BENCH%\RoboViz.Bench.exe --data G:\se_data\Model-_1\good --model model1 --sets 2000 --warmup 3 --out bench_M1_good.csv
%BENCH%\RoboViz.Bench.exe --data G:\se_data\Model_2\bad   --model model2 --sets 2000 --warmup 3 --out bench_M2_bad.csv
%BENCH%\RoboViz.Bench.exe --data G:\se_data\Model_2\good  --model model2 --sets 2000 --warmup 3 --out bench_M2_good.csv

python deploy_tests\compare_with_roboviz_bench.py --bench bench_M1_bad.csv --expected <run>\export\se_data_eval\expected_<name>.csv
(... once per bench CSV)

rem restore the Bench models afterwards
copy /Y %BENCH%\Assets\backup\*.onnx %BENCH%\Assets\
```

Notes:
- **What Bench covers:** it uses CAM2, CAM3 and CAM4, but only as many sets as the smallest of the three folders, minus the 3 warm-up sets. The compare script prints how many images it matched.
- **Geometry rows are left out:** CAM2 rows where RoboViz's geometry check failed (REWORK/REJECT) never use the Mask R-CNN result, so the compare script skips them.
- **Expected differences:** since 2026-12-02 RoboViz shrinks CAM2 with OpenCV INTER_AREA like Python (bit-exact). CAM1 still uses Windows GDI+ bicubic there (no CAM1 verdict differed on 154 good + 21 labelled images), and CAM3/CAM4 round down in RoboViz's 4x4 bin (at most 1 grey level), so a few CAM1 verdicts with scores near 0.5 may differ. (With GDI+ on CAM2, 9 of 76 good Model 1 CAM2 images were flagged by RoboViz only.) The script fails above 3 % disagreement (`--max-mismatch-pct`).
- **Speed:** Bench also prints latency per camera. Compare it with a run of the deployed model.

## 4. Deploying to the RoboViz app (only after 1-3 look good)

Back up `RoboViz\Assets\maskrcnn_oring_combined.onnx`, then copy the new file over it. RoboViz loads exactly this file (since 2026-12-03 it no longer uses a `maskrcnn_oring_combined_op15.onnx` copy). It must be opset 15 or lower, which step 1 checks; otherwise RoiAlign runs on the CPU. RoboViz ignores the class label: any detection with score >= 0.5 is a defect, so a single-class ("defect") model works unchanged.
