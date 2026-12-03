@echo off
rem Mask R-CNN Trainer GUI - uses the "dl" conda environment (PyTorch + CUDA, PySide6, onnxruntime-gpu).
cd /d "%~dp0"
"%USERPROFILE%\anaconda3\envs\dl\python.exe" maskrcnn_gui_app.py
if errorlevel 1 pause
