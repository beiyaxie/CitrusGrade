@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "HF_ENDPOINT=https://hf-mirror.com"
set "HF_HUB_DISABLE_SYMLINKS_WARNING=1"
set "PY=%CITRUS_PYTHON%"
if not defined PY set "PY=D:\AAADevelop\environment\miniconda3\envs\yolov5\python.exe"
if not exist "%PY%" set "PY=python"
"%PY%" -c "import torch, torchvision, timm, PIL, numpy, pandas" >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Python with torch / torchvision / timm not found.
  echo         Set CITRUS_PYTHON to your python.exe, or run: pip install -r requirements.txt
  pause
  exit /b 1
)

echo ============================================================
echo   CitrusGrade - Train 5-fold ConvNeXt-Tiny
echo   Data : 1228 review pack (A/B/C/E, grouped 5-fold)
echo   Note : finished folds are skipped; add --overwrite to retrain
echo ============================================================
echo.
"%PY%" -X utf8 -u scripts\train.py --config configs\convnext_tiny.yaml --folds all %*
echo.
echo Done. Models and reports are in runs\convnext_tiny
pause