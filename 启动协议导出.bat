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
"%PY%" -c "import torch, torchvision, timm, PIL, numpy, pandas, cv2" >nul 2>nul
if errorlevel 1 (
  echo [ERROR] Python with torch / torchvision / timm / opencv not found.
  echo         Set CITRUS_PYTHON to your python.exe, or run: pip install -r requirements.txt
  pause
  exit /b 1
)

set "TARGET=%~1"
if not defined TARGET set /p "TARGET=Drag one image or a folder here, then press Enter: "
set "TARGET=%TARGET:"=%"

echo ============================================================
echo   CitrusGrade - Protocol export (grade + color + diameter)
echo   Input: %TARGET%
echo ============================================================
"%PY%" -X utf8 -u scripts\export_protocol.py --run runs\convnext_tiny --source "%TARGET%" --debug-dir outputs\protocol_debug
echo.
echo NDJSON + CSV saved to outputs folder; overlays in outputs\protocol_debug
pause