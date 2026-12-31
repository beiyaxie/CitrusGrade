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
echo   CitrusGrade - One-click protocol test
echo   1) detect images: grade + color + diameter, output NDJSON
echo   2) local mock master + sender (TCP 49401, heartbeat)
echo   Input: %TARGET%
echo ============================================================
"%PY%" -X utf8 -u scripts\export_protocol.py --run runs\convnext_tiny --source "%TARGET%" --out outputs\protocol_demo.ndjson --debug-dir outputs\protocol_debug
if errorlevel 1 (
  echo [ERROR] export failed.
  pause
  exit /b 1
)
echo.
echo ---------- mock master + sender demo ----------
"%PY%" -X utf8 -u scripts\mock_sender.py demo --file outputs\protocol_demo.ndjson --port 49401 --idle-seconds 4
echo.
echo Done. NDJSON: outputs\protocol_demo.ndjson  CSV: outputs\protocol_demo.csv
pause