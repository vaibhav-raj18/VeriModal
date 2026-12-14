@echo off
REM One-time setup for the VeriModal backend on Windows (CPU only).
REM Requires Python 3.10-3.13 and FFmpeg on PATH (see README).
cd /d "%~dp0"
if not exist venv (
  python -m venv venv || goto :error
)
call venv\Scripts\activate.bat || goto :error
python -m pip install --upgrade pip || goto :error
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu || goto :error
pip install -r requirements-dev.txt || goto :error
echo.
echo Installing the OPTIONAL MTCNN face detector (a failure here is not fatal)...
pip install -r requirements-mtcnn.txt && pip install --no-deps facenet-pytorch==2.6.0 || echo [WARN] MTCNN not installed. The OpenCV Haar fallback will be used.
echo.
echo Setup finished. Next:
echo   1. python scripts\reconstruct_checkpoint.py   (rebuilds models\xception_model.pt from ..\model_parts)
echo   2. python scripts\check_environment.py
echo   3. run_backend.bat
exit /b 0
:error
echo.
echo Setup failed. See the message above and the Troubleshooting section of the README.
exit /b 1
