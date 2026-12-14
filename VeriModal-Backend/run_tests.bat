@echo off
REM Runs the automated backend tests (needs FFmpeg on PATH).
REM Optional: set VERIMODAL_TEST_FACE_FRAMES to a folder of frame_001.jpg... images containing faces
REM to also run the face-pipeline tests.
cd /d "%~dp0"
call venv\Scripts\activate.bat || (echo Run setup_windows.bat first. & exit /b 1)
python -m pytest tests -v
