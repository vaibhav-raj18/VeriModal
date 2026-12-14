@echo off
cd /d "%~dp0"
call venv\Scripts\activate.bat || (echo Run setup_windows.bat first. & exit /b 1)
python app.py
