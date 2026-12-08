@echo off
setlocal
cd /d "%~dp0"
set "MIP_STORAGE_MODE=local"
if not exist ".venv\Scripts\python.exe" (
  py -3.12 -m venv .venv
  if errorlevel 1 goto setup_error
)
".venv\Scripts\python.exe" -c "import streamlit, altair, numpy, pandas, scipy, skimage, sklearn, PIL, cv2, joblib, torch, torchvision" >nul 2>&1
if errorlevel 1 (
  ".venv\Scripts\python.exe" -m pip install --upgrade pip
  if errorlevel 1 goto setup_error
  ".venv\Scripts\python.exe" -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements_cpu.txt
  if errorlevel 1 goto setup_error
)
".venv\Scripts\python.exe" -m streamlit run "B_final_package\app.py"
goto end
:setup_error
echo Initial setup failed. Install 64-bit Python 3.12 and retry.
pause
:end
endlocal
