@echo off
setlocal
cd /d "%~dp0"
echo Edgebench - YOLO11n / Windows x64 / Python 3.12
echo [1] CPU only
echo [2] CPU + NVIDIA CUDA (downloads additional GPU libraries)
choice /C 12 /N /M "Select 1 or 2: "
if errorlevel 3 goto fail
if errorlevel 2 goto gpu
set "MODE=cpu"
set "REQ=requirements.txt"
set "BACKENDS=cpu"
goto setup
:gpu
set "MODE=gpu"
set "REQ=requirements-gpu.txt"
set "BACKENDS=cpu cuda"
:setup
set "VENV=.venv-%MODE%"
set "PY=%VENV%\Scripts\python.exe"
if exist "%PY%" goto install
py -3.12 -m venv "%VENV%"
if not errorlevel 1 goto install
python -c "import sys; sys.exit(sys.version_info[:2] != (3,12))" || goto needpython
python -m venv "%VENV%" || goto fail
:install
if exist "%VENV%\setup-v1.ok" goto models
"%PY%" -m pip install -r "%REQ%" -r requirements-export.txt || goto fail
echo v1 > "%VENV%\setup-v1.ok"
:models
if not exist "models\bus.jpg" goto export
if not exist "models\yolo11n-320.onnx" goto export
if not exist "models\yolo11n-640.onnx" goto export
goto run
:export
"%PY%" prepare.py || goto fail
:run
"%PY%" -m edgebench --backends %BACKENDS% --label "Windows - %MODE%" --open || goto fail
echo Done. Results saved under runs.
pause
exit /b 0
:needpython
echo Please install Python 3.12 x64 with the Windows launcher.
:fail
echo Run stopped. See BASLA.md for troubleshooting.
pause
exit /b 1
