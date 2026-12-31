@echo off
cd /d "%~dp0"

call conda activate vr3d_v2
if errorlevel 1 (
    echo Failed to activate Conda environment.
    pause
    exit /b 1
)

python main.py ^
  --seat-lock ^
  --no-xbox ^
  --no-dashboard ^
  --depth-slice full

pause