@echo off
cd /d "%~dp0"

call conda activate vr3d_v2
if errorlevel 1 (
    echo Failed to activate Conda environment.
    pause
    exit /b 1
)

python main.py ^
  --system-audio ^
  --audio-gain 0.90 ^
  --audio-gate 0.95 ^
  --aura-intensity 1.00 ^
  --aura-zoom 0.030 ^
  --depth-slice masonry ^
  --depth-preset balanced

pause