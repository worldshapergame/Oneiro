@echo off
rem One-time setup: Python venv, PyTorch (CUDA 12.8), world_engine, dream model weights.
setlocal
cd /d "%~dp0"
if not exist .venv\Scripts\python.exe (
  py -3.12 -m venv .venv 2>nul || python -m venv .venv || goto :fail
)
.venv\Scripts\python -m pip install -U pip || goto :fail
.venv\Scripts\python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128 || goto :fail
.venv\Scripts\python -m pip install -r requirements.txt || goto :fail
.venv\Scripts\python -m oneiro.fetch || goto :fail
echo.
echo Oneiro is ready. Run play.cmd
exit /b 0
:fail
echo Setup failed - see the messages above.
exit /b 1
