@echo off
rem Start Oneiro. Extra arguments pass through, e.g.  play.cmd --model 720p --windowed
cd /d "%~dp0"
.venv\Scripts\python -m oneiro %*
