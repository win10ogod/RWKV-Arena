@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONUNBUFFERED=1
if not exist "bin\ik-arena.exe" (
  python build_engine.py
  if errorlevel 1 goto failed
)
set "START="
if not exist "runs\hundred\latest.pt" if exist "runs\default\weights.pt" set "START=--init runs/default/weights.pt"
python -m arena train --run runs/hundred --auto-resume %START% --workers 100 --lanes 20 --width 192 --seconds 20 --chunk 2 --updates 1 --preview --record %*
if errorlevel 1 goto failed
if "%~1"=="" pause
exit /b 0
:failed
echo See the error above. Check the log under runs if a game stopped.
if "%~1"=="" pause
exit /b 1
