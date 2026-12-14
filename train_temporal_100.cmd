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
if exist "runs\hundred\weights.pt" set "START=--init runs/hundred/weights.pt"
if exist "runs\temporal\selected.pt" set "START=--init runs/temporal/selected.pt"
if exist "runs\temporal-100\latest.pt" set "START="
python -m arena train --run runs/temporal-100 --auto-resume %START% --method temporal --opponent self --workers 100 --lanes 20 --width 192 --seconds 20 --chunk 16 --replay-games 8 --updates 1 --preview --record %*
if errorlevel 1 goto failed
if "%~1"=="" pause
exit /b 0
:failed
echo See the error above. Check the log under runs if a game stopped.
if "%~1"=="" pause
exit /b 1
