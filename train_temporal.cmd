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
if not exist "runs\temporal\latest.pt" if exist "runs\hundred\weights.pt" set "START=--init runs/hundred/weights.pt"
python -m arena train --run runs/temporal --auto-resume %START% --method temporal --opponent both --workers 24 --lanes 6 --width 192 --seconds 6 --level 4 --repeat 4 --seed 1601 --epochs 2 --lr 0.00025 --noise 1.2 --search-lr 0.85 --chunk 16 --replay-games 24 --milestones 8 16 32 --updates 32 %*
if errorlevel 1 goto failed
if "%~1"=="" pause
exit /b 0
:failed
echo See the error above. Check the log under runs if a game stopped.
if "%~1"=="" pause
exit /b 1
