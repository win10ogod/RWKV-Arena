@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONUNBUFFERED=1
if not exist "bin\ik-arena.exe" (
  python build_engine.py
  if errorlevel 1 goto failed
)
set "WEIGHTS=runs/temporal/weights.pt"
if exist "runs\temporal\selected.pt" set "WEIGHTS=runs/temporal/selected.pt"
if "%~1"=="" echo You control P2 with your usual P1 keys. The model controls P1.
python -m arena play --opponent human-p2 --weights %WEIGHTS% %*
if errorlevel 1 goto failed
if "%~1"=="" pause
exit /b 0
:failed
echo See the error above. Check the log under runs if a game stopped.
if "%~1"=="" pause
exit /b 1
