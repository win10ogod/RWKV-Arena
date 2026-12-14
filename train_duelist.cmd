@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONUNBUFFERED=1
if not exist "bin\ik-arena.exe" (
  python build_engine.py
  if errorlevel 1 goto failed
)
set "OUT=runs/duelist"
if exist "runs\duelist" set "OUT=runs/duelist-%RANDOM%-%RANDOM%"
python train_duelist.py --refine --out "%OUT%" %*
if errorlevel 1 goto failed
if "%~1"=="" pause
exit /b 0
:failed
echo See the error above. Check the log under runs if a game stopped.
if "%~1"=="" pause
exit /b 1
