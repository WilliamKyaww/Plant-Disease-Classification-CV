@echo off
setlocal

cd /d "%~dp0"

rem Historical protocol-v1 runner. It rewrites the frozen split v1 and the
rem historical artefacts under results\, so it is disabled by default.
if "%PHASE1_ALLOW_OVERWRITE%"=="1" goto :run
echo run_phase1.bat is the historical protocol-v1 runner and is disabled.
echo It would rewrite the frozen split v1 and historical artefacts under results\.
echo New work uses protocol v2: see AGENTS.md and STATE.md.
echo To run it anyway, set PHASE1_ALLOW_OVERWRITE=1 first.
exit /b 2

:run

echo [1/6] Running integrity checks and writing JSON/TXT artifacts with Python 3.13...
py -3.13 -m src.integrity_report --allow-overwrite-historical
if errorlevel 1 goto :fail

echo [2/6] Generating frozen splits with Python 3.13...
py -3.13 -m src.prepare_splits --allow-overwrite-v1
if errorlevel 1 goto :fail

echo [3/6] Running minimal tests with Python 3.13...
py -3.13 -m unittest discover -s tests -v
if errorlevel 1 goto :fail

echo [4/6] Running script-based baseline smoke training (15-class)...
py -3.13 -m src.run_baseline_smoke --epochs 1 --batch-size 32 --max-train 128 --max-val 64 --max-test 64
if errorlevel 1 goto :fail

echo [5/6] Running Colab path sanity smoke report...
py -3.13 -m src.colab_smoke --repo-main .
if errorlevel 1 goto :fail

echo [6/6] Running baseline repeat-run stability check...
py -3.13 -m src.stability_check --seeds 41,42,43 --epochs 1 --batch-size 32 --max-train 128 --max-val 64 --max-test 64
if errorlevel 1 goto :fail

echo.
echo Phase 1 runner completed successfully.
exit /b 0

:fail
echo.
echo Phase 1 runner failed.
exit /b 1
