@echo off
setlocal

set "PROJECT_ROOT=%~dp0"
set "AI_DIR=%PROJECT_ROOT%AI"
set "PYTHON_EXE=%AI_DIR%\.runtime\python\current\python.exe"

if not exist "%PYTHON_EXE%" (
    echo Lokale Python-Runtime nicht gefunden:
    echo %PYTHON_EXE%
    echo.
    echo Richte Python 3.14 jetzt lokal im KI-Ordner ein. Das kann wegen PyTorch/CUDA dauern.
    powershell -NoProfile -ExecutionPolicy Bypass -File "%AI_DIR%\scripts\install_local_python314.ps1" -TorchBackend cuda13
    if errorlevel 1 (
        echo.
        echo Lokale Python-Runtime konnte nicht eingerichtet werden.
        pause
        exit /b 1
    )
)

cd /d "%AI_DIR%"
"%PYTHON_EXE%" -c "print('ok')" >nul 2>nul
if errorlevel 1 (
    echo Lokale Python-Runtime konnte Code nicht starten:
    echo %PYTHON_EXE%
    echo.
    echo Versuche lokale Runtime-Reparatur...
    powershell -NoProfile -ExecutionPolicy Bypass -File "%AI_DIR%\scripts\install_local_python314.ps1" -TorchBackend cuda13 -Force
    if errorlevel 1 (
        echo.
        echo Reparatur fehlgeschlagen.
        pause
        exit /b 1
    )
    "%PYTHON_EXE%" -c "print('ok')" >nul 2>nul
    if errorlevel 1 (
        echo.
        echo Die lokale Python-Runtime startet nach der Reparatur immer noch nicht.
        pause
        exit /b 1
    )
)

"%PYTHON_EXE%" -c "from aion.gui import run_gui; print('ok')" >nul 2>nul
if errorlevel 1 (
    echo Aion-Paket ist in der lokalen Runtime nicht nutzbar.
    echo Installiere die Projektpakete erneut, ohne Torch/CUDA zu wechseln...
    powershell -NoProfile -ExecutionPolicy Bypass -File "%AI_DIR%\scripts\install_local_python314.ps1" -TorchBackend none
    if errorlevel 1 (
        echo.
        echo Projektpaket-Reparatur fehlgeschlagen.
        pause
        exit /b 1
    )
)

"%PYTHON_EXE%" start_gui.py

if errorlevel 1 (
    echo.
    echo Die GUI wurde mit einem Fehler beendet.
    pause
)
