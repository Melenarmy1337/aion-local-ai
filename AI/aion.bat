@echo off
setlocal

set "AI_DIR=%~dp0"
set "PYTHON_EXE=%AI_DIR%.runtime\python\current\python.exe"

if not exist "%PYTHON_EXE%" (
    echo Lokale Python-Runtime fehlt. Richte sie jetzt im Projektordner ein...
    powershell -NoProfile -ExecutionPolicy Bypass -File "%AI_DIR%scripts\install_local_python314.ps1" -TorchBackend cuda13
    if errorlevel 1 exit /b 1
)

cd /d "%AI_DIR%"
"%PYTHON_EXE%" -c "import aion.cli" >nul 2>nul
if errorlevel 1 (
    echo Aion-Paket fehlt in der lokalen Runtime. Repariere Projektpakete...
    powershell -NoProfile -ExecutionPolicy Bypass -File "%AI_DIR%scripts\install_local_python314.ps1" -TorchBackend none
    if errorlevel 1 exit /b 1
)

"%PYTHON_EXE%" -m aion.cli %*
