@echo off
setlocal

set "AI_DIR=%~dp0"
set "PYTHON_EXE=%AI_DIR%.runtime\python\current\python.exe"

if not exist "%PYTHON_EXE%" (
    echo Lokale Python-Runtime fehlt. Richte sie jetzt im Projektordner ein...
    powershell -NoProfile -ExecutionPolicy Bypass -File "%AI_DIR%scripts\install_local_python314.ps1" -TorchBackend cuda13
    if errorlevel 1 exit /b 1
)

"%PYTHON_EXE%" %*
