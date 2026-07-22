$ErrorActionPreference = "Stop"

# Alias fuer das pip-only CUDA-13.0 Setup.
# CUDA kommt hier nur ueber PyTorch-Wheels, nicht ueber den Windows CUDA Toolkit Installer.
& "$PSScriptRoot\setup_python314_cuda13.ps1"
