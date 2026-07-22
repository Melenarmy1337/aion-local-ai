param(
  [string]$PythonVersion = "3.14.5",
  [ValidateSet("cuda13", "cpu", "xpu", "none")]
  [string]$TorchBackend = "cuda13",
  [switch]$Force,
  [switch]$SkipProjectInstall
)

$ErrorActionPreference = "Stop"

& "$PSScriptRoot\install_local_python314.ps1" `
  -PythonVersion $PythonVersion `
  -TorchBackend $TorchBackend `
  -Force:$Force `
  -SkipProjectInstall:$SkipProjectInstall
