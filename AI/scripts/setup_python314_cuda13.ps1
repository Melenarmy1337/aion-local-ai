param(
  [string]$PythonVersion = "3.14.5",
  [switch]$Force
)

$ErrorActionPreference = "Stop"

& "$PSScriptRoot\install_local_python314.ps1" `
  -PythonVersion $PythonVersion `
  -TorchBackend cuda13 `
  -Force:$Force
