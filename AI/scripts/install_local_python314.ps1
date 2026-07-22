param(
  [string]$PythonVersion = "3.14.5",
  [ValidateSet("cuda13", "cpu", "xpu", "none")]
  [string]$TorchBackend = "cuda13",
  [switch]$Force,
  [switch]$SkipProjectInstall
)

$ErrorActionPreference = "Stop"

$ProjectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot "..")).Path
$RuntimeRoot = Join-Path $ProjectRoot ".runtime\python"
$PythonHome = Join-Path $RuntimeRoot "current"
$PythonExe = Join-Path $PythonHome "python.exe"
$Downloads = Join-Path $ProjectRoot ".runtime\downloads"
$EmbedName = "python-$PythonVersion-embed-amd64.zip"
$EmbedPath = Join-Path $Downloads $EmbedName
$EmbedUrl = "https://www.python.org/ftp/python/$PythonVersion/$EmbedName"
$GetPipPath = Join-Path $Downloads "get-pip.py"
$GetPipUrl = "https://bootstrap.pypa.io/get-pip.py"

function Get-PythonVersionText {
  param([string]$Candidate)
  if (-not (Test-Path -LiteralPath $Candidate)) {
    return $null
  }
  try {
    $Version = & $Candidate -c "import sys; print('.'.join(map(str, sys.version_info[:3])))" 2>$null
    if ($LASTEXITCODE -eq 0) {
      return $Version.Trim()
    }
  } catch {
    return $null
  }
  return $null
}

function Invoke-DownloadFile {
  param(
    [string]$Uri,
    [string]$Destination
  )
  New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Destination) | Out-Null
  if (Test-Path -LiteralPath $Destination) {
    return
  }
  Write-Host "Lade herunter: $Uri"
  try {
    Start-BitsTransfer -Source $Uri -Destination $Destination -RetryInterval 60 -RetryTimeout 86400
  } catch {
    Invoke-WebRequest -Uri $Uri -OutFile $Destination -UseBasicParsing
  }
}

function Invoke-LocalPython {
  param(
    [string]$Description,
    [string[]]$Arguments
  )
  Write-Host $Description
  & $PythonExe @Arguments
  if ($LASTEXITCODE -ne 0) {
    throw "$Description fehlgeschlagen (Code $LASTEXITCODE)."
  }
}

function Install-LocalPython {
  $CurrentVersion = Get-PythonVersionText $PythonExe
  if ($CurrentVersion -eq $PythonVersion -and -not $Force) {
    Write-Host "Lokale Python-Runtime ist bereits aktuell: $PythonExe ($CurrentVersion)"
    return
  }

  if ((Test-Path -LiteralPath $PythonHome) -and ($CurrentVersion -ne $PythonVersion -or $Force)) {
    $Timestamp = Get-Date -Format "yyyyMMdd-HHmmss"
    $Previous = Join-Path $RuntimeRoot "previous-$($CurrentVersion -replace '[^0-9.]','unknown')-$Timestamp"
    Write-Host "Verschiebe alte lokale Python-Runtime nach: $Previous"
    Move-Item -LiteralPath $PythonHome -Destination $Previous -Force
  }

  Invoke-DownloadFile -Uri $EmbedUrl -Destination $EmbedPath
  Write-Host "Entpacke Python embeddable lokal nach: $PythonHome"
  New-Item -ItemType Directory -Force -Path $PythonHome | Out-Null
  Expand-Archive -LiteralPath $EmbedPath -DestinationPath $PythonHome -Force

  $PthFile = Get-ChildItem -LiteralPath $PythonHome -Filter "python*._pth" |
    Select-Object -First 1
  if ($null -ne $PthFile) {
    $PthText = Get-Content -LiteralPath $PthFile.FullName -Raw
    if ($PthText -match "#import site") {
      $PthText = $PthText -replace "#import site", "import site"
    } elseif ($PthText -notmatch "(?m)^import site$") {
      $PthText = $PthText.TrimEnd() + "`r`nimport site`r`n"
    }
    Set-Content -LiteralPath $PthFile.FullName -Value $PthText -Encoding ASCII
  }

  Invoke-DownloadFile -Uri $GetPipUrl -Destination $GetPipPath
  Invoke-LocalPython `
    -Description "Installiere pip in die lokale Python-Runtime." `
    -Arguments @($GetPipPath, "--no-warn-script-location")

  $InstalledVersion = Get-PythonVersionText $PythonExe
  if ($InstalledVersion -ne $PythonVersion) {
    throw "Lokale Python-Version stimmt nicht: erwartet $PythonVersion, bekommen $InstalledVersion"
  }
}

function Install-TorchBackend {
  if ($TorchBackend -eq "none") {
    Write-Host "Torch-Backend-Installation uebersprungen."
    return
  }

  if ($TorchBackend -eq "cuda13") {
    Invoke-LocalPython `
      -Description "Installiere PyTorch CUDA 13 lokal in die Projekt-Runtime." `
      -Arguments @(
        "-m", "pip", "install", "--upgrade", "--force-reinstall",
        "torch", "torchvision", "torchaudio",
        "--index-url", "https://download.pytorch.org/whl/cu130",
        "--timeout", "120", "--retries", "10"
      )
    return
  }

  if ($TorchBackend -eq "xpu") {
    Invoke-LocalPython `
      -Description "Installiere PyTorch XPU lokal in die Projekt-Runtime." `
      -Arguments @(
        "-m", "pip", "install", "--upgrade", "--force-reinstall",
        "torch", "torchvision", "torchaudio",
        "--index-url", "https://download.pytorch.org/whl/xpu",
        "--timeout", "120", "--retries", "10"
      )
    return
  }

  Invoke-LocalPython `
    -Description "Installiere PyTorch CPU lokal in die Projekt-Runtime." `
    -Arguments @(
      "-m", "pip", "install", "--upgrade", "--force-reinstall",
      "torch", "torchvision", "torchaudio",
      "--index-url", "https://download.pytorch.org/whl/cpu",
      "--timeout", "120", "--retries", "10"
    )
}

Set-Location $ProjectRoot
Install-LocalPython

Invoke-LocalPython `
  -Description "Aktualisiere pip, setuptools und wheel." `
  -Arguments @("-m", "pip", "install", "--upgrade", "pip", "setuptools<82", "wheel", "--timeout", "120", "--retries", "10")
Install-TorchBackend

if (-not $SkipProjectInstall) {
  $ProjectSpec = ".[dev]"
  if ($TorchBackend -eq "cuda13") {
    $ProjectSpec = ".[dev,cuda]"
  }
  Invoke-LocalPython `
    -Description "Installiere Aion-Projektpakete lokal: $ProjectSpec" `
    -Arguments @("-m", "pip", "install", "-e", $ProjectSpec, "--timeout", "120", "--retries", "10")
}

$RuntimeInfo = Join-Path $RuntimeRoot "README_RUNTIME.txt"
@"
Aion lokale Python-Runtime
==========================
Python: $PythonVersion
Backend: $TorchBackend
PythonExe: $PythonExe

Diese Runtime liegt absichtlich im Projektordner und wird nicht in Git getrackt.
Update-Beispiel:
powershell -ExecutionPolicy Bypass -File .\scripts\update_local_python_runtime.ps1 -PythonVersion 3.14.6 -TorchBackend cuda13
"@ | Set-Content -LiteralPath $RuntimeInfo -Encoding UTF8

Invoke-LocalPython `
  -Description "Pruefe die lokale Aion-Runtime." `
  -Arguments @("-m", "aion.cli", "doctor")
