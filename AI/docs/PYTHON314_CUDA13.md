# Python 3.14 und CUDA 13

Stand: 2026-05-21

## Zielversionen

- Python: 3.14.x. Primaerer Projektpfad ist jetzt `AI\.runtime\python\current\python.exe`.
- NVIDIA GPU: GeForce RTX 5070, Blackwell, Compute Capability 12.0.
- CUDA per pip: PyTorch-Wheels mit `cu130`.
- Kein Windows-CUDA-Toolkit-Installer und kein `nvcc`.

## Warum cu130?

Dieses Projekt soll CUDA 13 nutzen, aber kein Windows-CUDA-Toolkit installieren. Dafuer ist der PyTorch-pip-Index `cu130` der passende CUDA-13-Weg:

```powershell
python -m pip install --upgrade --force-reinstall torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130 --timeout 120 --retries 10
```

Das installiert CUDA-Laufzeitbibliotheken als Python-Pakete passend zu PyTorch. Es installiert kein `nvcc` und keinen systemweiten CUDA Toolkit.

Wichtig: PyTorch-CUDA (`+cu130`) und PyTorch-XPU (`+xpu`) sind alternative Builds
desselben Pakets `torch`. In einer Runtime ist immer genau ein Torch-Build
aktiv. Dieses Setup wechselt den aktiven Torch-Build auf CUDA, sobald die
RTX/CUDA-Umgebung genutzt werden soll.

## Installation

1. Ein NVIDIA-Treiber muss bereits vorhanden sein, sonst kann Windows die RTX 5070 nicht fuer CUDA bereitstellen.
2. Das Projekt laedt das offizielle Python-Embeddable-ZIP lokal nach `AI\.runtime\python\current`.
3. Danach werden PyTorch CUDA 13 und die Aion-Pakete per pip in diese lokale Runtime installiert:

```powershell
cd AI
powershell -ExecutionPolicy Bypass -File .\scripts\install_local_python314.ps1 -PythonVersion 3.14.5 -TorchBackend cuda13
```

Kompatibilitaetsalias:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup_python314_cuda13.ps1
```

Update spaeter, z.B. auf Python 3.14.6:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\update_local_python_runtime.ps1 -PythonVersion 3.14.6 -TorchBackend cuda13
```

## Pruefen

```powershell
.\python.bat --version
nvidia-smi
.\aion.bat doctor
```

```powershell
.\python.bat -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Keine CUDA GPU')"
```

## Wichtiger Hinweis

Das Setup nutzt explizit die lokale Python-3.14-Runtime im Projektordner, damit
die Projektumgebung unabhaengig vom globalen `python` im PATH und unabhaengig
von Windows-Benutzerpfaden startet.

Der CUDA-13-Wheel fuer PyTorch ist sehr gross. Wenn der Download durch die Verbindung abbricht, das Setup einfach erneut starten.
