# NVIDIA RTX 5070 / CUDA Setup

Fuer eine NVIDIA RTX 5070 ist der richtige Device-Modus:

```powershell
.\aion.bat train --device cuda
```

Voraussetzungen:

- Python 3.14.x
- vorhandener NVIDIA-Treiber
- PyTorch CUDA 13.0 (`cu130`) per pip
- `nvidia-smi` funktioniert im Terminal

Die RTX 5070 ist eine Blackwell-GPU mit Compute Capability 12.0. Fuer dieses Projekt wird CUDA 13 nicht ueber das Windows-CUDA-Toolkit installiert, sondern ueber die PyTorch-pip-Wheels.

## Setup

```powershell
cd AI
powershell -ExecutionPolicy Bypass -File .\scripts\setup_python314_cuda13.ps1
```

Der CUDA-Teil im Setup ist nur pip:

```powershell
.\python.bat -m pip install --upgrade --force-reinstall torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130 --timeout 120 --retries 10
```

Hinweis: PyTorch-CUDA und PyTorch-XPU sind alternative Builds desselben Pakets
`torch`. Dieses CUDA-Setup ersetzt den aktiven Torch-Build in der lokalen
Runtime durch `+cu130`. Danach erkennt `auto` CUDA, wenn `nvidia-smi` und der
NVIDIA-Treiber funktionieren.

Pruefen:

```powershell
.\python.bat --version
nvidia-smi
.\aion.bat doctor
```

Wenn `aion doctor` `CUDA verfuegbar: True` meldet, kann Aion auf der NVIDIA-GPU trainieren.
Wenn CUDA nicht verfuegbar ist, bricht `--device cuda` absichtlich ab, statt heimlich CPU zu verwenden.

Typischer Start:

```powershell
.\aion.bat train --device cuda --vram-fraction 0.75 --cpu-threads 8 --max-steps-per-minute 240
```

Quellen:

- Python 3.14.5 Release: https://www.python.org/downloads/release/python-3145/
- NVIDIA CUDA GPUs: https://developer.nvidia.com/cuda/gpus
- PyTorch Get Started: https://pytorch.org/get-started/locally/
- PyTorch CUDA 13.0 Installationsbefehle: https://pytorch.org/get-started/previous-versions/
- PyTorch CUDA: https://docs.pytorch.org/docs/main/notes/cuda.html
