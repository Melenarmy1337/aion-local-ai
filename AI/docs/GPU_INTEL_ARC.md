# Intel Arc GPU / XPU

Diese Maschine meldet eine Intel Arc iGPU. Das ist keine CUDA-GPU. CUDA ist NVIDIA-spezifisch; fuer Intel Arc ist der passende PyTorch-Weg `xpu` ueber native PyTorch-XPU-Wheels.

## Lokal verifizierter Stand

Am 2026-05-13 wurde die Projektumgebung auf native Intel-XPU migriert:

Altstand 2026-05-13: Python 3.14.5, Torch 2.9.1+xpu, XPU True,
Intel(R) Arc(TM) Graphics, Treiber 32.0.101.8132.

Ein echter Mini-Trainingslauf auf der iGPU war erfolgreich:

```text
Device: xpu
step=1 loss=5.5279 ... moe_util=1.00
Checkpoint gespeichert: .tmp\checkpoints_xpu_smoke2\latest.pt
```

Der einheitliche Weg:

```powershell
.\aion.bat doctor
.\aion.bat train --device auto --data data/sample.txt
.\aion.bat generate --device auto --checkpoint checkpoints/latest.pt --prompt "Kuenstliche Intelligenz ist"
```

## Setup

```powershell
cd AI
powershell -ExecutionPolicy Bypass -File .\scripts\update_local_python_runtime.ps1 -TorchBackend xpu
```

Das Skript installiert oder aktualisiert die lokale Projekt-Runtime unter
`AI\.runtime\python\current` und ersetzt dort den aktiven Torch-Build durch XPU.

Es wird keine separate venv angelegt. Der Intel-GPU-Betrieb bleibt
in derselben lokalen Python-3.14-Umgebung wie GUI, Training, Prompting und
Quellenaufbereitung.

## GUI

Die PySide6-GUI nutzt die lokale Runtime. Wenn `Device = auto` gewaehlt ist,
nutzt sie die automatisch erkannte Intel Arc XPU. Fuer knappen VRAM kann `auto+cpu` oder
`xpu+cpu` genutzt werden; dann bleiben Accelerator-Teile auf XPU und definierte
Offload-Teile auf CPU. Training und Prompting laufen ueber denselben
Python-Prozesspfad.

Relevante Quellen:

- PyTorch `torch.xpu`: https://docs.pytorch.org/docs/2.9/xpu.html
- PyTorch XPU Support: https://docs.pytorch.org/cppdocs/api/xpu/index.html
- Intel Extension for PyTorch GPUs: https://www.intel.com/content/www/us/en/developer/articles/technical/introducing-intel-extension-for-pytorch-for-gpus.html
- Intel Arc LLM inference with PyTorch: https://www.intel.com/content/www/us/en/developer/articles/technical/llama2-inference-with-pytorch-on-intel-gpus.html
