# AMD Radeon / ROCm-HIP

Stand: 2026-05-21

## Kurzfassung

Aion unterstuetzt AMD-GPUs ueber den PyTorch-ROCm/HIP-Weg, sobald die lokale
Python-Runtime einen passenden ROCm/HIP-PyTorch-Build hat und PyTorch die AMD-GPU
wirklich sieht. In PyTorch erscheint ROCm/HIP nicht als `torch.amd`, sondern
ueber die CUDA-kompatible API: `torch.cuda.is_available()`,
`torch.version.hip` und Devices wie `cuda:0`.

Deshalb zeigt die GUI AMD-Hardware erst dann als konkreten Eintrag wie
`AMD ... (AMD ROCm/HIP, cuda:0)`, wenn PyTorch sie auch wirklich fuer Tensoren
nutzen kann. Ein Windows-Hardwareeintrag wie `AMD Radeon(TM) Graphics` allein
reicht nicht.

## Was die Quellen sagen

- PyTorchs Installationsseite beschreibt GPU-Verifikation ueber echte
  Tensorproben und `torch.cuda.is_available()`. Fuer ROCm gilt in PyTorch die
  gleiche Python-API-Semantik wie fuer CUDA.
- AMDs aktuelle ROCm-on-Radeon/Ryzen-Dokumentation nennt fuer Windows 11 eine
  eingeschraenkte PyTorch-on-Windows-Matrix. Fuer ROCm 7.2.1/PyTorch 2.9.1 wird
  dort Python 3.12 genannt und es werden bestimmte Ryzen-AI-Architekturen
  aufgefuehrt. AMD weist ausserdem darauf hin, dass auf Windows nicht der ganze
  ROCm-Stack unterstuetzt ist.
- AMDs Windows-PIP-Anleitung fuer ROCm-PyTorch prueft ebenfalls ueber
  `torch.cuda.is_available()`, `torch.cuda.get_device_name(0)` und
  `torch.utils.collect_env`.
- Unter Linux verweist AMD fuer ROCm-Wheels auf die PyTorch-Matrix und auf
  Systemanforderungen; bei Spezialfaellen kann ein Quellbuild mit passender
  `PYTORCH_ROCM_ARCH` noetig sein.

## Umsetzung in Aion

- `aion.hardware` erkennt `torch.version.hip`.
- `aion doctor` und der GUI-Hardwarestatus zeigen `HIP Build`.
- Wenn ein ROCm/HIP-Build aktiv ist und `torch.cuda.is_available()` wahr ist,
  erzeugt die GUI konkrete Eintraege wie `cuda:0` mit Backendlabel
  `AMD ROCm/HIP`.
- Wenn kein HIP-Build aktiv ist, meldet Aion klar, dass AMD Radeon/iGPU im
  Windows-Hardwarestatus noch kein PyTorch-Training bedeutet.
- Training und Prompting akzeptieren konkrete Devices wie `cuda:0`,
  `cuda:0+cpu`, `xpu:0` und `xpu:0+cpu`.

## Was der PC-Log bedeutet

Der Log vom PC zeigt:

```text
Torch: 2.9.1+xpu
CUDA verfuegbar: False
XPU verfuegbar: False
GPU: AMD Radeon(TM) Graphics
GPU: NVIDIA GeForce RTX 5070
```

Das heisst: Windows sieht AMD iGPU und NVIDIA GPU, aber der installierte
PyTorch-Build ist Intel-XPU und sieht weder XPU noch CUDA/HIP als nutzbares
Device. Aion darf dann nicht behaupten, auf AMD oder NVIDIA zu trainieren. Die
GUI zeigt diese Hardware erst als Trainingsauswahl, wenn der aktive PyTorch-
Build sie mit echter Tensorprobe bereitstellt.

## Quellen

- PyTorch Get Started: https://pytorch.org/get-started/locally/
- AMD ROCm Windows Support Matrix: https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityryz/windows/windows_compatibility.html
- AMD ROCm PyTorch via PIP on Windows: https://rocm.docs.amd.com/projects/radeon-ryzen/en/docs-6.4.4/docs/install/installrad/windows/install-pytorch.html
- AMD ROCm PyTorch Installation on Linux: https://rocm.docs.amd.com/projects/install-on-linux/en/docs-7.2.3/install/3rd-party/pytorch-install.html
