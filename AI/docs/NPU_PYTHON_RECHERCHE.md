# NPU Python Recherche

Stand: 2026-05-22

Ziel: pruefen, wie die im Prozessor verbaute NPU spaeter aus Python nutzbar
werden kann, ohne jetzt schon einen falschen Trainingsschalter einzubauen.

## Kurzfazit

- PyTorch-XPU ist der richtige Weg fuer Intel-Grafiktraining, nicht fuer die
  NPU. Die PyTorch-Doku beschreibt Intel GPU/XPU fuer Training und Inference.
- Fuer Intel NPU ist OpenVINO aktuell der serioese Hauptpfad. OpenVINO kann
  Modelle fuer `"NPU"` kompilieren und ausfuehren, benoetigt aber den passenden
  NPU-Treiber und ist auf Inference ausgelegt.
- ONNX Runtime kann ueber den OpenVINO Execution Provider ONNX-Modelle auf
  CPU, GPU und NPU ausfuehren. Das ist ebenfalls ein Inference-/Deployment-Pfad.
- Die fruehere `intel-npu-acceleration-library` ist archiviert und verweist
  selbst auf OpenVINO/OpenVINO GenAI als Nachfolgeweg.
- Training unseres PyTorch-MoE-Modells direkt auf der NPU ist nach aktuellem
  Stand nicht der passende erste Schritt. Sinnvoller ist: in PyTorch auf
  CPU/CUDA/XPU trainieren, danach fuer NPU-Inference exportieren/konvertieren.

## Quellen

- OpenVINO 2025 NPU Device: NPU ist fuer Intel Core Ultra, braucht NPU-Treiber
  und wird per `core.compile_model(model, "NPU")` fuer Inference genutzt.
  Quelle: https://docs.openvino.ai/2025/openvino-workflow/running-inference/inference-devices-and-modes/npu-device.html
- OpenVINO Automatic Device Selection: NPU ist nicht in der Default-Prioritaet;
  fuer Inference muss sie explizit gewaehlt werden.
  Quelle: https://docs.openvino.ai/2025/openvino-workflow/running-inference/inference-devices-and-modes/auto-device-selection.html
- OpenVINO Python Core API: `Core.available_devices` kann Devices wie `CPU`,
  `GPU.0`, `GPU.1`, `NPU` melden.
  Quelle: https://docs.openvino.ai/2025/api/ie_python_api/_autosummary/openvino.Core.html
- ONNX Runtime OpenVINO Execution Provider: `onnxruntime-openvino` beschleunigt
  ONNX-Modelle auf Intel CPU, GPU und NPU; `device_type` kann `CPU`, `NPU`,
  `GPU`, `AUTO`, `MULTI` usw. sein.
  Quelle: https://onnxruntime.ai/docs/execution-providers/OpenVINO-ExecutionProvider.html
- ONNX Runtime Execution Providers: Execution Provider fuehren passende
  Subgraphen auf Spezialhardware wie GPU/FPGA/NPU aus.
  Quelle: https://onnxruntime.ai/docs/execution-providers/
- PyTorch Intel GPU/XPU: Intel GPU/XPU unterstuetzt Training und Inference;
  Verfuegbarkeit wird mit `torch.xpu.is_available()` geprueft.
  Quelle: https://docs.pytorch.org/docs/2.8/notes/get_start_xpu.html
- Intel NPU Acceleration Library: Repository ist archiviert und empfiehlt
  OpenVINO/OpenVINO GenAI fuer kuenftige NPU-Nutzung.
  Quelle: https://github.com/intel/intel-npu-acceleration-library

## Vorschlag fuer spaetere Umsetzung

1. NPU-Erkennung separat einbauen:
   `openvino.Core().available_devices` pruefen und `NPU` im Status-Tab melden.
2. Zuerst nur Inference unterstuetzen:
   ein trainiertes Modell nach ONNX/OpenVINO exportieren und mit OpenVINO auf
   `NPU` laden.
3. Statische Shapes beruecksichtigen:
   OpenVINO-NPU ist bei dynamischen LLM-Formen sensibel; wir brauchen feste
   Exportprofile fuer Kontextlaenge und Batchgroesse.
4. GUI spaeter erweitern:
   NPU als separaten Benutzungs-/Inference-Schalter aktivieren, nicht als
   Trainingsbackend, solange PyTorch-Training darauf nicht belastbar ist.
5. Tests:
   NPU-Pfad muss `NPU` nur anbieten, wenn OpenVINO das Device wirklich meldet.

## Aktuelle Umsetzung

Die PySide6-GUI zeigt die NPU als deaktivierten geplanten Eintrag. Training und
Prompting nutzen jetzt Checkboxen fuer CPU, CUDA/ROCm und Intel XPU. Die
Checkboxen werden zu einem aktuellen Aion-Device-Argument aufgeloest:

- nur CPU -> `--device cpu`
- nur Intel XPU -> `--device xpu:0`
- Intel XPU + CPU -> `--device xpu:0+cpu`
- nur CUDA/ROCm -> `--device cuda:0`
- CUDA/ROCm + CPU -> `--device cuda:0+cpu`

Mehrere Accelerator gleichzeitig sind noch kein echter Multi-Device-
Parallelismus im aktuellen Trainingspfad. Die GUI laesst die Auswahl sichtbar,
loggt aber den Hinweis und startet mit dem ersten passenden Accelerator plus
optionalem CPU-Offload.
