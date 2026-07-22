# OpenVINO Inference und Training-Optimierung

Stand: 2026-05-22

## Was jetzt umgesetzt ist

Aion kann einen PyTorch-Checkpoint optional fuer OpenVINO-Inference exportieren
und danach ueber OpenVINO Runtime prompten:

```powershell
.\aion.bat export-openvino --checkpoint models\test\checkpoints\latest.pt
.\aion.bat generate --backend openvino --openvino-device AUTO --checkpoint models\test\checkpoints\latest.pt --prompt "Kuenstliche Intelligenz ist"
```

Wenn beim Prompting `--backend openvino` gewaehlt wird, exportiert Aion den
Checkpoint bei Bedarf automatisch nach:

```text
models/<id>/checkpoints/openvino/latest.xml
models/<id>/checkpoints/openvino/latest.bin
```

Die GUI hat im Tab `Benutzung` den Schalter `Inference Backend` mit `PyTorch`
und `OpenVINO`. Das Feld `OpenVINO Device` kann `AUTO`, `CPU`, `GPU` oder `NPU`
sein. Ob `NPU` wirklich funktioniert, entscheidet OpenVINO anhand installierter
Runtime, Treiber, Modellunterstuetzung und statischer Shapes.

## Installation

OpenVINO ist optional, damit normale PyTorch-Trainingslaeufe nicht davon
abhaengen:

```powershell
.\python.bat -m pip install openvino
```

Fuer den spaeteren QAT/PTQ-Trainingsoptimierungsweg kommt NNCF dazu:

```powershell
.\python.bat -m pip install nncf
```

Danach zeigt `.\aion.bat doctor` zusaetzlich die OpenVINO-Version und die von
OpenVINO erkannten Devices. Lokal wurde OpenVINO in der projektlokalen Runtime
installiert; `doctor` meldet aktuell `CPU`, `GPU` und `NPU` als OpenVINO-
Devices.

## Training

OpenVINO Runtime ist ein Inference-/Deployment-Backend. Fuer Training-time-
Optimierung nutzt OpenVINO den separaten NNCF-Weg: Das Modell wird weiter in
PyTorch oder TensorFlow trainiert/fine-getuned, waehrend NNCF Quantization-
Aware Training oder andere Kompressionsmethoden in den Trainingsgraphen
einfuegt. Danach wird das optimierte Modell fuer OpenVINO-Inference exportiert.

Fuer Aion heisst das:

- normales Training bleibt PyTorch auf CPU, CUDA/ROCm oder Intel XPU;
- OpenVINO-Inference ist jetzt als Backend vorhanden;
- NNCF wird in `doctor` als eigener Trainings-Optimierungsbaustein angezeigt;
- echtes NNCF-QAT fuer Aion wird ein separater, checkpoint-kompatibler Schritt,
  weil NNCF den PyTorch-State-Dict und Exportpfad veraendert und Kalibrierungs-
  beziehungsweise Validierungsdaten braucht;
- die NPU ist fuer Aion zuerst ein OpenVINO-Inference-Ziel, kein direktes
  PyTorch-Trainingsdevice.

## Aktueller NPU-Status

OpenVINO erkennt die lokale NPU. Der aktuelle Aion-Checkpoint mit dynamischem
Sparse-MoE-Routing laesst sich aber noch nicht auf NPU kompilieren. Der
OpenVINO-NPU-Compiler scheitert dabei an dynamischen Gather/Index-Formen im
MoE-Graphen. Aion faengt diesen Fall jetzt ab und meldet klar, dass fuer dieses
Modell OpenVINO `CPU`/`GPU` oder PyTorch `CPU`/`XPU` genutzt werden soll.

Der sinnvolle naechste NPU-Schritt ist ein eigener statischer Exportpfad:

- kleineres oder dichtes NPU-Profil ohne dynamisches Expert-Routing testen;
- feste Shapes fuer Kontextlaenge und Batch beibehalten;
- danach erneut `export-openvino` und `generate --backend openvino --openvino-device NPU`
  pruefen.

## Multi-Device-Training

Echtes paralleles Training ueber mehrere Devices braucht DDP/FSDP oder
Modellparallelismus. Der aktuelle Aion-Trainingspfad ist weiterhin
Single-Process plus optional CPU-Offload. Das ist absichtlich so, damit
Checkpoints nicht von mehreren unkoordinierten Prozessen beschaedigt werden.

Wichtig: PyTorch-CUDA- und PyTorch-XPU-Wheels sind alternative Torch-Builds.
Eine einzelne lokale Runtime sieht deshalb typischerweise entweder CUDA/ROCm
oder XPU, aber nicht beide gleichzeitig. Echtes CUDA+XPU+iGPU-Training in einem
koordinierten Lauf braucht spaeter einen separaten Multi-Runtime-/Distributed-
Plan statt nur einen GUI-Schalter.

Bis dieser Distributed-Pfad gebaut ist, bleibt die GUI bewusst ehrlich:
Mehrfach angekreuzte Accelerator werden protokolliert, aber der aktuelle
Single-Process-Trainingslauf nutzt ein primaeres Device plus optionalen
CPU-Offload. Das verhindert unabgestimmte Parallelprozesse, die denselben
Checkpoint beschaedigen koennten.

## Quellenbasis

- OpenVINO Runtime ist fuer Inference/Deployment: https://docs.openvino.ai/2024/openvino-workflow/running-inference.html
- OpenVINO/NNCF Training-time Optimization: https://docs.openvino.ai/2024/openvino-workflow/model-optimization-guide/compressing-models-during-training.html
- NNCF QAT in PyTorch: https://docs.openvino.ai/2023.3/qat_introduction.html
- PyTorch DDP Multi-GPU-Training: https://docs.pytorch.org/tutorials/beginner/ddp_series_multigpu.html
