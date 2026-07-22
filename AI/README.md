# Aion Local AI

Ein frischer Neustart fuer eine eigene KI: kleines Decoder-only-Sprachmodell, CPU/GPU-Training, Prompting, Checkpoints, Tests und eine GPU-bewusste GUI.

## Setup

```powershell
cd AI
powershell -ExecutionPolicy Bypass -File .\scripts\install_local_python314.ps1 -PythonVersion 3.14.5 -TorchBackend cuda13
```

Danach startet Aion aus dem Projektordner heraus:

```powershell
.\python.bat --version
.\aion.bat doctor
.\aion.bat gui
```

Zielversion fuer neue Setups ist Python 3.14. Die lokale Runtime liegt unter
`AI/.runtime/python/current/python.exe`, damit kein Windows-Benutzerpfad mehr
kaputtgehen kann. Fuer RTX 5070/CUDA 13 nutzt du nur pip-Pakete:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\setup_python314_cuda13.ps1
```

Fuer NVIDIA-GPU installierst du den aktuellen NVIDIA-Treiber und den passenden CUDA/PyTorch-Build.
Fuer Intel Arc/iGPU kann dieselbe lokale Runtime auf den XPU-Torch-Build
umgestellt werden:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\update_local_python_runtime.ps1 -TorchBackend xpu
.\aion.bat doctor
.\aion.bat train --data data/sample.txt --device xpu --steps 2 --batch-size 1 --context-length 32 --num-experts 2 --experts-per-token 1
```

Es gibt keine separate venv. Alle Projektfunktionen laufen ueber die
lokale Python-3.14-Runtime; nur der aktive PyTorch-Build entscheidet, ob CUDA,
XPU oder CPU verfuegbar ist.

Updates, zum Beispiel spaeter auf Python 3.14.6:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\update_local_python_runtime.ps1 -PythonVersion 3.14.6 -TorchBackend cuda13
```

Danach:

```powershell
.\aion.bat doctor
.\aion.bat train --data data/sample.txt --device auto --steps 200 --num-experts 4 --experts-per-token 2
.\aion.bat train --data data/sample.txt --device auto+cpu --cpu-offload-layers 1 --steps 200 --num-experts 4 --experts-per-token 2
.\aion.bat generate --checkpoint checkpoints/latest.pt --prompt "Kuenstliche Intelligenz ist"
.\aion.bat gui
```

Ohne VS/Terminal startet `..\Start_KI_GUI.bat` die GUI unter Windows. Unter
Linux/macOS nutzt du `../Start_KI_GUI.sh`. Die Windows-Startdatei nutzt die
lokale Runtime unter `AI/.runtime/python/current/python.exe`, richtet sie bei
Bedarf automatisch ein und repariert fehlende Projektpakete ohne
Torch/CUDA-Wechsel.

## Projektstruktur

- `src/aion/model.py`: Mini-GPT-Modell mit Rotary/learned Positionskodierung, causal attention, GLU/SwiGLU/GELU-Feed-Forward-Varianten, sparse MoE-Feed-Forward-Layern und optionaler Multi-Token Prediction.
- `src/aion/data.py`: Textdatei-Dataset mit Token-Bloecken, Lazy-Streaming fuer grosse Dateien und einstellbarem Daten-Stride fuer HF-artige volle Kontext-Chunks.
- `src/aion/train.py`: Training mit CPU/GPU/Hybrid-Auswahl, AMP, Safetensors-Modellgewichten, Checkpoints, Resume, bestem Eval-Checkpoint, reproduzierbarem Rezept-Snapshot, Daten-Seed, DataLoader-Controls, Cosine- oder Transformer-LR-Schedule, Gradient Accumulation inklusive Warmup-Rampe, Step-Dauer/Tokens-pro-Sekunde, optionalem Validierungs-Loss/Perplexity, Trainer-artigen Metrikdateien, kurzem PyTorch-Profiler und Activation Checkpointing.
- `src/aion/generate.py`: Prompting mit CPU/GPU/Hybrid-Auswahl, Temperatur, Top-k, Top-p, expliziten Decoding-Strategien, Reasoning-Modus und optionalem Quellen-Grounding.
- `src/aion/serving.py`: lokaler OpenAI-kompatibler HTTP-Server fuer Aion-Inference ueber denselben Torch/OpenVINO-Generate-Pfad.
- `src/aion/evaluation.py`: Reproduzierbare Evaluation-Reports aus Trainingsmetriken fuer JSON, Markdown und Model-Card-nahe Uebersichten inklusive Trainingsstufe und optionalem Benchmark-Plan.
- `src/aion/grpo.py`: GRPO-nahe Reward-/Advantage-Auswertung fuer Prompt/Completion-Kandidaten als Vorbereitung fuer spaeteres echtes RL-Training.
- `src/aion/sources.py`: Quellen inklusive PDFs bereinigen, Fairness-Hinweise markieren und Trainingskorpora vorbereiten.
- `src/aion/gui.py`: PySide6/Qt-Oberflaeche als professionelle Desktop-Steuerzentrale mit Bedien- und Prozessprotokoll sowie PyQtGraph-Trainingsplots.
- `src/aion/training_plots.py`: Plotfaehige Trainingsmetriken aus `trainer_metrics.jsonl` fuer Loss, Eval-Loss, Tokens/s, RAM und MoE-Auslastung.
- `src/aion/activity_log.py`: strukturierte lokale GUI-/CLI-Aktivitaetslogs mit Redaktion von Geheimniswerten und 100-Dateien-Rotation.
- `start_gui.py`: direkte Startdatei fuer die GUI.
- `python.bat` und `aion.bat`: lokale Windows-Starter ueber `AI/.runtime/python/current/python.exe`.
- `tests/`: schnelle Tests fuer Kernlogik.

## Dokumentation

- `docs/README.md`: Dokumentationsindex und Pflege-Regel.
- `docs/LOKALE_PYTHON_RUNTIME.md`: lokale Python-Runtime im KI-Ordner und Updateweg.
- `docs/TRAININGSDATEN_GUIDE.md`: gute Trainingsdaten, Formate, Hugging-Face/Web-Import und Training auf Ausschnitten.
- `docs/MODELLVERWALTUNG.md`: mehrere Modelle mit eigenen Checkpoints, Control-Ordnern und Metadaten.
- `docs/QUELLEN_ERKENNTNISSE.md`: zentrale Zusammenfassung, welche Quellen welche Code-Verfeinerungen begruendet haben.
- `docs/TRAINING_STEUERUNG_UND_LIMITS.md`: Pause, Stop, Resume, RAM/VRAM/CPU/GPU-Limits.
- `docs/DISTRIBUTED_TRAINING.md`: DDP/Torchrun-Schutz und Roadmap fuer spaeteres verteiltes Training.
- `docs/NVIDIA_RTX_GPU.md`: NVIDIA RTX/CUDA Setup.
- `docs/CPU_GPU_VERIFIKATION.md`: Gepruefte CPU/GPU-Flows und aktuelle CUDA-Voraussetzungen.
- `docs/MOE_ARCHITEKTUR.md`: Sparse Mixture-of-Experts, Top-k-Routing und Trainingsparameter.
- `docs/GPU_INTEL_ARC.md`: Intel Arc/XPU Setup.
- `docs/AMD_ROCM_GPU.md`: AMD Radeon/Ryzen-ROCm-HIP-Erkennung und Windows-Grenzen.
- `docs/PYTHON314_CUDA13.md`: Python 3.14, CUDA 13 und RTX-5070-Setup.
- `docs/NPU_PYTHON_RECHERCHE.md`: NPU-Recherche und spaeterer OpenVINO/ONNX-Inference-Pfad.
- `docs/OPENVINO_INFERENCE_TRAINING.md`: OpenVINO-Inference, Export und NNCF-Training-Optimierung.
- `docs/FRONTEND_FRAMEWORKS.md`: Vergleich Python-GUI/Web-Frameworks.
- `docs/GUI_PYSIDE6_QT.md`: Aufbau und Start der Qt-GUI.
- `docs/QUELLEN_AUFBEREITUNG.md`: Quellen reinigen und fuer Training vorbereiten.
- `docs/FAIRNESS_UND_OFFENE_ANTWORTEN.md`: Offene Antworten ohne diskriminierende Trainingsmuster.
- `docs/LANGKONTEXT_MULTIMODAL_ROADMAP.md`: Ehrliche Roadmap fuer 1-Million-Token-Kontext, Multimodalitaet und Halluzinationskontrolle.
- `docs/ITERATIVER_ARBEITSZYKLUS.md`: Quellen-Code-Test-Doku-Zyklus fuer weitere Verfeinerung.
- `docs/QUALITAETSREGELN.md`: Regeln fuer sauberen Code, Quellen und Git.
- `docs/ROADMAP.md`: Ausbauplan fuer Datenpipeline, Skalierung, Chat und Multimodalitaet.
- `docs/ENTSCHEIDUNGEN.md`: begruendete Architekturentscheidungen.
- `docs/QUELLEN_ARBEITSLISTE.md`: Quellenqueue und Review-Status.
- `docs/AKTIVITAETS_LOGS.md`: Speicherort, Inhalt, Rotation und Datenschutz der lokalen GUI-/CLI-Logs.
- `docs/BEFEHLE.md`: Befehlsliste fuer Git, Tests, Training, Prompting und GUI.

## Wichtige Haltung

Git trackt Code, Tests, Konfiguration und Recherche. Grosse Daten, Modellgewichte, Checkpoints und Backups bleiben aus Git draussen.
