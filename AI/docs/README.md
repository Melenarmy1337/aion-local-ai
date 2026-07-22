# Dokumentationsindex

Dieser Ordner ist die Arbeitsdokumentation fuer Aion. Code, Tests und Doku
sollen zusammen aktualisiert werden, damit spaetere Trainings- und GUI-Schritte
nachvollziehbar bleiben.

## Schnellstart und Betrieb

- `BEFEHLE.md`: haeufige Befehle fuer Setup, Git, Tests, Training, Prompting und GUI.
- `LOKALE_PYTHON_RUNTIME.md`: lokale Python-3.14-Runtime direkt im KI-Ordner und Updateweg.
- `TRAININGSDATEN_GUIDE.md`: Datenqualitaet, Formate, Hugging-Face/Web-Import und Training auf Ausschnitten.
- `GUI_PYSIDE6_QT.md`: Aufbau, Start und Verhalten der PySide6/Qt-Oberflaeche.
- `MODELLVERWALTUNG.md`: mehrere Modelle getrennt verwalten, pausieren und fortsetzen.
- `TRAINING_STEUERUNG_UND_LIMITS.md`: Pause, Stop, Resume, Ressourcenlimits und Hybrid-Offload.
- `CPU_GPU_VERIFIKATION.md`: lokal gepruefte CPU-, XPU-, Hybrid- und CUDA-Pfade.
- `DISTRIBUTED_TRAINING.md`: DDP/Torchrun-Erkenntnisse und aktueller Schutz gegen unsichere Multi-Process-Laeufe.
- `NPU_PYTHON_RECHERCHE.md`: Python-Optionen fuer NPU-Erkennung und spaetere
  NPU-Inference mit OpenVINO/ONNX Runtime.
- `OPENVINO_INFERENCE_TRAINING.md`: OpenVINO-Inference-Backend, Export und
  ehrliche Training-time-Optimierung ueber NNCF.

## Hardware und Installation

- `PYTHON314_CUDA13.md`: Python 3.14, pip-only CUDA 13 und RTX-5070-Setup.
- `NVIDIA_RTX_GPU.md`: NVIDIA/CUDA-Betrieb und Pruefung.
- `GPU_INTEL_ARC.md`: native Intel-Arc/XPU-Umgebung.
- `AMD_ROCM_GPU.md`: AMD Radeon/Ryzen-ROCm-HIP-Erkennung und aktuelle Windows-Grenzen.

## Modell, Daten und Qualitaet

- `MOE_ARCHITEKTUR.md`: Sparse-MoE-Architektur, Router-Losses und MTP.
- `QUELLEN_AUFBEREITUNG.md`: Quellen bereinigen, bewerten und als Korpus schreiben.
- `FAIRNESS_UND_OFFENE_ANTWORTEN.md`: Fairness-Signale, Grounding und Nichtwissen.
- `LANGKONTEXT_MULTIMODAL_ROADMAP.md`: ehrliche Roadmap fuer Langkontext und Multimodalitaet.

## Projektsteuerung

- `ROADMAP.md`: naechste technische Phasen.
- `ENTSCHEIDUNGEN.md`: wichtige Architekturentscheidungen.
- `ITERATIVER_ARBEITSZYKLUS.md`: Quellen-Code-Test-Doku-Zyklus.
- `QUELLEN_ERKENNTNISSE.md`: kompakte Quelle-zu-Code-Zusammenfassung.
- `QUALITAETSREGELN.md`: Regeln fuer Code, Tests, Quellen und Git.
- `QUELLEN_ARBEITSLISTE.md`: lokale Quellenqueue und Review-Status.

## Pflege-Regel

Wenn Codeverhalten, CLI-Flags, GUI-Felder, Hardwarepfade oder Setup-Skripte
geaendert werden, muessen mindestens `BEFEHLE.md`, die passende Spezialdoku und
bei Bedarf dieser Index mitgepflegt werden.
