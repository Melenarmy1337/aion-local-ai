# Aion Local AI Workspace

Dieses Repository enthaelt das lokale KI-Projekt `AI` sowie veroeffentlichbare
Quellenkataloge und Manifeste unter `_research`. Heruntergeladene Rohquellen,
PDFs und HTML-Kopien sind aus Lizenz-, Datenschutz- und Groessengruenden nicht
Teil der oeffentlichen Git-Historie.

## Aktueller Laufzeitstand

- Primaerer Startpfad: `AI/.runtime/python/current/python.exe`
- Python-Version: `3.14.5`
- Separate venvs: nicht vorhanden und nicht vorgesehen
- GUI-Framework: PySide6 / Qt
- Intel-GPU-Pfad: native PyTorch-XPU in derselben lokalen Python-3.14-Runtime
- NVIDIA-GPU-Pfad: PyTorch-CUDA-13-Wheel in derselben lokalen Python-3.14-Runtime

PyTorch-XPU und PyTorch-CUDA sind alternative Builds desselben Pakets `torch`.
Wenn zwischen Intel-XPU und NVIDIA-CUDA gewechselt wird, bleibt die lokale
Runtime gleich, aber der aktive Torch-Build wird per pip passend ersetzt.

## Start

Windows:

```powershell
.\Start_KI_GUI.bat
```

Wenn die lokale Runtime fehlt, richtet `Start_KI_GUI.bat` sie im Projektordner
ein. Danach braucht Aion keinen externen Windows-Python-Pfad mehr.

Linux/macOS:

```bash
./Start_KI_GUI.sh
```

Direkt im Projekt:

```powershell
cd AI
.\python.bat --version
.\aion.bat doctor
.\aion.bat gui
```

## Wichtige Ordner

- `AI/src/aion`: Python-Code fuer Modell, Training, Prompting, Hardware und GUI.
- `AI/tests`: automatische Tests.
- `AI/docs`: Projektdokumentation, Befehle, Hardware-Setup und Quellenarbeit.
- `AI/data/sample.txt`: kleines Beispiel fuer Smoke-Tests.
- `_research`: Quellenkataloge und Manifeste ohne heruntergeladene Rohdateien.

Grosse oder lokale Artefakte wie `.runtime`, `.tmp`, Checkpoints, Datenexports,
Rohquellen und Backups sind absichtlich nicht Teil von Git.
