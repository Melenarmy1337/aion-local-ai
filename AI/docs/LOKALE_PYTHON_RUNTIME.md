# Lokale Python Runtime im KI-Ordner

Stand: 2026-05-21

## Ziel

Aion soll nicht mehr davon abhaengen, ob Windows irgendwo ausserhalb des
Projektordners eine passende Python-Installation findet. Die primaere Runtime
liegt deshalb lokal im Projekt:

```text
AI/.runtime/python/current/python.exe
```

Dieser Ordner ist bewusst nicht in Git. Er ist eine lokale Arbeitsruntime mit
Python, pip und den installierten Aion-Paketen.

## Erstinstallation

Windows:

```powershell
cd AI
powershell -ExecutionPolicy Bypass -File .\scripts\install_local_python314.ps1 -PythonVersion 3.14.5 -TorchBackend cuda13
```

Das Skript laedt das offizielle Python-3.14.5-Windows-Embeddable-ZIP von
python.org, entpackt es nach `AI/.runtime/python/current`, aktiviert
`import site`, installiert `pip` per `get-pip.py` und installiert danach die
Projektpakete.

Backend-Auswahl:

```powershell
# RTX 5070 / CUDA 13
powershell -ExecutionPolicy Bypass -File .\scripts\install_local_python314.ps1 -TorchBackend cuda13

# Nur CPU
powershell -ExecutionPolicy Bypass -File .\scripts\install_local_python314.ps1 -TorchBackend cpu

# Intel XPU, wenn passende Wheels verfuegbar sind
powershell -ExecutionPolicy Bypass -File .\scripts\install_local_python314.ps1 -TorchBackend xpu

# Nur Python/pip/Aion-Abhaengigkeiten ohne Torch-Wechsel
powershell -ExecutionPolicy Bypass -File .\scripts\install_local_python314.ps1 -TorchBackend none
```

Wichtig: PyTorch-CUDA, PyTorch-XPU, PyTorch-ROCm/HIP und PyTorch-CPU sind
alternative Builds desselben Pakets `torch`. In einer Runtime ist immer nur ein
Torch-Build aktiv. Fuer RTX 5070 ist `cuda13` der Standard.

## Start

Nach der Einrichtung braucht man keinen globalen Python-Pfad mehr:

```powershell
.\python.bat --version
.\aion.bat doctor
.\aion.bat gui
```

Von ganz oben im KI-Ordner:

```powershell
.\Start_KI_GUI.bat
```

Wenn `AI/.runtime/python/current/python.exe` fehlt, richtet die Batchdatei die
lokale Runtime automatisch ein.

## Update von 3.14.5 auf 3.14.6

Wenn Python 3.14.6 veroeffentlicht ist:

```powershell
cd AI
powershell -ExecutionPolicy Bypass -File .\scripts\update_local_python_runtime.ps1 -PythonVersion 3.14.6 -TorchBackend cuda13
```

Das Skript verschiebt die alte Runtime nach
`AI/.runtime/python/previous-...` und baut `current` neu. Danach werden pip,
Torch und die Aion-Pakete wieder lokal installiert.

## Warum lokale Runtime?

Die lokale Runtime startet direkt aus dem Projektordner und haengt nicht an
einer globalen Windows-Benutzerinstallation. Dadurch nutzt Aion fuer GUI,
Training, Prompting und Quellenaufbereitung immer denselben Python-Pfad:
`AI/.runtime/python/current/python.exe`.

## Quellen

- Python.org Release Python 3.14.5: https://www.python.org/downloads/release/python-3145/
- Python Windows Downloads: https://www.python.org/downloads/windows/
- pip Bootstrap: https://bootstrap.pypa.io/get-pip.py
- PyTorch Installationsmatrix: https://pytorch.org/get-started/locally/
