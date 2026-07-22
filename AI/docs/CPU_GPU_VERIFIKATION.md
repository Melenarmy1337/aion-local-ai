# CPU/GPU-Verifikation

Stand: 2026-05-21

Diese Datei trennt klar zwischen dem, was lokal bereits getestet ist, und dem, was fuer NVIDIA CUDA bereitstehen muss.

## Lokal bestaetigt

- Lokale Projekt-Runtime laeuft mit Python 3.14.5.
- Primaerer neuer Startpfad ist `AI\.runtime\python\current\python.exe`, damit
  Python im KI-Ordner liegt und keine Windows-Benutzerinstallation mehr gesucht
  werden muss.
- Es existiert keine separate venv im Projekt.
- PySide6/Qt importiert mit dieser lokalen Python-3.14-Runtime.
- CPU-Training funktioniert.
- CPU-Prompting aus einem Checkpoint funktioniert.
- Sparse-MoE-Forward und CPU-Training funktionieren mit kleinen Smoke-Test-Einstellungen.
- Activation Checkpointing und Gradient Accumulation funktionieren im CPU-Smoke-Test.
- Multi-Token Prediction funktioniert als optionaler Zusatz-Loss im CPU-Smoke-Test.
- Intel iGPU wurde lokal als `Intel(R) Arc(TM) Graphics` im `Intel(R) Core(TM) Ultra 7 155H` erkannt.
- `auto` faellt korrekt auf CPU zurueck, wenn keine CUDA/XPU-Runtime verfuegbar ist.
- Intel iGPU/XPU funktioniert, sobald der aktive Torch-Build in der lokalen
  Python-3.14-Runtime XPU-Devices meldet.
- Hybrid-Offload ist fuer Training und Prompting als `auto+cpu`, `cuda+cpu`
  und `xpu+cpu` verfuegbar.
- Konkrete Device-Auswahl ist vorbereitet: `cuda:0`, `cuda:1`, `xpu:0` und
  die passenden `+cpu`-Varianten. Die GUI zeigt nur Devices, die PyTorch in der
  aktiven Runtime wirklich meldet.
- `aion doctor` fuehrt eine echte PyTorch Runtime Probe mit `torch.rand(5, 3)`
  auf dem ausgewaehlten Backend aus.
- PDF-Quellenaufbereitung funktioniert mit `pypdf` in der lokalen Python-3.14-Runtime.
- Reasoning-Prompting-Defaults, Kontext-Grounding und Fairness-Hinweise sind getestet.
- Klassische KV-Cache-Speicherschaetzung fuer Langkontext-Planung ist getestet.

Letzte Pruefung:

```text
pytest: 64 passed
ruff: passed
mypy: passed
CPU-MoE-Training: .tmp\checkpoints_ds03_mtp_smoke\latest.pt geschrieben
PDF-Quellenlauf: 26 akzeptiert, 1 beschaedigtes PDF verworfen
MoE-Logging: moe_util, moe_dead, moe_max_share, moe_entropy, moe_top1, moe_balance, moe_z
Speichermodus: Activation checkpointing aktiv, Gradient Accumulation: 2 Micro-Steps
MTP-Smoke-Test: depth=3, weight=0.2
Grounding-Prompting-Smoke-Test: CLI-Pfad erfolgreich, Modellinhalt wegen Mini-Smoke-Checkpoint nicht qualitativ bewertet
Intel iGPU: Intel(R) Arc(TM) Graphics, Treiber 32.0.101.8132
Projekt-Runtime nach Migration: Python 3.14.5, Torch 2.9.1+xpu, XPU True
2026-05-20 Strukturcheck: keine separate Python-3.12-venv vorgesehen
XPU-Smoke-Test: .tmp\checkpoints_main_xpu_smoke\latest.pt geschrieben
CPU-Smoke-Test: .tmp\checkpoints_main_cpu_smoke\latest.pt geschrieben
Hybrid-Offload-Smoke-Test: auto+cpu -> xpu+cpu, offload_blocks=1
Hybrid-Prompting-Smoke-Test: auto+cpu erfolgreich aus Testcheckpoint
2026-05-17: ruff.exe check . erfolgreich nach Startpfad-/Grounding-Fix
2026-05-17 ds05: aktive MoE-Parameter pro Token werden getestet und beim Training geloggt
2026-05-18 ds06: klassische KV-Cache-Schaetzung fuer Kontext, Batch und dtype wird getestet und beim Training geloggt
2026-05-18 ds07: Codequellen behalten Einrueckung, Python-Syntaxfehler werden verworfen und Code-Signale erscheinen in Quellenreports
2026-05-18 ds08: optionale FIM-Codequellen mit `<fim_prefix>`, `<fim_suffix>` und `<fim_middle>` sind getestet und in CLI/GUI verdrahtet
2026-05-18 ds08 Sanity: `aion.cli doctor` ausserhalb der Codex-Sandbox erfolgreich, GUI-Import erfolgreich
2026-05-18 ds09: Quellenreports erkennen und zeigen Sprachlabels fuer Code-, Text- und PDF-Quellen
2026-05-18 ds09 CLI-Smoke: `prepare-sources` akzeptiert `src\aion\sources.py` als `type=code lang=python`
2026-05-18 ds09 Datenqualitaet: Code-Normalisierung erhaelt Einrueckung auch nach Leerzeilen
2026-05-19 ds10: MoE-Routing-Logs zeigen `moe_dead`, `moe_entropy` und `moe_top1`
2026-05-19 ds10 CPU-Smoke: `.tmp\checkpoints_ds10_moe_metrics\latest.pt` geschrieben
2026-05-19 ds12: Learning-Rate-Warmup und optionales Cosine Decay sind getestet
2026-05-19 ds12 CPU-Smoke: `.tmp\checkpoints_ds12_lr_smoke\latest.pt` geschrieben, Log zeigt `lr=...`
2026-05-19 ds13: JSON-Ausgabe fuer Prompting ist getestet; striktes Grounding ohne Kontext liefert `unknown=true`
2026-05-19 ds13 CLI-Smoke: `aion generate --strict-grounding --json-output` liefert valides JSON ohne Checkpoint-Load
2026-05-19 ds13 GUI-Smoke: PySide6-GUI importiert mit dem neuen JSON-Schalter
2026-05-19 ai01: PyTorch Runtime Probe fuer `aion doctor` und GUI-Hardwarestatus ist getestet
2026-05-20 ai02: Redirect-only-HTML wird in der Quellenpipeline erkannt und im Report verworfen
2026-05-20 ai02 CLI-Smoke: `prepare-sources` verwirft die lokale PyTorch-Redirect-Seite mit Ziel `../2.11/index.html`
2026-05-20 ai03: CUDA-Speicherwerte lesen PyTorchs Caching-Allocator (`allocated`, `reserved`, Peaks)
2026-05-20 ai03: Trainingslogs synchronisieren bei CUDA vor Zeitmessung und zeigen `cuda_mem ...`
2026-05-20 ai03 Smoke: `aion doctor` und PySide6-GUI-Import erfolgreich; lokal weiterhin XPU aktiv, CUDA nicht aktiv
2026-05-20 Projektstruktur: Root-README ergaenzt und alte optionale Fallback-Doku entfernt
2026-05-20 Umgebung: lokale Python-3.14-Runtime verifiziert
2026-05-20 Checks: `aion doctor`, `ruff`, `mypy`, `pytest` und PySide6-GUI-Import erfolgreich
2026-05-20 Datenimport: CLI zeigt `download-hf-dataset` und `download-url`
2026-05-20 Daten-Slice-Smoke: `aion train --data-max-chars 200 --device cpu --steps 1` schreibt `.tmp\checkpoints_data_slice_smoke\latest.pt`
2026-05-20 Hardwarepfad bereinigt: Device-Optionen sind CPU, CUDA, XPU und `+cpu`-Offload; `aion doctor`, GUI-Import, ruff, mypy und pytest erfolgreich
2026-05-20 Tests: `pytest` -> 70 passed
2026-05-20 ai05 AMP: `pytest` -> 73 passed; CPU-Smoke loggt `Mixed Precision: AMP deaktiviert auf cpu`
2026-05-20 ai05 XPU-Smoke: `--device xpu --amp-dtype auto` loggt `AMP autocast xpu dtype=float16 grad_scaler=an` und schreibt `.tmp\checkpoints_amp_xpu_smoke\latest.pt`
```

## Startpfad-Hinweis

Die lokale Python-Runtime liegt unter:

```text
AI\.runtime\python\current\python.exe
```

Sie ist der einzige Projekt-Startpfad fuer `Start_KI_GUI.bat`, `python.bat` und
`aion.bat`. Separate venvs und globale Windows-Benutzerpfade werden nicht mehr
fuer den normalen Betrieb genutzt.

## Aktueller GPU-Status

Aktuell meldet die Umgebung:

```text
.\aion.bat doctor
Torch: 2.9.1+xpu
CUDA verfuegbar: False
XPU verfuegbar: True
CUDA Version: None
Geraet: Intel(R) Arc(TM) Graphics
Auswahl: xpu
PyTorch Runtime Probe
Python: 3.14.5 (PyTorch 3.10-3.14: ok)
Torch: 2.9.1+xpu
CUDA Build: kein CUDA Build
CUDA verfuegbar: False
XPU verfuegbar: True
Tensor-Probe xpu: ok
Tensor-Probe cpu: ok
Install-Hinweis: XPU-PyTorch ist aktiv
nvidia-smi: nicht verfuegbar oder keine NVIDIA-GPU aktiv gemeldet
```

Damit ist Intel XPU aktiv. CUDA kann in derselben Runtime erst aktiv sein, wenn der
Torch-Build auf CUDA (`cu130`) gewechselt wird; PyTorch-CUDA und PyTorch-XPU sind
alternative Builds desselben Pakets `torch`, nicht zwei parallel installierbare
Pakete. `auto` erkennt immer die in der aktiven Runtime verfuegbaren Backends.

Auf dem PC-Log war `torch 2.9.1+xpu` installiert, aber `CUDA verfuegbar: False`
und `XPU verfuegbar: False`. Obwohl Windows dort `AMD Radeon(TM) Graphics` und
`NVIDIA GeForce RTX 5070` meldet, sieht PyTorch in dieser Runtime keinen nutzbaren
Accelerator. Aion zeigt deshalb in der GUI keine AMD-/NVIDIA-Trainingsauswahl,
bis ein passender PyTorch-Build die Hardware mit Tensorprobe bestaetigt.
ROCm/HIP fuer AMD erscheint in PyTorch ueber `torch.cuda` plus
`torch.version.hip`; Details stehen in `AMD_ROCM_GPU.md`.

## CPU pruefen

```powershell
cd AI
.\python.bat --version
.\aion.bat train --data data/sample.txt --device cpu --steps 2 --batch-size 1 --context-length 32 --cpu-threads 2 --num-experts 2 --experts-per-token 1
.\aion.bat generate --checkpoint checkpoints\latest.pt --prompt "CPU Test" --device cpu --max-new-tokens 8
.\aion.bat train --data data/sample.txt --device auto+cpu --cpu-offload-layers 1 --steps 2 --batch-size 1 --context-length 32 --num-experts 2 --experts-per-token 1
.\aion.bat generate --checkpoint checkpoints\latest.pt --prompt "Hybrid Test" --device auto+cpu --cpu-offload-layers 1 --max-new-tokens 8
```

## GPU pruefen

Zuerst muss PyTorch CUDA 13 per pip installiert sein. Das ersetzt den aktiven
XPU-Torch-Build durch einen CUDA-Torch-Build:

```powershell
.\python.bat -m pip install --upgrade --force-reinstall torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130 --timeout 120 --retries 10
```

Danach:

```powershell
nvidia-smi
.\aion.bat doctor
.\python.bat -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'Keine CUDA GPU')"
```

Erwartet fuer RTX 5070/CUDA 13:

```text
torch.__version__: ...+cu130
torch.version.cuda: 13.0
torch.cuda.is_available(): True
```

Dann kann ein Smoke-Test laufen:

```powershell
.\aion.bat train --data data/sample.txt --device cuda --steps 2 --batch-size 1 --context-length 32 --vram-fraction 0.70 --num-experts 2 --experts-per-token 1
```

## Erwartetes Verhalten ohne CUDA

Wenn CUDA noch nicht verfuegbar ist, darf `--device cuda` nicht heimlich CPU benutzen. Aion bricht dann sauber ab:

```text
Fehler: CUDA wurde angefordert, ist aber nicht verfuegbar.
```
