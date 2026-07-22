# AGENTS.md

Die globale `~/.codex/AGENTS.md` gilt zusaetzlich. Diese Datei enthaelt nur
projektspezifische Regeln fuer dieses Repository.

## Projektzweck

- Dieses Repository ist der lokale Aion-AI-Workspace.
- Kernprojekt ist `AI`: ein lokales Decoder-only-Sprachmodell mit PyTorch,
  Sparse-MoE, CPU/GPU/Hybrid-Training, Prompting, Checkpoints, OpenVINO-
  Inferenz-Readiness, PySide6/Qt-GUI und PyQtGraph-Trainingsplots.
- `_research` enthaelt veroeffentlichbare Quellenkataloge und Manifeste.
  Heruntergeladene Rohquellen bleiben lokal und unversioniert. Quellenarbeit
  ist Teil des Entwicklungsprozesses: Quelle lesen,
  Erkenntnis dokumentieren, Code gezielt verbessern, Tests ergaenzen,
  Status in der Queue aktualisieren.
- Aion soll direkt und sachlich antworten koennen, aber keine
  diskriminierenden Trainingsmuster, Halluzinationen ohne Grounding,
  Secret-Leaks oder autonome Hochrisikoentscheidungen verstaerken.

## Wichtige Ordner

- `AI/src/aion`: Python-Package fuer Modell, Training, Datenpipeline,
  Prompting, Hardware, Reports, CLI und GUI.
- `AI/tests`: automatisierte Tests.
- `AI/docs`: Projektdokumentation, Befehle, Architekturentscheidungen,
  Quellenarbeit, Fairness, Hardware und Roadmaps.
- `AI/data`: Beispiel- und lokale Arbeitsdaten; grosse Daten nicht in Git.
- `AI/models`, `AI/checkpoints`, `AI/logs`, `AI/.tmp`: lokale Artefakte,
  nicht als normale Quellcodeaenderungen behandeln.
- `AI/.runtime/python/current`: lokale Python-3.14-Runtime; nie editieren
  oder nach Git aufnehmen.
- `_research`: lokale Quellenbasis. PDF-Katalog:
  `_research/pdf_quellen/PDF_QUELLEN.md`.
- `_backups` und `_legacy_current`: historische/gesicherte Staende; nicht
  ohne ausdruecklichen Auftrag veraendern.

## Laufzeit

- Primaere Runtime ist `AI/.runtime/python/current/python.exe`, gestartet
  ueber `AI/python.bat` und `AI/aion.bat`.
- Keine separate `.venv` fuer normale Projektarbeit verwenden.
- Python-Zielversion ist 3.14; `pyproject.toml` setzt `requires-python >=3.14`.
- In einer Runtime ist nur ein Torch-Build aktiv. CUDA, XPU, ROCm/HIP und CPU
  sind alternative Torch-Installationen, nicht gleichzeitig aktive Backends.
- Hardwarestatus immer mit `aion doctor` verifizieren, nicht aus
  Geraetenamen oder Treibern raten.

## Start und Installation

Vom Repository-Root:

```powershell
.\Start_KI_GUI.bat
```

Direkt im Projekt:

```powershell
cd AI
.\python.bat --version
.\aion.bat doctor
.\aion.bat gui
```

Erstinstallation oder Runtime-Neuaufbau:

```powershell
cd AI
powershell -ExecutionPolicy Bypass -File .\scripts\install_local_python314.ps1 -PythonVersion 3.14.5 -TorchBackend cuda13
powershell -ExecutionPolicy Bypass -File .\scripts\update_local_python_runtime.ps1 -PythonVersion 3.14.6 -TorchBackend cuda13
```

Intel-XPU-Umschaltung:

```powershell
cd AI
powershell -ExecutionPolicy Bypass -File .\scripts\update_local_python_runtime.ps1 -TorchBackend xpu
.\aion.bat doctor
```

## Build, Test und Lint

Standardchecks aus `AI`:

```powershell
cd AI
.\python.bat -m ruff check .
.\python.bat -m ruff format --check .
.\python.bat -m mypy src
.\python.bat -m pytest
```

Bei GUI-, Hardware-, Runtime- oder Trainingsaenderungen zusaetzlich:

```powershell
cd AI
.\aion.bat doctor
.\python.bat -c "from aion.gui import AionMainWindow; print('gui import ok')"
```

Pre-Commit aus dem Git-Root nur mit workspace-lokalem Cache starten, weil der
Benutzer-Cache in dieser Umgebung schreibgeschuetzt sein kann:

```powershell
$env:PRE_COMMIT_HOME = "$PWD\AI\.tmp\pre-commit-cache"
AI\python.bat -m pre_commit run --all-files
```

Dokumentationsbuilds brauchen die Docs-Abhaengigkeiten:

```powershell
cd AI
.\python.bat -m pip install --group docs
.\python.bat -m sphinx -b html -W --keep-going docs\sphinx docs\_build\html
.\python.bat -m mkdocs build --strict --config-file mkdocs.yml
```

## Codekonventionen

- Bevor neue Abstraktionen entstehen: bestehende Module und passende
  Dokumentation in `AI/docs` und `_research` lesen.
- Python-Code richtet sich nach `AI/pyproject.toml`:
  - Ruff: `E`, `F`, `I`, `UP`, `B`, `SIM`
  - Formatierung: Ruff/Black-kompatibel, 100 Zeichen Zeilenlaenge,
    doppelte Quotes, Spaces
  - mypy fuer `src/aion`, Python 3.14
- Neue Features bevorzugen kleine, dependency-freie Report-/Support-Module,
  wenn sie nur Readiness, Status oder Quellenvertraege abbilden.
- CLI, Doctor und GUI sollen dieselben Statusinformationen aus gemeinsamen
  Formatierfunktionen verwenden, nicht drei getrennte Wahrheiten.
- GUI-Code darf lange Arbeit nicht im Qt-Hauptthread blockieren.
- Trainingscode muss Checkpoints, Resume, Pause/Stop, RAM/VRAM-Limits und
  Device-Auswahl respektieren.
- Sparse-MoE-Regeln sichtbar halten: Gesamtparameter und aktive Parameter pro
  Token unterscheiden; `experts_per_token <= num_experts` validieren.
- Keine stillen Backendwechsel, Gewichtedownloads, API-Aktivierungen oder
  Providerpfade. Neue Backends zuerst als explizite, getestete Gates/Reports
  dokumentieren.

## Quellen- und Dokumentationsregeln

- Fuer Quelleniterationen die Queue in `AI/docs/QUELLEN_ARBEITSLISTE.md`
  fortschreiben.
- Kompakte Erkenntnisse in `AI/docs/QUELLEN_ERKENNTNISSE.md` dokumentieren.
- Ausfuehrliche Reviews in `AI/docs/ITERATIVER_ARBEITSZYKLUS.md`
  dokumentieren: Quelle, extrahierte Infos, Entscheidung, Umsetzung in Code,
  GUI/Modell-Sicht, Checks und naechste Quelle.
- PDF-Inventar in `_research/pdf_quellen/PDF_QUELLEN.md` aktuell halten.
- Redirect-only-HTML, kaputte Downloads und reine Metadatenseiten nicht als
  technische Vollquelle ausgeben. Keine Details erfinden.
- Rohquellen nie direkt trainieren: erst bereinigen, deduplizieren, reporten
  und dann vorbereiteten Korpus nutzen.

## Sicherheits- und Fairnessregeln

- Keine Secrets, Tokens, API-Keys oder privaten Pfade in Logs, Reports,
  Testsnapshots oder Commits aufnehmen.
- `activity_log`-Redaktion und bestehende Secret-Redaction-Regeln erhalten.
- Fairness-Signale in Trainingsquellen markieren und reporten, nicht blind
  loeschen und nicht blind trainieren.
- Texte ueber Rassismus, Bias, Gerichte oder Diskriminierung sind nicht
  automatisch unerwuenscht; entscheidend ist Quellenqualitaet und Kontext.
- Bei fehlendem Grounding lieber `Ich weiss es nicht.` bzw. `unknown=true`
  verwenden, statt eine Antwort zu erfinden.
- Recht, Medizin, Arbeit, Kredit, Strafzumessung und andere
  Hochrisikobereiche duerfen nicht als autonome Modellentscheidungen
  implementiert werden.
- Grosse Artefakte, Runtime, Checkpoints, Caches, Logs und lokale Modelle aus
  Git heraushalten.

## Definition of Done

- Relevante Projektstruktur, vorhandene Module und lokale Quellen/Doku wurden
  gelesen.
- Codeaenderungen sind klein, nachvollziehbar und passen zu bestehenden
  Aion-Mustern.
- Neue oeffentliche Module sind in Tests, Public-API-/Sphinx-Checks und
  passender Doku sichtbar.
- Quellenarbeit ist in Arbeitsliste, Erkenntnistabelle und iterativem Zyklus
  dokumentiert.
- Geeignete Checks wurden ausgefuehrt oder eine Blockade wurde konkret
  dokumentiert.
- `git status --short` zeigt nur erwartete Dateien; keine lokalen Artefakte
  wurden versehentlich gestaged.
