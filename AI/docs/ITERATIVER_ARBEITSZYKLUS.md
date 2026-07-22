# Iterativer Arbeitszyklus

Der Arbeitsmodus fuer Aion ist bewusst zyklisch:

1. Quellen lesen und zusammenfassen.
2. Code lesen.
3. Eine kleine, begruendete Verbesserung umsetzen.
4. Tests, Linting und Smoke-Checks ausfuehren.
5. Dokumentation aktualisieren.
6. Commit erstellen.
7. Wieder bei den Quellen anfangen.

## Dokumentationspflicht

Ab 2026-05-20 wird jede Quelleniteration ausdruecklich so dokumentiert:

- Welche lokale Quelle gelesen wurde und ob sie vollstaendigen Inhalt,
  Metadaten, einen Redirect oder einen defekten Download enthaelt.
- Welche konkreten Informationen aus der Quelle fuer Aion relevant sind.
- Welche Entscheidung daraus folgt und warum sie wissenschaftlich oder
  praktisch zum Projektziel passt.
- Wo die Umsetzung sichtbar ist: Modell, Training, Prompting, GUI,
  Quellenpipeline, Tests oder Dokumentation.
- Welche Checks gelaufen sind und welche Quelle als naechste offen bleibt.

Wenn eine Quelle nur ein Redirect oder eine Metadatenseite ist, wird das klar
notiert. Daraus werden keine technischen Details behauptet, die lokal nicht in
der Quelle stehen.

## Quellenreview 2026-05-21: AMD ROCm/PyTorch und GUI-Modellauswahl

Gelesene Quellen:

- PyTorch Get Started Locally: https://pytorch.org/get-started/locally/
- AMD ROCm Windows Support Matrix: https://rocm.docs.amd.com/projects/radeon-ryzen/en/latest/docs/compatibility/compatibilityryz/windows/windows_compatibility.html
- AMD ROCm PyTorch via PIP on Windows: https://rocm.docs.amd.com/projects/radeon-ryzen/en/docs-6.4.4/docs/install/installrad/windows/install-pytorch.html
- AMD ROCm PyTorch Installation on Linux: https://rocm.docs.amd.com/projects/install-on-linux/en/docs-7.2.3/install/3rd-party/pytorch-install.html

Infos aus den Quellen und dem PC-Log:

- PyTorch verifiziert GPU-Nutzung ueber echte Tensorfaehigkeit, nicht nur ueber
  OS-Hardwarelisten.
- ROCm/HIP nutzt in PyTorch die CUDA-kompatible Python-API: AMD-GPUs werden als
  `torch.cuda`-Devices sichtbar, wenn ein HIP-Build aktiv ist.
- AMDs Windows-Support ist in der offiziellen Matrix hardware- und
  Python-build-abhaengig; fuer die aktuelle Windows-PyTorch-ROCm-Matrix wird
  Python 3.12 genannt und nicht der ganze ROCm-Stack ist auf Windows aktiv.
- Der PC-Log zeigt zwar AMD Radeon und RTX 5070 im Windows-Hardwarestatus, aber
  `torch 2.9.1+xpu`, `CUDA False`, `XPU False`. Damit hat PyTorch dort keinen
  nutzbaren Accelerator.
- Der `ModuleNotFoundError: No module named 'aion'` kam nicht aus dem Modell,
  sondern aus dem GUI-Unterprozess: `python -m aion.cli` fand `AI/src` auf dem
  anderen Rechner nicht sicher im `PYTHONPATH`.

Entscheidung:

- Aion zeigt konkrete Hardware nur, wenn PyTorch sie wirklich sieht. AMD wird
  also nicht als Fantasie-iGPU-Schalter angeboten, sondern als ROCm/HIP-Device
  `cuda:<index>` mit AMD-Label, sobald `torch.version.hip` aktiv ist.
- Die Modellverwaltung bleibt Verwaltung. Training und Benutzung bekommen eigene
  Modell-Dropdowns, damit beim Start klar sichtbar ist, welches Modell wirklich
  trainiert oder gepromptet wird.
- Checkpoint-Pfade bleiben sichtbar, aber automatisch aus dem Modell abgeleitet.

Umsetzung in Code, GUI und Doku:

- `runtime_device_options(...)` erzeugt konkrete Optionen wie `cuda:0`,
  `cuda:0+cpu`, `xpu:0` und `xpu:0+cpu`.
- `aion.hardware` erkennt `torch.version.hip` und dokumentiert ROCm/HIP im
  Doctor/GUI-Hardwarestatus.
- CLI-Argumente fuer `--device` akzeptieren konkrete Device-Namen statt einer
  festen alten Auswahl.
- Die PySide6-GUI hat Modell-Dropdowns in `Training` und `Benutzung`; der
  `Modelle`-Tab ist fuer Anlegen, Umbenennen, Details und Archivieren.
- GUI-Unterprozesse setzen `PYTHONPATH` auf `AI/src`, damit `python -m aion.cli`
  nach Kopieren auf einen anderen Windows-Benutzer weiterhin startet.
- `docs/AMD_ROCM_GPU.md`, `MODELLVERWALTUNG.md`, `GUI_PYSIDE6_QT.md`,
  `TRAINING_STEUERUNG_UND_LIMITS.md`, `CPU_GPU_VERIFIKATION.md` und
  `BEFEHLE.md` wurden aktualisiert.

Checks:

- `ruff.exe check .` erfolgreich.
- Voller Python-Testlauf war auf diesem Rechner damals blockiert, weil noch ein
  externer Python-Basispfad genutzt wurde. Dieser Pfad wurde spaeter durch die
  lokale Runtime `AI/.runtime/python/current/python.exe` ersetzt; Tests laufen
  seitdem ueber diese Projekt-Python.

Naechste offene Quelle:

- `ai08` PyTorch torch.compile Tutorial.

## Quellenreview 2026-05-20: ai07 PyTorch DDP Theory

Komplett gelesene lokale Quelle:

- `_research/downloaded_sources/ai_python/ai07_PyTorch_DDP_Theory.html`

Infos aus der Quelle:

- DDP ist Datenparallelismus: mehrere Devices verarbeiten unterschiedliche
  Datenbatches gleichzeitig.
- `DistributedSampler` sorgt dafuer, dass jedes Device bzw. jeder Rank einen
  nicht-ueberlappenden Eingabebatch bekommt.
- Das Modell wird auf allen Devices repliziert; jedes Replikat berechnet
  Gradienten und synchronisiert sie mit den anderen Replikaten.
- Die Quelle nennt Ring-AllReduce als Synchronisationsmechanismus fuer die
  Gradienten.
- Gegenueber `DataParallel` repliziert DDP das Modell nur einmal pro Prozess,
  skaliert auch ueber mehrere Maschinen und vermeidet GIL-Contention durch
  Multiprocessing.

Entscheidung:

- Aion soll DDP weiter vorbereiten, aber noch nicht aktivieren. Die naechste
  saubere Vorstufe ist bessere Diagnostik und Nachvollziehbarkeit:
  Environment-Variablen validieren, Doctor/GUI-Status klarer machen und
  Checkpoints mit Distributed-Metadaten versehen.
- Fuer spaeteres echtes DDP wird die DistributedSampler-Regel explizit
  dokumentiert, damit Trainingsdaten nicht mehrfach parallel auf allen Ranks
  wiederholt werden.

Umsetzung in Code, Training und Doku:

- `DistributedEnvironment` wird jetzt validiert: `WORLD_SIZE >= 1`,
  `RANK >= 0`, `LOCAL_RANK >= 0` und `RANK < WORLD_SIZE`.
- `ddp_readiness_summary(...)` beschreibt Single-Process/DDP-Status,
  `torch.distributed`-Verfuegbarkeit und die DistributedSampler-Regel.
- `aion doctor` und der GUI-Hardwarestatus zeigen diese Readiness-Zeilen.
- `save_checkpoint(...)` schreibt `distributed`-Metadaten in `latest.pt` und
  `latest.json`.
- `docs/DISTRIBUTED_TRAINING.md` wurde um `ai07` und den Daten-Sampler-Aspekt
  erweitert.

Checks:

- Neue Tests fuer invaliden Rank, DDP-Readiness-Summary und Distributed-
  Metadaten in Checkpoint-Sidecars.

Naechste offene Quelle:

- `ai08` PyTorch torch.compile Tutorial.

## Quellenreview 2026-05-20: ai06 PyTorch DDP Tutorial

Komplett gelesene lokale Quelle:

- `_research/downloaded_sources/ai_python/ai06_PyTorch_DDP_Tutorial.html`

Infos aus der Quelle:

- DistributedDataParallel parallelisiert Training ueber mehrere Prozesse und
  erstellt ein DDP-Modell pro Prozess.
- DDP synchronisiert Gradienten und Buffer ueber `torch.distributed` und
  Autograd-Hooks im Backward-Pass.
- Die empfohlene Form ist ein Prozess pro Modell-Replikat; GPU-Devices sollen
  nicht von mehreren DDP-Prozessen geteilt werden.
- DDP-Synchronisationspunkte muessen in allen Prozessen in gleicher Reihenfolge
  und ungefaehr zur gleichen Zeit erreicht werden.
- Beim Checkpointing schreibt typischerweise Rank 0, andere Ranks warten und
  laden danach. `map_location` ist wichtig, damit ein Rank nicht versehentlich
  Parameter auf das Device eines anderen Ranks laedt.
- DDP kann mit Model Parallelism kombiniert werden, aber dann muessen Device-
  Platzierung und `DDP(...)`-Argumente anders behandelt werden.

Entscheidung:

- Aion bekommt noch keinen halb fertigen DDP-Schalter. Das waere riskant, weil
  Modellverwaltung, Pause/Stop, Sidecar-Checkpoints, CPU-Offload und GUI-
  Prozesse alle rank-sicher sein muessen.
- Stattdessen wird jetzt die wichtige Sicherheitsbasis eingebaut: Torchrun/DDP-
  Umgebungen werden erkannt und Multi-Process-Training wird blockiert, solange
  kein vollstaendiger DDP/FSDP-Pfad existiert.

Umsetzung in Code und Doku:

- `src/aion/distributed.py` fuehrt `DistributedEnvironment` ein und liest
  `RANK`, `LOCAL_RANK` und `WORLD_SIZE`.
- `aion.train.train` ruft `require_single_process_training(...)` vor der
  Device-Auswahl und vor Checkpoint-Schreibzugriffen auf.
- Bei `WORLD_SIZE > 1` endet der Lauf kontrolliert mit einer klaren Meldung,
  statt mehrere Writer auf denselben Checkpoint loszulassen.
- `docs/DISTRIBUTED_TRAINING.md` dokumentiert Erkenntnisse, aktuelle Grenze und
  Roadmap fuer spaeteres echtes DDP.

Checks:

- Neue Unit-Tests fuer Default-Single-Process, Torchrun-Variablen und den Guard
  gegen versehentliche Multi-Process-Laeufe.

Naechste offene Quelle:

- `ai07` PyTorch DDP Theory.

## Quellenreview 2026-05-17: ds05 DeepSeek-V2 GitHub

Komplett gelesene lokale Quelle:

- `_research/downloaded_sources/deepseek/ds05_DeepSeek_V2_GitHub.html`

Wissenschaftlicher Kern:

- DeepSeek-V2 wird als sparsames MoE-Modell beschrieben: 236B Gesamtparameter,
  aber 21B aktivierte Parameter pro Token.
- DeepSeek-V2-Lite zeigt denselben Gedanken kleiner: 16B Gesamtparameter und
  2.4B aktivierte Parameter pro Token.
- Die Quelle betont MLA zur Reduktion des KV-Cache-Flaschenhalses, DeepSeekMoE
  fuer effizientere FFN-Kapazitaet, 128K-Kontexttests und BF16/FP8-Inferenzpfade.
- Fuer Aion ist daraus jetzt besonders wichtig, nicht nur Gesamtgroesse zu
  loggen, sondern auch die tatsaechlich aktive MoE-Kapazitaet pro Token.

Code-Verfeinerung aus dieser Quelle:

- `aion.model.count_active_parameters_per_token` schaetzt dense Parameter,
  Router, aktive routed Experts und Shared Experts pro Token.
- `aion.model.format_parameter_summary` gibt `params_total`,
  `params_active_token` und `params_active_share` aus.
- `aion train` nutzt diese Zusammenfassung beim Start jedes Trainingslaufs.

## Quellenreview 2026-05-17: ds04 DeepSeek-V3 Paper-Seite

Komplett gelesene lokale Quelle:

- `_research/downloaded_sources/deepseek/ds04_DeepSeek_V3_Paper.html`

Hinweis zur Quelle:

- Der lokale Download ist die Hugging-Face-Paper-Seite. Er enthaelt Metadaten,
  Diskussion, Sammlungslinks und einen externen Markdown-Inhaltslink, aber nicht
  den vollstaendigen technischen Report als lokal lesbaren Paper-Text.

Wissenschaftlicher Kern fuer diese Iteration:

- DeepSeek-V3 bleibt fuer Aion die Referenz fuer sparse MoE, MTP, Langkontext
  und speicherschonende Inferenz. Da diese lokale Quelle nur Metadaten liefert,
  wurde sie zusammen mit den bereits gelesenen DeepSeek-V3-/MoE-Quellen
  defensiv verarbeitet statt neue Architekturbehauptungen daraus zu erzwingen.
- Fuer lokale Prompting-Qualitaet ist Halluzinationskontrolle wichtiger als
  aggressives Sampling: Wenn striktes Grounding aktiv ist und keine
  Kontextquelle gewaehlt wurde, muss die Antwort kontrolliert abbrechen.
- Kleine Byte-Level-Checkpoints koennen ungueltige Steuerzeichen erzeugen.
  Diese Artefakte duerfen nicht als kaputte GUI-Zeichen stehen bleiben.

Code-Verfeinerung aus dieser Quelle:

- `aion.generate.clean_generated_text` entfernt U+FFFD und Steuerzeichen, ohne
  gueltige Unicode-Zeichen oder Smileys zu loeschen.
- `aion generate --strict-grounding` gibt ohne Kontextdateien direkt
  `Ich weiss es nicht.` zurueck und laedt dabei keinen Checkpoint.
- Die lokale Runtime ersetzt alte Reparaturpfade und startet aus dem
  Projektordner heraus.
- GUI-Unterprozesse setzen UTF-8-Umgebung und nutzen dieselbe lokale Runtime.
- Hardware-Status nutzt nun eine plattformneutrale Zusammenfassung fuer
  Windows, Linux und macOS.

## Aktuelle Quellenbasis

- 123 erste Quellen zu DeepSeek, KI/Python und Software Engineering.
- 55 weitere Quellen von Firmen, Universitaeten und Frameworks.
- 10 PySide6/Qt-Quellen.
- 55 lokale PDF-Quellen sind als eigene Review-Queue in der zentralen
  Arbeitsliste verankert.
- Die zentrale Arbeitsliste umfasst aktuell 248 Eintraege: 243 lokal
  verfuegbare Quellen, 5 fehlgeschlagene Downloads und 1 beschaedigte lokale
  PDF-Datei, die neu geladen werden muss.

## Quellenreview 2026-05-20: ai05 PyTorch AMP Examples

Komplett gelesene lokale Quelle:

- `_research/downloaded_sources/ai_python/ai05_PyTorch_AMP_Examples.html`

Infos aus der Quelle:

- Automatic Mixed Precision Training nutzt `torch.autocast` und
  `torch.amp.GradScaler` zusammen.
- `autocast` gehoert um den Forward-Pass und Loss-Berechnung, nicht um den
  Backward-Pass.
- `GradScaler` hilft besonders bei `float16`, weil Gradient Scaling
  Unterlauf und schlechte Konvergenz reduzieren kann.
- Vor Gradient Clipping muessen Gradienten mit `scaler.unscale_(optimizer)`
  entskaliert werden, damit auf unskalierten Gradienten geclippt wird.
- Bei Gradient Accumulation muessen skalierte Gradienten ueber alle
  Micro-Batches gesammelt werden. `unscale_` darf erst direkt vor dem
  Optimizer-Step passieren, nachdem alle Gradienten fuer den effektiven Batch
  akkumuliert sind.
- `unscale_` darf pro Optimizer und Step nur einmal zwischen `backward` und
  `step` aufgerufen werden.

Entscheidung:

- Aion soll AMP nicht versteckt hartcodieren, sondern in CLI und GUI explizit
  steuerbar machen.
- Der automatische Dtype soll PyTorchs Backend-Standard nutzen. Auf der lokalen
  XPU-Installation ist das `float16`, deshalb ist GradScaler fuer XPU-float16
  genauso relevant wie fuer CUDA-float16.
- `bfloat16` bleibt waehlbar, weil es auf manchen Backends stabiler ist und
  keinen GradScaler braucht.

Umsetzung in Code, Training und GUI:

- `TrainConfig` enthaelt jetzt `amp` und `amp_dtype`.
- `aion.train.resolve_amp_settings` entscheidet zentral, ob AMP aktiv ist,
  welcher Autocast-Dtype genutzt wird und ob GradScaler aktiv sein muss.
- Das Training nutzt `torch.amp.autocast(...)` im Forward-Pass und laesst den
  Backward-Pass ausserhalb des Autocast-Kontexts.
- Gradienten werden erst direkt vor dem Optimizer-Step entskaliert und
  geclippt. Das bleibt kompatibel mit Gradient Accumulation.
- CLI-Flags: `--no-amp` und `--amp-dtype auto|float16|bfloat16`.
- Die PySide6-GUI hat im Training-Tab `AMP Mixed Precision` und `AMP dtype`
  mit Tooltips.
- Beim Trainingsstart loggt Aion `Mixed Precision: ...`, damit sichtbar ist,
  ob Autocast und GradScaler wirklich aktiv sind.

Checks:

- Unit-Tests fuer AMP-Deaktivierung auf CPU, Float16-GradScaler auf XPU und
  ungueltige AMP-Dtypes.

## Quellenreview 2026-05-20: ai04 PyTorch AMP

Komplett gepruefte lokale Quelle:

- `_research/downloaded_sources/ai_python/ai04_PyTorch_AMP.html`

Hinweis zur Quelle:

- Der lokale Download ist nur eine Redirect-Seite auf `../2.11/amp.html`.
- Enthalten sind `location.replace(...)`, `meta refresh`, ein Canonical-Link
  und ein sichtbarer `Continue to`-Link.
- Daraus wurden keine technischen AMP-Details abgeleitet. Fuer die fachliche
  AMP-Umsetzung wurde deshalb die lokale Folgeseite `ai05` genutzt.

## Quellenreview 2026-05-20: ai03 PyTorch CUDA Semantics

Komplett gelesene lokale Quelle:

- `_research/downloaded_sources/ai_python/ai03_PyTorch_CUDA_Semantics.html`

Infos aus der Quelle:

- `torch.cuda` verwaltet CUDA-Operationen und den aktuell ausgewaehlten GPU-
  Kontext. Neue CUDA-Tensoren werden standardmaessig auf dem aktuell
  ausgewaehlten CUDA-Device angelegt; explizite Transfers laufen ueber
  `Tensor.to(...)` oder `Tensor.cuda(...)`.
- GPU-Operationen sind standardmaessig asynchron. Fuer korrekte Zeitmessungen
  soll vor dem Messen synchronisiert werden, zum Beispiel mit
  `torch.cuda.synchronize()` oder CUDA Events.
- PyTorch nutzt einen CUDA-Caching-Allocator. `nvidia-smi` kann deshalb
  Speicher als belegt zeigen, obwohl er im PyTorch-Cache liegt.
- Fuer echte PyTorch-Speicherbeobachtung nennt die Quelle
  `memory_allocated()`, `max_memory_allocated()`, `memory_reserved()` und
  `max_memory_reserved()`.
- `empty_cache()` gibt nur ungenutzten Cache fuer andere GPU-Anwendungen frei,
  aber nicht Speicher, den aktive Tensoren belegen.
- `PYTORCH_ALLOC_CONF` kann den Allocator beeinflussen, sollte aber gezielt und
  nach Beobachtung genutzt werden.

Entscheidung:

- Aion soll CUDA-Speicher nicht nur ueber `nvidia-smi` betrachten, sondern
  direkt ueber PyTorchs Caching-Allocator-Metriken.
- Trainings-Zeitmessungen sollen bei CUDA vor dem Log synchronisieren, damit
  die asynchrone GPU-Warteschlange keine zu optimistischen Zeiten erzeugt.

Umsetzung in Code, Training und GUI:

- `aion.hardware.cuda_memory_info` liest `allocated`, `reserved` und Peak-Werte
  des CUDA-Caching-Allocators.
- `aion.hardware.format_cuda_memory_summary` formatiert diese Werte als
  `cuda_mem alloc=... reserved=... peak_alloc=... peak_reserved=...`.
- `aion.hardware.synchronize_if_cuda` synchronisiert nur CUDA-Devices und laesst
  CPU/XPU unberuehrt.
- Das Trainingslog ruft vor CUDA-Zeitmessungen `synchronize_if_cuda(...)` auf
  und zeigt bei CUDA zusaetzlich die PyTorch-Speicherwerte.
- `--vram-fraction` bestaetigt bei CUDA das harte
  `set_per_process_memory_fraction`-Limit im Log.
- In der PySide6-GUI wird die Umsetzung indirekt sichtbar: `aion doctor` und
  der Hardwarestatus nutzen dieselbe Runtime-Zusammenfassung; Trainingsprozesse
  zeigen die CUDA-Speicherzeile im Logfenster, sobald ein CUDA-Build aktiv ist.

Checks:

- Unit-Tests fuer CUDA-Speicherzusammenfassung ohne CUDA, CUDA-Synchronisation
  nur fuer CUDA-Devices und `--vram-fraction`-Weitergabe an
  `torch.cuda.set_per_process_memory_fraction`.

## Quellenreview 2026-05-20: ai02 PyTorch Documentation

Komplett gelesene lokale Quelle:

- `_research/downloaded_sources/ai_python/ai02_PyTorch_Documentation.html`

Hinweis zur Quelle:

- Der lokale Download ist keine vollstaendige PyTorch-Dokumentation, sondern
  eine HTML-Redirect-Seite.
- Die Datei enthaelt `location.replace("../2.11/index.html" ...)`, ein
  `meta refresh` auf `../2.11/index.html`, einen Canonical-Link und den sichtbaren
  Text `Redirecting`/`Continue to`.
- Daraus duerfen keine PyTorch-API-Details abgeleitet werden. Relevant ist hier
  die Datenqualitaet: Redirect-Huellen muessen in der Quellenpipeline erkannt
  und verworfen werden.

Code-, Modell- und GUI-Verfeinerung aus dieser Quelle:

- `aion.sources.detect_html_redirect_target` erkennt Redirect-Ziele aus
  `meta refresh`, `location.replace(...)` und `location.href`.
- `aion.sources.html_redirect_rejection_reason` verwirft kurze Redirect-HTMLs
  mit einem klaren Report-Grund wie
  `HTML-Redirect statt Inhalt -> ../2.11/index.html`.
- Das Modell profitiert indirekt: Redirect-Texte werden nicht in den
  Trainingskorpus geschrieben.
- In der PySide6-GUI ist die Umsetzung im Tab `Quellen` sichtbar, weil
  `Quellen aufraeumen und vorbereiten` denselben Report-Grund nutzt.
- CLI-Smoke gegen `ai02`: `Akzeptiert: 0`, `Verworfen: 1`, Ziel
  `../2.11/index.html`.

## Quellenreview 2026-05-19: ai01 PyTorch Get Started Locally

Komplett gelesene lokale Quelle:

- `_research/downloaded_sources/ai_python/ai01_PyTorch_Get_Started_Locally.html`

Wissenschaftlicher und praktischer Kern:

- PyTorch trennt lokale Installation nach Betriebssystem, Paketmanager,
  Programmiersprache und Compute Platform. Fuer Aion ist deshalb wichtig, dass
  CPU, CUDA und XPU/Intel nicht nur als GUI-Werte existieren, sondern als echte
  Laufzeitpfade geprueft werden.
- Die Quelle nennt fuer aktuelle Binaries Python 3.10 bis 3.14; die lokale
  Python-3.14.5-Runtime liegt damit im dokumentierten Bereich.
- Die empfohlene Verifikation ist nicht nur `torch.__version__`, sondern ein
  echter Tensorlauf mit `torch.rand(5, 3)` und eine Backend-Pruefung wie
  `torch.cuda.is_available()`.
- Fuer die meisten Nutzer sind vorgebaute PyTorch-Binaries per Paketmanager der
  normale Weg; Source-Builds bleiben Sonderfaelle fuer PyTorch-Core-Entwicklung.

Code-Verfeinerung aus dieser Quelle:

- `aion.hardware.pytorch_runtime_summary` fasst Python-Version, Torch-Version,
  CUDA-Build, CUDA/XPU-Verfuegbarkeit und echte Tensor-Proben zusammen.
- `aion doctor` und der PySide6-Hardware-Status zeigen diese Runtime-Probe
  direkt an.
- `aion.hardware.recommended_pytorch_pip_command` gibt backendbezogene
  pip-Hinweise fuer CPU, CUDA 13 (`cu130`) und XPU aus, ohne
  automatisch Pakete zu installieren.
- Tests decken Python-Versionbereich, Backend-Installhinweise,
  CPU-Tensorprobe und den Doctor-Summary-Pfad ab.

## Quellenreview 2026-05-19: ds13 DeepSeek API Docs

Komplett gelesene lokale Quelle:

- `_research/downloaded_sources/deepseek/ds13_DeepSeek_API_Docs.html`

Wissenschaftlicher und praktischer Kern:

- Die lokale DeepSeek-API-Dokumentation beschreibt eine API-Oberflaeche mit
  Bearer-Authentifizierung, Token Usage, Rate Limits, Error Codes und
  Referenzen fuer Chat Completion, Completion, Models und weitere Endpunkte.
- In den Guides werden Thinking Mode, Multi-round Conversation, Chat Prefix
  Completion, FIM Completion, JSON Output, Tool Calls, Context Caching und eine
  Anthropic-kompatible API genannt.
- Fuer Aion ist daraus zuerst der API-Vertrag wichtiger als eine Netzwerk-API:
  lokale Prompting-Ausgaben muessen optional maschinenlesbar sein, damit
  spaetere Tools, GUI-Aktionen und Evaluationsskripte nicht von unstrukturiertem
  Modelltext abhaengen.

Code-Verfeinerung aus dieser Quelle:

- `aion generate --json-output` fordert im Prompt ein kompaktes JSON-Objekt mit
  `answer`, `confidence` und `unknown` an.
- Die Generator-Schicht erzwingt danach ein gueltiges JSON-Objekt, selbst wenn
  ein kleiner lokaler Checkpoint nur Fliesstext ausgibt.
- Bei `--strict-grounding` ohne Kontextdatei wird kein Checkpoint geladen; im
  JSON-Modus kommt stattdessen direkt
  `{"answer":"Ich weiss es nicht.","confidence":null,"unknown":true}`.
- Die PySide6-GUI hat denselben Schalter als `JSON Ausgabe` im Benutzungs-Tab.

## Quellenreview 2026-05-19: ds12 DeepSeek LLM Paper-Seite

Komplett gelesene lokale Quelle:

- `_research/downloaded_sources/deepseek/ds12_DeepSeek_LLM_Paper.html`

Hinweis zur Quelle:

- Der lokale Download ist die Hugging-Face-Paper-Seite. Er enthaelt Titel,
  Paper-URL, einen Markdown-Inhaltslink, Kommentare und Sammlungsdaten, aber
  nicht den vollstaendigen Papertext als lokal lesbare Datei.
- Deshalb wurden keine spezifischen Zahlen oder Trainingsdetails aus dem Paper
  behauptet, die lokal nicht vorhanden sind.

Wissenschaftlicher Kern:

- Der Titel und die Paper-Seite ordnen DeepSeek LLM als Skalierungsarbeit fuer
  offene Sprachmodelle ein. Fuer Aion heisst das: lange Trainingslaeufe muessen
  stabil, wiederaufnehmbar und gut regelbar bleiben.
- Ein kontrollierter Lernratenverlauf ist dafuer ein kleiner, aber wichtiger
  Baustein: Warmup vermeidet harte Startschritte, Cosine Decay senkt die LR
  gegen Ende, und konstante LR bleibt fuer kleine Smoke-Tests verfuegbar.

Code-Verfeinerung aus dieser Quelle:

- `aion.train.compute_learning_rate` implementiert lineares Warmup und
  optionales Cosine Decay bis `min_learning_rate`.
- `aion train` setzt die geplante Learning Rate pro Step und loggt `lr=...`.
- CLI und PySide6-GUI haben Parameter fuer `learning_rate`,
  `min_learning_rate`, `lr_warmup_steps`, `weight_decay` und `grad_clip`.
- Ohne `min_learning_rate` bleibt das bisherige Verhalten kompatibel:
  konstante Learning Rate.

## Quellenreview 2026-05-19: ds10 DeepSeek MoE GitHub

Komplett gelesene lokale Quelle:

- `_research/downloaded_sources/deepseek/ds10_DeepSeek_MoE_GitHub.html`

Wissenschaftlicher Kern:

- DeepSeekMoE 16B wird als MoE-Sprachmodell mit 16.4B Parametern beschrieben.
  Die zwei hervorgehobenen Architekturideen sind fine-grained expert
  segmentation und shared experts isolation.
- Die Quelle betont den praktischen Effizienzgewinn: DeepSeekMoE 16B kann fuer
  Forschung auf einer einzelnen 40GB-GPU ohne Quantisierung laufen und erreicht
  gegenueber vergleichbaren Dense-Baselines etwa 40% Rechenlast bei
  vergleichbarer oder besserer Benchmark-Leistung.
- Fuer Aion ist daraus nicht nur die Top-k-Sparsity wichtig, sondern auch die
  Beobachtbarkeit: Wenn ein Router zu wenige Experten nutzt oder eine Route
  dominiert, entstehen tote Experten statt Spezialisierung.

Code-Verfeinerung aus dieser Quelle:

- `SparseMixtureOfExperts` speichert jetzt pro Forward-Pass normalisierte
  Router-Entropie und mittlere Top-1-Router-Konfidenz.
- `format_moe_routing_stats` loggt zusaetzlich `moe_dead`, `moe_entropy` und
  `moe_top1`. Damit erkennt man frueh, ob Experten ungenutzt bleiben, ob der
  Router zu scharf kollabiert oder ob Routing noch zu diffus ist.
- Die bestehenden Shared Experts bleiben isoliert vom Router und die
  aktiven routed Experts bleiben weiterhin auf `experts_per_token` begrenzt.

## Quellenreview 2026-05-18: ds09 DeepSeek Coder V2 GitHub

Komplett gelesene lokale Quelle:

- `_research/downloaded_sources/deepseek/ds09_DeepSeek_Coder_V2_GitHub.html`

Wissenschaftlicher Kern:

- DeepSeek-Coder-V2 wird als offenes MoE-Code-Modell beschrieben, das aus
  DeepSeek-V2 weiter vortrainiert wurde und Coding- sowie Mathematikleistung
  steigert, ohne allgemeine Sprachfaehigkeiten stark zu verlieren.
- Die Quelle nennt zwei wichtige Sparse-MoE-Groessen: 16B Gesamtparameter mit
  2.4B aktiven Parametern pro Token sowie 236B Gesamtparameter mit 21B aktiven
  Parametern pro Token.
- Fuer Code-Training ist die Breite zentral: Die Sprachabdeckung wird von 86 auf
  338 Programmiersprachen erweitert und der Kontext von 16K auf 128K.
- Die Inferenzhinweise zeigen, dass groessere Varianten massive GPU-Ressourcen
  brauchen; fuer Aion bleibt deshalb die kleine, messbare Pipeline aus
  Sprach-Metadaten, aktiven MoE-Parametern und Speicher-Schaetzungen wichtig.

Code-Verfeinerung aus dieser Quelle:

- `aion.sources.detect_source_language` erkennt stabile Sprachlabels aus
  Dateiendungen fuer Code-, Text- und PDF-Quellen.
- `SourceReport`, CLI-Ausgabe und Markdown-Reports zeigen jetzt die erkannte
  Sprache, damit mehrsprachige Codekorpora spaeter gezielt gemischt,
  gefiltert und bewertet werden koennen.
- Die bestehenden Codefilter bleiben bewusst unveraendert: Einrueckung,
  Python-Syntaxpruefung, Code-Signale und FIM-Beispiele arbeiten jetzt mit der
  neuen Sprach-Metadatenebene zusammen.
- Beim CLI-Smoke-Test fiel auf, dass die alte Absatz-Deduplizierung Code nach
  Leerzeilen entstellen konnte. Code-Normalisierung nutzt deshalb keine
  Fliesstext-Deduplizierung mehr und bewahrt Einrueckung fuer gueltige
  Python-Syntax.

## Quellenreview 2026-05-18: ds08 DeepSeek Coder Paper-Seite

Komplett gelesene lokale Quelle:

- `_research/downloaded_sources/deepseek/ds08_DeepSeek_Coder_Paper.html`

Hinweis zur Quelle:

- Der lokale Download ist die Hugging-Face-Paper-Seite. Er enthaelt Metadaten,
  Diskussion, Kommentare und einen Markdown-Inhaltslink, aber nicht den
  vollstaendigen Papertext als lokale Datei.

Vorab-Abgleich der Listen:

- Arbeitsliste: 193 Eintraege, davon 188 lokale Quellen und 5 bewusst als
  `[!]` markierte fehlgeschlagene Downloads.
- Alle nicht-fehlgeschlagenen Arbeitslistenpfade existieren lokal.
- PDF-Katalog mit UTF-8 gelesen: 55 PDF-Dateien, 55 Katalogzeilen, keine
  fehlenden oder ueberzaehligen PDF-Eintraege.

Wissenschaftlicher Kern:

- Die DeepSeek-Coder-Paper-Seite bestaetigt zusammen mit der GitHub-Quelle:
  Code-Modelle profitieren von projektweiten Codekontexten, 16K-Fenstern und
  Fill-in-the-Middle/FIM, damit das Modell nicht nur naechste Tokens, sondern
  auch Luecken zwischen Prefix und Suffix lernt.
- Fuer Aion ist FIM in der Quellenpipeline der kleinste ehrliche Schritt:
  Noch kein neues Modellmodul, aber ein Trainingsformat, das spaeter Code-
  Infilling und IDE-nahe Nutzung vorbereitet.

Code-Verfeinerung aus dieser Quelle:

- `aion.sources.build_fim_example` erzeugt aus Codequellen Beispiele im Format
  `<fim_prefix> ... <fim_suffix> ... <fim_middle> ...`.
- `aion prepare-sources --fim-rate` mischt deterministisch einen Anteil
  akzeptierter Codequellen als FIM-Beispiele in den Korpus.
- Die PySide6-GUI hat im Quellen-Tab jetzt `FIM Anteil fuer Code`.
- CLI- und Markdown-Reports zeigen `FIM-Beispiele` und `FIM-Zeichen`.

## Quellenreview 2026-05-18: ds07 DeepSeek Coder GitHub

Komplett gelesene lokale Quelle:

- `_research/downloaded_sources/deepseek/ds07_DeepSeek_Coder_GitHub.html`

Wissenschaftlicher Kern:

- DeepSeek Coder wird als Code-Modellfamilie beschrieben, trainiert auf 2T
  Tokens mit 87% Code und 13% natuerlicher Sprache.
- Die Quelle betont projektweite Codebeispiele, 16K-Kontext, eine zusaetzliche
  Fill-in-the-Blank/FIM-Aufgabe, ByteLevel-BPE-nahe Tokenisierung und
  Evaluation auf HumanEval, MultiPL-E, MBPP, DS-1000 und APPS.
- Die Datenpipeline filtert GitHub-Code nach StarCoder-nahen Regeln, ordnet
  Dateien nach Abhaengigkeiten, konkateniert zusammenhaengende Dateien,
  dedupliziert repo-nah und verwirft Code mit Syntaxfehlern oder schlechter
  Lesbarkeit.
- Ein in der Quelle gezeigter Instruct-Systemprompt beschraenkt Antworten auf
  Computer-Science-Themen. Diese Beschraenkung wurde fuer Aion nicht
  uebernommen; aus dieser Iteration stammt nur die technische Code-Datenpflege.

Code-Verfeinerung aus dieser Quelle:

- `aion.sources` behandelt Code-Dateien jetzt anders als Fliesstext:
  Einrueckungen und kurze Syntaxzeilen bleiben erhalten.
- Python-Quellen werden vor Aufnahme in den Trainingskorpus mit `ast.parse`
  syntaktisch geprueft.
- Code bekommt einen eigenen Qualitaetsscore, der Syntaxsignale, Einrueckung,
  Kommentare, Laenge und sehr lange Zeilen bewertet.
- CLI- und Markdown-Reports zeigen jetzt `type=code` und `Code-Signale`, damit
  Codequellen in der Korpusaufbereitung sichtbar von Textquellen getrennt sind.

## Quellenreview 2026-05-18: ds06 DeepSeek-V2 Paper-Seite

Komplett gelesene lokale Quelle:

- `_research/downloaded_sources/deepseek/ds06_DeepSeek_V2_Paper.html`

Hinweis zur Quelle:

- Der lokale Download ist die Hugging-Face-Paper-Seite. Er enthaelt Metadaten,
  Diskussion, Kommentare und einen Markdown-Inhaltslink, aber nicht den
  vollstaendigen technischen Report als lokal gespeicherten Paper-Text.

Wissenschaftlicher Kern:

- DeepSeek-V2 kombiniert sparse MoE mit Multi-head Latent Attention (MLA), um
  hohe Modellkapazitaet mit weniger aktiven Parametern und geringerem
  KV-Cache-Druck zu verbinden.
- Die Quelle nennt 8.1T Pretraining-Tokens, SFT- und GRPO-Stufen, Batch- und
  LR-Schedules sowie 4K-Training mit spaeterer 128K-Kontexterweiterung via
  YaRN.
- Fuer Aion ist daraus jetzt die naechste harte Messgroesse abgeleitet:
  lange Kontexte muessen vor Architekturumbauten als Speicherbudget sichtbar
  werden. Ohne diese Zahl waere ein 1M-Token-Ziel nur Wunschdenken.

Code-Verfeinerung aus dieser Quelle:

- `aion.model.estimate_kv_cache_bytes` schaetzt klassische KV-Cache-Kosten nach
  Kontextlaenge, Batchgroesse, Layerzahl, Embedding-Dimension und dtype.
- `aion.model.format_kv_cache_estimate` formatiert diese Zahl lesbar fuer Logs
  und Dokumentation.
- `aion train` zeigt beim Start jetzt `KV-Cache Schaetzung`, damit RAM/VRAM-
  Entscheidungen neben MoE-Parametern sichtbar werden.
- Die Schaetzung beschreibt bewusst den klassischen KV-Cache. MLA, Paged KV und
  Offloading bleiben gesonderte Folgeschritte, koennen nun aber gegen diese
  Basis verglichen werden.

## Erkenntnisse, die bereits im Code stecken

- PyTorch-Device-Modell: `auto`, `cpu`, `cuda`, `xpu` und `+cpu`-Hybrid-Offload.
- Kein stiller CUDA-Fallback, wenn `--device cuda` explizit angefordert wird.
- PySide6/Qt mit `QProcess`, damit Training und Quellenaufbereitung die GUI nicht blockieren.
- Checkpoints, Pause, Stop und Resume fuer lange Trainingslaeufe.
- Quellen werden nicht roh trainiert, sondern bereinigt, dedupliziert und jetzt zusaetzlich gescored.
- Codequellen behalten Layout/Einrueckung und werden bei Python-Syntaxfehlern
  verworfen.
- Codequellen koennen optional als Fill-in-the-Middle-Beispiele fuer Infilling
  in den Trainingskorpus gemischt werden.
- Sparse MoE im Transformer-MLP: pro Token sind nur die konfigurierten Top-k-Experten aktiv.
- Speicherschonendes Training per Activation Checkpointing und Gradient Accumulation.
- Prompting kann Kontextdateien strikt grounden und fehlendes Wissen mit `Ich weiss es nicht.` beantworten.
- DeepSeek-V3-inspirierte Multi-Token Prediction ist optional als lokaler Zusatz-Loss verfuegbar.
- CPU/GPU-Hybrid-Offload ist fuer Training und Prompting ueber `auto+cpu`, `cuda+cpu` und `xpu+cpu` verfuegbar.
- Klassische KV-Cache-Speicherlast wird pro Kontext, Batch und dtype geschaetzt
  und beim Training geloggt.

## Naechste sinnvolle Iterationen

- Streaming-Dataset fuer sehr grosse Textkorpora, statt alles in eine Datei zu schreiben.
- Trainierbarer BPE-Tokenizer statt reinem Byte-Tokenizer.
- Kleine Evaluation-Suite fuer Loss, Wiederholung und Prompt-Qualitaet.
- GPU-Metriken per NVML, sobald `torch.cuda.is_available()` wahr ist.
- Experiment-Reports fuer Hyperparameter, Checkpoints und Quellenstand.
- MLA-nahe oder Paged-KV-Inferenz erst nach sauberer KV-Cache-Basismessung
  entwerfen.
- Repo-nahe Gruppierung und Abhaengigkeitsreihenfolge fuer Codequellen
  vorbereiten, bevor groessere Codekorpora trainiert werden.

## Iteration 2026-05-12: Quellenqualitaet

Gelesene Basis:

- `_research/RECHERCHE_SYNTHESE.md`
- `_research/ERWEITERTE_RECHERCHE.md`
- `_research/PYSIDE6_QT_SYNTHESE.md`
- `_research/QUELLENINDEX.md`

Code-Verfeinerung:

- `aion.sources` bewertet bereinigte Quellen jetzt mit einem Qualitaetsscore von `0.0` bis `1.0`.
- `aion prepare-sources` akzeptiert `--min-quality-score`.
- `aion prepare-sources` kann mit `--report-output` einen Markdown-Report schreiben.
- Die PySide6-GUI hat ein Feld fuer den Mindest-Qualitaetsscore.

Verifikation:

```text
_research Lauf: 179 akzeptiert, 13 verworfen, 4.570.549 Bytes geschrieben
pytest: 11 passed
ruff: passed
mypy: passed
PySide6 import: passed
```

## Iteration 2026-05-12: Sparse MoE

Gelesene Basis:

- `_research/RECHERCHE_SYNTHESE.md`
- `_research/ERWEITERTE_RECHERCHE.md`
- `_research/QUELLENINDEX.md`
- `_research/downloaded_sources/deepseek/ds11_DeepSeek_MoE_Paper.html`
- `_research/downloaded_sources/deepseek/ds04_DeepSeek_V3_Paper.html`
- `_research/downloaded_sources_extra/mistral/lab28_Mistral_Mixtral_of_Experts.html`

Code-Verfeinerung:

- `aion.model` enthaelt `SparseMixtureOfExperts` mit Top-k-Routing.
- `ModelConfig` und CLI/GUI koennen `num_experts`, `experts_per_token`, `moe_layer_frequency` und Aux-Loss einstellen.
- Alte dense Checkpoints bleiben ladbar, weil fehlende MoE-Config als `use_moe=False` interpretiert wird.
- Die GUI bietet MoE-Regler im Training-Tab.

Verifikation:

```text
pytest: 14 passed
ruff: passed
mypy: passed
CPU-MoE-Smoke-Test: temporaerer Smoke-Checkpoint geschrieben, spaeter bereinigt
CUDA-Probe: sauberer Fehler, weil die lokale Runtime zu diesem Zeitpunkt torch 2.11.0+cpu nutzte
```

## Iteration 2026-05-13: MoE-Router wissenschaftlicher machen

Gelesene Basis:

- Mixtral of Experts: Top-k-Routing pro Token mit wenigen aktiven Experten.
- DeepSeekMoE: Shared Experts fuer allgemeines Wissen und weniger Redundanz.
- DeepSeek-V3: Load-Balancing ist zentral fuer stabile MoE-Skalierung.
- Switch-Transformer-Praxis: Router-Z-Loss gegen instabile Router-Logits.

Code-Verfeinerung:

- `SparseMixtureOfExperts` hat jetzt optionale Shared Experts.
- Router-Balance-Loss und Router-Z-Loss sind getrennt gewichtet.
- Training loggt MoE-Auslastung: `moe_util`, `moe_max_share`, `moe_balance`, `moe_z`.
- CLI und PySide6-GUI koennen Shared Experts und Z-Loss konfigurieren.

Verifikation:

```text
pytest: 16 passed
ruff: passed
mypy: passed
CPU-MoE-Science-Smoke-Test: temporaerer Smoke-Checkpoint geschrieben, spaeter bereinigt
CUDA-Probe: sauberer Fehler, weil die lokale Runtime zu diesem Zeitpunkt torch 2.11.0+cpu nutzte
```

## Quellenreview 2026-05-13: ds11 DeepSeekMoE

Komplett gelesene lokale Quelle:

- `_research/downloaded_sources/deepseek/ds11_DeepSeek_MoE_Paper.html`

Wissenschaftlicher Kern:

- Klassisches Top-K-MoE hat Spezialisierungsprobleme, weil Experten Wissen ueberlappend lernen.
- DeepSeekMoE setzt auf feinere Expert-Segmentierung: mehr, kleinere routed Experts und flexible Kombinationen.
- Shared Experts sollen allgemeines Wissen aufnehmen und Redundanz in routed Experts reduzieren.

Code-Verfeinerung aus dieser Quelle:

- Routed Experts haben jetzt eine eigene Hidden-Groesse: `routed_expert_hidden_multiplier`.
- Shared Experts haben eine eigene Hidden-Groesse: `shared_expert_hidden_multiplier`.
- Alte MoE-Checkpoints bleiben kompatibel, weil fehlende Felder aus `expert_hidden_multiplier` rekonstruiert werden.

Verifikation:

```text
pytest: 17 passed
ruff: passed
mypy: passed
CPU-ds11-Smoke-Test: temporaerer Smoke-Checkpoint geschrieben, spaeter bereinigt
```

## Quellenreview 2026-05-13: ds01 DeepSeek-R1 GitHub und neue PDFs

Komplett gelesene lokale Quelle:

- `_research/downloaded_sources/deepseek/ds01_DeepSeek_R1_GitHub.html`

Kurz gesichtete neue PDF-Quellen:

- `_research/pdf_quellen/pdfs/978-3-658-30997-8.pdf`
- `_research/pdf_quellen/pdfs/978-3-658-31795-9.pdf`
- `_research/pdf_quellen/pdfs/978-3-658-32474-2.pdf`
- `_research/pdf_quellen/pdfs/978-3-658-43521-9.pdf`
- `_research/pdf_quellen/pdfs/978-3-658-50335-2.pdf`
- `_research/pdf_quellen/pdfs/111.pdf`
- `_research/pdf_quellen/pdfs/1902.07669v3.pdf`
- `_research/pdf_quellen/pdfs/2002.04688v2.pdf`
- `_research/pdf_quellen/pdfs/2003.06505v1.pdf`
- `_research/pdf_quellen/pdfs/2025_BA_Toni_Matthes_58330.pdf`
- `_research/pdf_quellen/pdfs/2503.17247v1.pdf`
- `_research/pdf_quellen/pdfs/978-3-031-32538-0.pdf`
- `_research/pdf_quellen/pdfs/978-3-032-17300-3.pdf`
- `_research/pdf_quellen/pdfs/978-3-658-29550-9.pdf`
- `_research/pdf_quellen/pdfs/978-3-658-33403-1.pdf`
- `_research/pdf_quellen/pdfs/978-3-658-47311-2.pdf`
- `_research/pdf_quellen/pdfs/Deep_Learning_for_Natural_Language_Processing_and_Language_Modelling.pdf`
- `_research/pdf_quellen/pdfs/msc-thesis_marius-hauser.pdf`
- `_research/pdf_quellen/pdfs/Reinforcement Learning für ein Umplanungsproblem im Scheduling.pdf`
- `_research/pdf_quellen/pdfs/s00146-025-02757-1.pdf`
- `_research/pdf_quellen/pdfs/s00287-020-01280-5.pdf`
- `_research/pdf_quellen/pdfs/s00354-025-00299-0.pdf`
- `_research/pdf_quellen/pdfs/s10586-025-05664-8.pdf`
- `_research/pdf_quellen/pdfs/s10758-025-09884-0.pdf`
- `_research/pdf_quellen/pdfs/s12273-025-1329-4.pdf`
- `_research/pdf_quellen/pdfs/s40702-022-00847-y.pdf`

Wissenschaftlicher Kern:

- DeepSeek-R1 zeigt eine Pipeline aus Basis-Modell, RL fuer Reasoning-Muster, Cold-Start/SFT-Stufen, Distillation und Benchmark-Evaluation.
- Die Nutzungsnotizen empfehlen fuer reasoning-nahe Generierung Temperatur um `0.6`, `top_p=0.95` und einen expliziten `<think>`-Start, um leere oder abgebrochene Denkpfade zu vermeiden.
- Die PDF-Quelle zu Non-Discrimination-by-Design macht klar: Fairness muss in Datenpipeline und Evaluation sichtbar sein, nicht erst nach dem Training.

Code-Verfeinerung aus dieser Quelle:

- `aion generate` hat jetzt `--reasoning-mode` und `--force-think-prefix`.
- Quellenaufbereitung erkennt PDFs und kann sie mit `pypdf` extrahieren.
- Quellenreports enthalten Fairness-Hinweise fuer geschuetzte Merkmale in Entscheidungs-, Risiko- oder Stereotypkontexten.
- Die PDF-Arbeitsliste wurde nach Markdown verschoben und mit allen aktuellen PDFs kurz beschrieben.

## Quellenreview 2026-05-13: ds02 DeepSeek-R1 Paper-Seite

Komplett gelesene lokale Quelle:

- `_research/downloaded_sources/deepseek/ds02_DeepSeek_R1_Paper.html`

Hinweis zur Quelle:

- Der lokale Download ist die Hugging-Face-Paper-Seite mit Metadaten, Diskussion und weiterfuehrenden Links. Der vollstaendige Paper-Text war in dieser lokalen HTML-Datei nicht enthalten.

Wissenschaftlicher Kern fuer diese Iteration:

- Reasoning-Faehigkeit entsteht nicht nur durch groessere Modelle, sondern durch gezielte Trainings- und Inferenzmodi.
- Fuer knappe lokale Hardware braucht das Projekt frueh speicherschonende Trainingsmodi, sonst blockieren laengere Kontexte und MoE-Experimente.
- Gegen Halluzinationen hilft nicht nur Sampling-Tuning, sondern Grounding auf konkrete Quellen und explizites Eingestaendnis fehlender Evidenz.

Code-Verfeinerung aus dieser Quelle:

- `aion train` kann `--gradient-checkpointing` und `--gradient-accumulation-steps` nutzen.
- Die PySide6-GUI bietet die gleichen Speicher-Schalter im Training-Tab.
- `aion generate` kann `--context-file`, `--grounding-max-chars` und `--strict-grounding` nutzen.
- Die GUI kann Kontextdateien fuer Prompting auswaehlen und striktes Grounding aktivieren.

## Quellenreview 2026-05-13: ds03 DeepSeek-V3 GitHub

Komplett gelesene lokale Quelle:

- `_research/downloaded_sources/deepseek/ds03_DeepSeek_V3_GitHub.html`

Wissenschaftlicher Kern:

- DeepSeek-V3 ist ein grosses MoE-Modell: 671B Gesamtparameter, aber nur 37B pro Token aktiv.
- Die Quelle nennt MLA und DeepSeekMoE fuer effiziente Architektur, eine auxiliary-loss-free Load-Balancing-Strategie, Multi-Token Prediction, FP8-Training und R1-Distillation.
- Fuer Langkontext zeigt die Quelle Needle-in-a-Haystack-Evaluation bis 128K Kontext.
- Fuer lokale Inferenz werden spezialisierte Frameworks wie SGLang, LMDeploy, TensorRT-LLM, vLLM und LightLLM genannt; viele Pfade zielen auf FP8/BF16 und Parallelismus.

Code-Verfeinerung aus dieser Quelle:

- `ModelConfig` enthaelt jetzt `mtp_depth` und `mtp_loss_weight`.
- `aion.model.multi_token_prediction_loss` trainiert optional weiter entfernte Folgetokens als kleine, lokale MTP-Annaeherung.
- `aion train` und die PySide6-GUI koennen MTP-Horizont und MTP-Gewicht setzen.
- Tests decken MTP-Validierung, MTP-Loss und Modell-Forward mit MTP ab.

Grenze:

- Das ist nicht DeepSeek-V3s separates 14B-MTP-Modul, sondern ein bewusst kleiner Zusatz-Loss, der auf CPU/GPU im aktuellen Projekt testbar bleibt.

## Quellenreview 2026-06-05: ai08 PyTorch torch.compile Tutorial

Komplett gelesene lokale Quelle:

- `_research/downloaded_sources/ai_python/ai08_PyTorch_torch.compile_Tutorial.html`

Wissenschaftlicher Kern:

- `torch.compile` optimiert PyTorch-Code mit minimalen Codeaenderungen und kann Python-Overhead, Kernel-Starts und unnoetige Speicherbewegungen reduzieren.
- Der erste Aufruf kompiliert und ist deshalb langsamer; fuer echte Bewertung muss man Warmup und wiederholte Schritte getrennt betrachten.
- Graph-Breaks sind ein zentrales Konzept: nicht unterstuetzte oder datenabhaengige Python-Kontrolle unterbricht den Graphen. Das ist sicherer als still falsche Traces, kostet aber Optimierung.
- Aions aktueller Sparse-MoE-Pfad hat dynamisches Expert-Routing mit variierenden Expert-Tokenformen. Genau das ist fuer Compile und Recompute riskant, besonders mit `+cpu`-Offload oder XPU.

Code-Verfeinerung aus dieser Quelle:

- `aion train` hat jetzt `--compile-model`.
- Die PySide6-GUI hat im Training-Tab den Schalter `torch.compile` mit erklaerendem Hovertext.
- `aion.train.torch_compile_skip_reason` erlaubt Compile nur fuer stabile dense CPU/CUDA-Laeufe und deaktiviert es mit klarer Logmeldung fuer Sparse MoE, Intel XPU und `+cpu`-Offload.
- Checkpoints werden weiterhin aus dem Originalmodell gespeichert, nicht aus dem kompilierten Wrapper. Dadurch bleiben `latest.pt` und Resume kompatibel.

Verifikation:

```text
pytest: 104 passed
ruff: passed
mypy: passed
```

Naechste Quelle:

- `ai09` PyTorch torch.compile API.

## Quellenreview 2026-06-05: ai09 PyTorch torch.compile API

Komplett gepruefte lokale Quelle:

- `_research/downloaded_sources/ai_python/ai09_PyTorch_torch.compile_API.html`

Hinweis zur Quelle:

- Die lokale Datei ist keine API-Dokumentation, sondern nur eine Redirect-Huelle.
- Enthalten sind `location.replace("../../2.11/generated/torch.compile.html" ...)`, ein `meta refresh`, ein Canonical-Link und ein sichtbarer Continue-Link.
- Das Redirect-Ziel selbst liegt lokal nicht als heruntergeladene Quelle vor. Deshalb wurden aus `ai09` keine API-Parameter, Defaults oder Backend-Details abgeleitet.

Wissenschaftlicher Kern fuer diese Iteration:

- Quellenhygiene ist Teil der Modellqualitaet. Redirect-Huellen enthalten praktisch keinen fachlichen Inhalt und duerfen nicht als Trainings- oder Implementierungswissen behandelt werden.
- Fuer halluzinationsarmes Engineering gilt dieselbe Regel wie beim spaeteren Modell: lieber klar "nicht genug Inhalt" dokumentieren, als API-Details aus einer leeren Quelle zu erfinden.

Code-Verfeinerung aus dieser Quelle:

- `tests/test_sources.py` enthaelt jetzt einen Regressionstest fuer genau das PyTorch-API-Redirect-Muster aus `ai09`.
- Die bestehende Redirect-Erkennung muss dadurch weiter `../../2.11/generated/torch.compile.html` extrahieren und solche HTML-Huellen in der Quellenaufbereitung ablehnen.

Verifikation:

```text
pytest: 105 passed
ruff: passed
mypy: passed
```

Naechste Quelle:

- `ai10` PyTorch MultiheadAttention.

## Quellenreview 2026-06-05: ai10 PyTorch MultiheadAttention

Komplett gepruefte lokale Quelle:

- `_research/downloaded_sources/ai_python/ai10_PyTorch_MultiheadAttention.html`

Hinweis zur Quelle:

- Die lokale Datei ist keine eigentliche `torch.nn.MultiheadAttention`-Dokumentation, sondern nur eine Redirect-Huelle.
- Enthalten sind `location.replace("../../2.11/generated/torch.nn.MultiheadAttention.html" ...)`, ein `meta refresh`, ein Canonical-Link und ein sichtbarer Continue-Link.
- Das Redirect-Ziel selbst liegt lokal nicht als heruntergeladene Quelle vor. Deshalb wurden aus `ai10` keine Aussagen zu `MultiheadAttention`, Masken, Fastpaths, `batch_first`, `need_weights` oder `scaled_dot_product_attention` abgeleitet.

Wissenschaftlicher Kern fuer diese Iteration:

- Auch Architekturquellen muessen Inhalt liefern. Ein Redirect ist kein Nachweis fuer eine Attention-Entscheidung.
- Fuer wissenschaftliche Codeentwicklung ist es besser, eine Quelle sauber als unbrauchbar zu markieren, als aus ihrem Titel eine scheinbar fundierte Implementierung abzuleiten.

Code-Verfeinerung aus dieser Quelle:

- `tests/test_sources.py` enthaelt jetzt zusaetzlich einen Regressionstest fuer PyTorch-Modul-API-Redirects mit Punktnamen wie `torch.nn.MultiheadAttention`.
- Die bestehende Quellenpipeline muss solche HTML-Huellen weiter als Redirects erkennen und aus Trainingskorpora heraushalten.

Verifikation:

```text
pytest: 106 passed
ruff: passed
mypy: passed
```

Naechste Quelle:

- `ai11` PyTorch Transformer.

## Quellenreview 2026-06-05: ai11 PyTorch Transformer

Komplett gepruefte lokale Quelle:

- `_research/downloaded_sources/ai_python/ai11_PyTorch_Transformer.html`

Hinweis zur Quelle:

- Die lokale Datei ist keine eigentliche `torch.nn.Transformer`-Dokumentation, sondern nur eine Redirect-Huelle.
- Enthalten sind `location.replace("../../2.11/generated/torch.nn.Transformer.html" ...)`, ein `meta refresh`, ein Canonical-Link und ein sichtbarer Continue-Link.
- Das Redirect-Ziel selbst liegt lokal nicht als heruntergeladene Quelle vor. Deshalb wurden aus `ai11` keine Aussagen zu `d_model`, `nhead`, Encoder-/Decoder-Schichten, `batch_first`, `norm_first`, Masken oder Causal-Flags abgeleitet.

Wissenschaftlicher Kern fuer diese Iteration:

- Der Name einer Quelle reicht nicht als wissenschaftliche Basis. Ohne lokalen Volltext darf Aion keine Architekturentscheidung daraus begruenden.
- Gerade bei Transformer-Grundbausteinen ist diese Strenge wichtig, weil kleine API-Details wie Maskenformate oder Causal-Hints echte Trainings- und Inferenzfehler verursachen koennen.

Code-Verfeinerung aus dieser Quelle:

- Der PyTorch-Redirect-Test in `tests/test_sources.py` wurde parametrisiert.
- Der Test deckt jetzt `torch.compile`, `torch.nn.MultiheadAttention` und `torch.nn.Transformer` als Generated-Doc-Redirects ab.
- Dadurch bleibt die Quellenpipeline gegen diese PyTorch-Redirect-Huellen abgesichert, ohne pro Quelle immer mehr fast gleiche Testfunktionen zu stapeln.

Verifikation:

```text
pytest: 107 passed
ruff: passed
mypy: passed
```

Naechste Quelle:

- `ai12` PyTorch AdamW.

## Quellenreview 2026-06-05: ai12 PyTorch AdamW

Komplett gepruefte lokale Quelle:

- `_research/downloaded_sources/ai_python/ai12_PyTorch_AdamW.html`

Hinweis zur Quelle:

- Die lokale Datei ist keine eigentliche `torch.optim.AdamW`-Dokumentation, sondern nur eine Redirect-Huelle.
- Enthalten sind `location.replace("../../2.11/generated/torch.optim.AdamW.html" ...)`, ein `meta refresh`, ein Canonical-Link und ein sichtbarer Continue-Link.
- Das Redirect-Ziel selbst liegt lokal nicht als heruntergeladene Quelle vor. Deshalb wurden aus `ai12` keine Aussagen zu AdamW-Parametern wie `lr`, `betas`, `eps`, `weight_decay`, `foreach`, `fused`, `capturable` oder `amsgrad` abgeleitet.

Wissenschaftlicher Kern fuer diese Iteration:

- Aion nutzt bereits `torch.optim.AdamW`, aber diese lokale Quelle ist kein fachlicher Beleg fuer weitere Optimizer-Details.
- Fuer eine echte AdamW-Verfeinerung bleibt `ai41` relevant, weil dort der Decoupled-Weight-Decay-Paper-Eintrag in der Arbeitsliste steht.

Code-Verfeinerung aus dieser Quelle:

- Der parametrisierte PyTorch-Generated-Docs-Redirect-Test in `tests/test_sources.py` wurde um `torch.optim.AdamW` erweitert.
- Dadurch bleibt abgesichert, dass PyTorch-API-Redirect-Huellen weiterhin nicht in vorbereitete Trainingskorpora geraten.

Verifikation:

```text
pytest: 108 passed
ruff: passed
mypy: passed
```

Naechste Quelle:

- `ai13` PyTorch Data Loading.

## Quellenreview 2026-06-05: ai13 PyTorch Data Loading

Komplett gepruefte lokale Quelle:

- `_research/downloaded_sources/ai_python/ai13_PyTorch_Data_Loading.html`

Hinweis zur Quelle:

- Die lokale Datei ist keine eigentliche PyTorch-Data-Loading-Dokumentation, sondern nur eine Redirect-Huelle.
- Enthalten sind `location.replace("../2.11/data.html" ...)`, ein `meta refresh`, ein Canonical-Link und ein sichtbarer Continue-Link.
- Das Redirect-Ziel selbst liegt lokal nicht als heruntergeladene Quelle vor. Deshalb wurden aus `ai13` keine Aussagen zu `Dataset`, `IterableDataset`, `DataLoader`, `Sampler`, `batch_sampler`, `collate_fn`, `num_workers`, `pin_memory`, `prefetch_factor`, `persistent_workers` oder Worker-Seeding abgeleitet.

Wissenschaftlicher Kern fuer diese Iteration:

- Datenladen ist fuer grosse Trainingsdaten sehr wichtig, aber diese lokale Quelle belegt keine konkrete PyTorch-DataLoader-Regel.
- Aion darf bestehende `DataLoader`-Parameter wie `num_workers` nicht aufgrund eines Redirect-Titels erweitern oder umdeuten; dafuer wird eine echte Inhaltsquelle gebraucht.

Code-Verfeinerung aus dieser Quelle:

- Der parametrisierte PyTorch-Redirect-Test in `tests/test_sources.py` wurde um `../2.11/data.html` erweitert.
- Dadurch bleibt abgesichert, dass auch PyTorch-Data-Docs-Redirect-Huellen erkannt und nicht als Trainingsinhalt verarbeitet werden.

Verifikation:

```text
pytest: 109 passed
ruff: passed
mypy: passed
```

Naechste Quelle:

- `ai14` PyTorch Optimization Tutorial.

## Quellenreview 2026-06-05: ai14 PyTorch Optimization Tutorial

Komplett gepruefte lokale Quelle:

- `_research/downloaded_sources/ai_python/ai14_PyTorch_Optimization_Tutorial.html`

Relevante Inhalte aus der Quelle:

- Training wird als iterativer Optimierungsprozess beschrieben: Modellvorhersage, Loss-Berechnung, Ableitungen sammeln und Parameter per Optimizer verbessern.
- Die Quelle nennt Hyperparameter als steuerbare Groessen fuer Optimierung und Konvergenz, insbesondere Epochs/Steps, Batch Size und Learning Rate.
- Im Trainingsloop werden `model.train()`, Loss-Berechnung, `loss.backward()`, `optimizer.step()` und `optimizer.zero_grad()` als zentrale Schritte gezeigt; Gradienten werden sonst weiter aufaddiert.
- Im Test-/Validation-Loop werden `model.eval()` und `torch.no_grad()` genutzt, damit BatchNorm/Dropout-artige Schichten im Eval-Modus laufen und keine Gradienten bzw. unnoetigen Speichertensoren entstehen.

Wissenschaftlicher Kern fuer Aion:

- Ein reiner Trainings-Loss reicht nicht, um Fortschritt sauber einzuschaetzen. Ein getrennter Eval-Loss auf einer optionalen Validierungsdatei hilft, Ueberanpassung und kaputte Datenausschnitte frueher zu erkennen.
- Eval muss gradfrei laufen und danach wieder in den Trainingsmodus wechseln, sonst wird entweder Speicher verschwendet oder das weitere Training laeuft im falschen Modus.
- Gradienten sollen nach einem Optimizer-Step nicht laenger Speicher belegen, wenn kein weiterer Micro-Step sie braucht.

Code-Verfeinerung aus dieser Quelle:

- `aion train` unterstuetzt jetzt optional `--eval-data`, `--eval-every` und `--eval-batches`.
- Der Trainingskern baut bei gesetzter Validierungsdatei einen separaten Eval-DataLoader und loggt `eval_loss=...` in den normalen Step-Zeilen.
- `evaluate_loss(...)` setzt das Modell auf `eval()`, nutzt `torch.no_grad()`, begrenzt die Anzahl Eval-Batches und stellt den vorherigen Trainingsmodus wieder her.
- Nach echten Optimizer-Steps setzt Aion Gradienten mit `optimizer.zero_grad(set_to_none=True)` frei, damit RAM/VRAM frueher entlastet wird.
- Die GUI hat neue Felder fuer `Validierungsdatei`, `Eval alle n Steps` und `Eval Batches`. Die Validierungsdatei kommt aus derselben Trainingsdateien-Uebersicht wie die Trainingsdatei.

Verifikation:

```text
ruff: passed
mypy: passed
pytest: 111 passed
GUI-Import: gui import ok
CLI-Smoke: aion.cli train mit --eval-data data/sample.txt loggt eval_loss
```

Naechste Quelle:

- `ai15` PyTorch Profiler Tutorial.

## Quellenreview 2026-06-06: ai15 PyTorch Profiler Tutorial

Komplett gepruefte lokale Quelle:

- `_research/downloaded_sources/ai_python/ai15_PyTorch_Profiler_Tutorial.html`

Relevante Inhalte aus der Quelle:

- PyTorch Profiling dient dazu, Zeit- und Speicherkosten einzelner Operationen sichtbar zu machen.
- Die Quelle zeigt `record_function(...)`, um eigene Abschnitte wie lineare Passes oder Maskenoperationen im Profiler-Trace klar zu benennen.
- Ergebnisse koennen als Tabelle ueber `key_averages().table(...)` und als Trace fuer externe Analyse ausgegeben werden.
- Speicherprofiling (`profile_memory=True`) und Stack-Erfassung (`with_stack=True`) helfen bei der Fehlersuche, erzeugen aber zusaetzlichen Overhead.
- Die Quelle warnt praktisch vor Messverzerrung: CUDA sollte vor Profiling aufgewaermt werden, und Profiling gehoert in kurze Diagnosefenster, nicht in Dauertraining.
- Ein Beispiel reduziert Speicher durch passendere Datentypen und Zeitkosten durch torch-native Operationen statt CPU/GPU-Umwege.

Wissenschaftlicher Kern fuer Aion:

- Fuer RAM-/VRAM-sparendes Training reicht ein Loss-Wert nicht. Es muss messbar werden, welche Trainingsphase Zeit und Speicher kostet.
- Aion braucht deshalb einen Profiler, der standardmaessig aus bleibt, aber bei Bedarf kurz und reproduzierbar Batch-Laden, Device-Transfer, Forward, Backward, Optimizer-Step, Eval und Checkpointing trennt.
- Weil Profiling selbst langsam und speicherintensiv sein kann, muss es Warmup, begrenzte Steps und eine klare GUI-Warnung haben.

Code-Verfeinerung aus dieser Quelle:

- `aion train` hat neue optionale Diagnoseargumente: `--profile-steps`, `--profile-warmup-steps`, `--profile-output-dir`, `--profile-row-limit`, `--no-profile-memory` und `--profile-with-stack`.
- Der Trainingsloop nutzt `torch.profiler.profile(...)` und `torch.profiler.record_function(...)`, um die zentralen Trainingsphasen sichtbar zu markieren.
- Profiler-Ergebnisse werden als Texttabelle, sortiert nach `self_cpu_time_total`, und als Chrome-Trace JSON geschrieben.
- Die GUI hat einen eigenen Abschnitt `Profiler` mit Feldern fuer Steps, Warmup, Speicherprofil, Python-Stack und Tabellenzeilen. Die Ausgabe landet automatisch im Modellordner unter `models/<id>/profiles`.
- Die Profiler-Konfiguration wird validiert, damit negative Step-Werte oder kaputte Tabellenlimits nicht erst mitten im Training auffallen.

Verifikation:

```text
ruff: passed
mypy: passed
pytest: 114 passed
GUI-Import: gui import ok
CLI-Smoke: aion.cli train mit --profile-steps 1 schreibt Summary und Chrome-Trace
```

Naechste Quelle:

- `ai16` Hugging Face Causal LM.

## Quellenreview 2026-06-06: ai16 Hugging Face Causal LM

Komplett gepruefte lokale Quelle:

- `_research/downloaded_sources/ai_python/ai16_Hugging_Face_Causal_LM.html`

Relevante Inhalte aus der Quelle:

- Die Quelle beschreibt Causal Language Modeling als Textgenerierung durch Next-Token-Vorhersage.
- Text wird tokenisiert, in fortlaufende Tokenbloecke gruppiert und fuer Training/Evaluation in getrennte Splits gefuehrt.
- Fuer Causal LM nutzt Hugging Face `DataCollatorForLanguageModeling(..., mlm=False)`, also keine Masked-LM-Aufgabe.
- Training wird ueber Modell, Trainingsdaten, Eval-Daten, Data Collator und Trainingsargumente gestartet.
- Nach der Evaluation berechnet die Quelle Perplexity mit `math.exp(eval_results["eval_loss"])`.
- Fuer Inference werden Prompt, Tokenizer, `generate(...)`, Sampling-Parameter wie `top_k`/`top_p` und Decoding zurueck in Text gezeigt.

Wissenschaftlicher Kern fuer Aion:

- Aion trainiert schon causal next-token: `TokenBlockDataset` gibt `x=chunk[:-1]` und `y=chunk[1:]` zurueck.
- Der bisherige `eval_loss` ist fuer Causal-LM-Nutzer technisch korrekt, aber weniger anschaulich als Perplexity.
- Perplexity muss aus dem Eval-Loss kommen, nicht aus dem Trainings-Loss, sonst sieht man Ueberanpassung schlechter.
- Weil `exp(loss)` bei sehr hohen Losswerten ueberlaufen kann, braucht Aion eine sichere Formatierung statt roher `math.exp(...)`.

Code-Verfeinerung aus dieser Quelle:

- `loss_to_perplexity(...)` wandelt Eval-Loss in Perplexity um und gibt bei Overflow `inf` statt eines Fehlers aus.
- `format_perplexity(...)` erzeugt stabile Logtexte wie `eval_ppl=49.61`, `inf` oder `nan`.
- Der Trainingslog zeigt bei gesetzter Validierungsdatei jetzt `eval_loss=... eval_ppl=...`.
- GUI-Hovertexte fuer `Validierungsdatei` und `Eval alle n Steps` erklaeren, dass Validierung Loss und Perplexity ohne Gradienten berechnet.
- Tests decken normale Perplexity-Umrechnung und Overflow-Formatierung ab.

Verifikation:

```text
ruff: passed
mypy: passed
pytest: 116 passed
GUI-Import: gui import ok
CLI-Smoke: aion.cli train mit --eval-data loggt eval_loss und eval_ppl
```

Naechste Quelle:

- `ai17` HF Course Train Causal LM From Scratch.

## Quellenreview 2026-06-06: ai17 HF Course Train Causal LM From Scratch

Komplett gepruefte lokale Quelle:

- `_research/downloaded_sources/ai_python/ai17_HF_Course_Train_Causal_LM_From_Scratch.html`

Relevante Inhalte aus der Quelle:

- Die Quelle trainiert ein Causal-LM von Grund auf und nutzt dafuer Code-Daten mit Metadaten wie Repository, Pfad, Lizenz, Kopienzahl, Dateigroesse und Inhalt.
- Vor langen Laeufen empfiehlt die Quelle, die Trainingsschleife zuerst auf einer Datenprobe laufen zu lassen, damit Fehler frueh statt erst am Ende eines langen Trainings auftauchen.
- Trainingsdaten werden erst tokenisiert und dann auf eine feste Kontextlaenge gebracht.
- Fuer kurze Autocomplete-/Code-Beispiele nutzt die Quelle eine kleine Kontextlaenge von 128 Tokens und weist darauf hin, dass groessere Kontexte mehr GPU-Speicher kosten.
- Lange Dokumente werden nicht einfach abgeschnitten. Stattdessen nutzt die Quelle Overflow-Chunks, damit lange Inhalte in mehrere volle Kontextbloecke zerlegt werden.
- Zu kurze Rest-Chunks werden verworfen, weil Padding fuer das dortige Trainingssetup unpraktisch ist und bei grossen Korpora genug Daten uebrig bleiben.
- Die Quelle arbeitet batched und entfernt nicht mehr benoetigte Originalspalten nach der Tokenisierung, damit die Trainingsdaten kompakter werden.

Wissenschaftlicher Kern fuer Aion:

- Aion trainiert bisher korrekt next-token, aber `TokenBlockDataset` erzeugte standardmaessig jedes einzelne moegliche Sliding-Window. Das ist fuer kleine Dateien datenreich, erzeugt bei grossen Korpora aber extrem viele fast identische Bloecke.
- Der HF-Course-Ansatz mit vollen Kontext-Chunks ist fuer grosse Korpora sparsamer: weniger Duplikation, weniger Dataset-Bloecke, schnellere Iterationen und weniger Risiko, dass kleine lokale Tests durch riesige Fensteranzahl zaeh werden.
- Das alte Verhalten soll erhalten bleiben, weil es fuer sehr kleine Dateien und Smoke-Tests nuetzlich ist. Deshalb braucht Aion keinen harten Wechsel, sondern eine steuerbare Schrittweite.
- `0 = Kontextlaenge` ist eine gut merkbare GUI-/CLI-Regel fuer HF-artige volle Chunks; positive Werte erlauben bewusst feinere oder groebere Ueberlappung.

Code-Verfeinerung aus dieser Quelle:

- `TokenBlockDataset` unterstuetzt jetzt `stride`, also den Token-Abstand zwischen Fensterstarts.
- `resolve_data_stride(...)` macht aus `--data-stride 0` die aktuelle Kontextlaenge. Beim Resume wird dafuer die Kontextlaenge aus dem Checkpoint genutzt, nicht blind der GUI-Wert.
- `aion train` hat die neue Option `--data-stride`. Standard `1` bleibt maximal ueberlappend wie bisher; `0` nutzt volle Kontext-Chunks; groessere positive Werte ueberspringen mehr Tokenfenster.
- Der Trainingslog zeigt bei Stride groesser 1 eine klare Zeile `Dataset-Stride: ...`, inklusive Hinweis, dass zu kurze Rest-Chunks verworfen werden.
- Die GUI hat im Training-Tab das Feld `Daten Stride (0 = Kontext)` mit Hover-Erklaerung zu Sliding-Windows, HF-artigen Chunks, weniger Ueberlappung und verworfenen Rest-Chunks.
- Tests pruefen In-Memory-Stride, Lazy-Datei-Stride, negative Stride-Werte und die `0 -> Kontextlaenge`-Regel.

Verifikation:

```text
ruff: passed
mypy: passed
pytest: 120 passed
GUI-Import: gui import ok
CLI-Smoke: aion.cli train mit --data-stride 0 loggt Dataset-Stride und schreibt Checkpoint
```

Naechste Quelle:

- `ai18` Transformers Generation Strategies.

## Quellenreview 2026-06-06: ai18 Transformers Generation Strategies

Komplett gepruefte lokale Quelle:

- `_research/downloaded_sources/ai_python/ai18_Transformers_Generation_Strategies.html`

Relevante Inhalte aus der Quelle:

- Die Quelle beschreibt Decoding als den Mechanismus, der waehrend der Generierung den jeweils naechsten Token auswaehlt. Diese Wahl beeinflusst die Ausgabequalitaet stark.
- Greedy Search waehlt immer den wahrscheinlichsten naechsten Token. Das ist einfach, deterministisch und fuer kurze sachliche Ausgaben nuetzlich, kann bei laengeren Ausgaben aber zu Wiederholungen fuehren.
- Sampling waehlt aus der Wahrscheinlichkeitsverteilung ueber das Vokabular. Es reduziert starre Wiederholung und erzeugt mehr Varianz, braucht aber sinnvolle Temperatur-/Top-p-Parameter.
- Beam Search verfolgt mehrere Kandidatensequenzen, bewertet ihre Gesamtwahrscheinlichkeit und verwirft schwache Kandidaten. Die Quelle nennt es besonders passend fuer input-gebundene Aufgaben wie Beschreibung oder Erkennung; `num_beams > 1` aktiviert diesen Modus.
- Fuer eigene Generation-Methoden betont die Quelle Validierung, Wiederverwendung vorhandener Eingabevorbereitung, Tests und Dokumentation, damit Nutzer die Methode nachvollziehen koennen.

Wissenschaftlicher Kern fuer Aion:

- Temperatur allein ist kein ausreichend klares Bedienmodell. Eine GUI/CLI soll explizit zeigen, ob gerade deterministisch, stochastisch oder mit mehreren Kandidaten decodiert wird.
- Halluzinationskontrolle profitiert nicht automatisch von Beam Search, aber quellgebundene, kurze Antworten koennen dadurch stabiler werden, weil mehrere plausible Sequenzen gegeneinander bewertet werden.
- Sampling bleibt wichtig fuer kreative Varianten, darf aber nicht versehentlich bei Temperatur 0 aktiv sein.
- Aion soll alte Kommandos behalten: `auto` bildet das bisherige Verhalten ab, macht aber die Aufloesung explizit und testbar.
- Custom-Generation-Pfade muessen in beiden Backends gleich validiert werden, damit PyTorch und OpenVINO nicht unterschiedlich auf dieselben GUI-Felder reagieren.

Code-Verfeinerung aus dieser Quelle:

- `aion generate` hat neue Argumente `--decoding-strategy auto|greedy|sample|beam` und `--num-beams`.
- `resolve_decoding_settings(...)` validiert die Kombinationen zentral: Beam braucht mindestens 2 Beams, Sampling braucht Temperatur groesser 0, und `num_beams > 1` ist nur fuer Beam Search erlaubt.
- `auto` waehlt Beam Search bei `num_beams > 1`, Greedy bei Temperatur 0 und sonst Sampling. Damit bleiben alte Temperatur-Workflows kompatibel.
- `sample_next_token(...)` kennt jetzt einen expliziten Greedy-Modus statt nur Temperatur-Nebenwirkungen.
- `AionGPT.generate(...)` unterstuetzt einen einfachen Beam-Search-Pfad fuer Batch Size 1, passend zum Prompting-Fall.
- `generate_text_openvino(...)` nutzt dieselbe Decoding-Aufloesung und hat einen eigenen Beam-Search-Pfad ueber die kompilierten OpenVINO-Logits.
- Die PySide6-GUI im Tab `Benutzung` hat neue Felder `Decoding Strategie` und `Num Beams` mit Hover-Erklaerungen zu Greedy, Sampling, Beam Search und `auto`.

Verifikation:

```text
ruff: passed
mypy: passed
pytest: 124 passed
GUI-Import: gui import ok
CLI-Smoke: aion.cli train schreibt .tmp/ai18_generation_smoke/checkpoints/latest.pt; aion.cli generate mit --decoding-strategy beam --num-beams 2 gibt Text aus
```

Naechste Quelle:

- `ai19` Transformers Trainer.

## Quellenreview 2026-06-06: ai19 Transformers Trainer

Komplett gepruefte lokale Quelle:

- `_research/downloaded_sources/ai_python/ai19_Transformers_Trainer.html`

Relevante Inhalte aus der Quelle:

- Die Quelle beschreibt den Hugging-Face-Trainer als allgemeinen Trainings-, Evaluations- und Prediction-Loop fuer `PreTrainedModel`, aber auch fuer eigene `torch.nn.Module`, sofern sie kompatibel arbeiten.
- `TrainingArguments` buendeln Laufparameter wie `eval_strategy`, `save_strategy`, `save_steps`, `save_total_limit`, `load_best_model_at_end`, `metric_for_best_model`, Dataloader-Optionen und verteilte Trainingsoptionen.
- `train(resume_from_checkpoint=...)` nimmt einen lokalen Checkpointpfad oder automatisch den letzten Checkpoint im Output-Ordner und setzt Modell, Optimizer und Scheduler aus gespeicherten States fort.
- `log_metrics(split, metrics)` loggt Metriken in einem einheitlichen Format; bei verteiltem Training nur auf dem Hauptprozess.
- `save_metrics(split, metrics, combined=True)` speichert rohe, unformatierte Zahlen in Split-Dateien wie `train_results.json` und optional kombiniert in `all_results.json`.
- `save_state()` speichert den Trainer-State zusaetzlich zum Modell, weil reine Modellgewichte nicht den ganzen Trainingszustand erklaeren.
- `log_metrics()` kann Speicherberichte nutzen, wenn `psutil` installiert ist; Aion nutzt `psutil` bereits fuer RAM-Messung.

Wissenschaftlicher Kern fuer Aion:

- Aion hat Checkpoints und Textlogs, aber lange GUI-Laeufe duerfen nicht nur vom sichtbaren Logfenster abhaengen. Metriken brauchen ein maschinenlesbares, dauerhaftes Format.
- Die Quelle trennt Modell-Speicherung, State-Speicherung und Metrik-Speicherung. Aion speichert Modell/Optimizer bereits im Checkpoint; der naechste sinnvolle Schritt ist Trainer-artiges Metrik-Logging.
- Raw JSON-Metriken sind wichtiger als huebsch formatierte Logzeilen, weil sie spaeter fuer Vergleich, GUI-Plots, Resume-Diagnose und Regressionstests gelesen werden koennen.
- Bei Aion sollen die Dateien im jeweiligen Modell-/Checkpointordner liegen, damit mehrere Modelle nicht denselben Metrikverlauf vermischen.

Code-Verfeinerung aus dieser Quelle:

- `training_metrics_history_path(...)`, `training_results_path(...)` und `all_training_results_path(...)` definieren stabile Dateinamen im Checkpointordner.
- `append_training_metrics(...)` schreibt pro Log-Schritt eine JSONL-Zeile in `trainer_metrics.jsonl`, unter anderem mit Step, Loss, Learning Rate, Laufzeit, RAM und optional Eval-Loss/Perplexity.
- `save_training_metrics(...)` schreibt am Ende `train_results.json` und aktualisiert `all_results.json`, angelehnt an `save_metrics(..., combined=True)`.
- Nicht-finite Floatwerte wie `inf` werden JSON-sicher serialisiert, damit Perplexity-Overflow nicht die Metrikdatei zerbricht.
- Der Trainingsloop merkt sich `best_eval_loss`, wenn Validierung aktiv ist, und speichert daraus auch `best_eval_ppl`.
- GUI- und Befehlsdoku erklaeren die neuen Dateien im Checkpointordner.

Verifikation:

```text
ruff: passed
mypy: passed
pytest: 128 passed
GUI-Import: gui import ok
CLI-Smoke: aion.cli train schreibt trainer_metrics.jsonl, train_results.json und all_results.json unter .tmp/ai19_trainer_metrics_smoke/checkpoints
```

Naechste Quelle:

- `ai20` Transformers Training Arguments.

## Quellenreview 2026-06-07: ai20 Transformers Training Arguments

Komplett gepruefte lokale Quelle:

- `_research/downloaded_sources/ai_python/ai20_Transformers_Training_Arguments.html`

Relevante Inhalte aus der Quelle:

- `TrainingArguments` buendelt nicht nur Optimizerwerte, sondern auch Laufvertrag und Reproduzierbarkeit: `seed`, optional `data_seed`, `logging_steps`, `save_steps`, `save_total_limit`, Eval-/Save-Strategien und Resume-Optionen.
- Die Quelle fuehrt DataLoader-nahe Argumente explizit auf: `dataloader_num_workers`, `dataloader_pin_memory`, `dataloader_drop_last`, `dataloader_persistent_workers` und `dataloader_prefetch_factor`.
- `data_seed` trennt den Zufall fuer Datenreihenfolge von anderen Trainingszufaellen. Das ist bei wiederholbaren Experimenten wichtig, weil Modellinitialisierung, Dropout und Batch-Reihenfolge sonst schwer auseinanderzuhalten sind.
- `dataloader_num_workers=0` ist ein bewusstes Default-Profil; mehr Worker koennen den Durchsatz verbessern, kosten aber RAM/I/O und sind auf Windows nicht immer besser.
- `dataloader_pin_memory=True` ist in HF ein Standardargument fuer schnellere Host-zu-Accelerator-Transfers. Fuer Aion muss das backendbewusst umgesetzt werden, weil PyTorch-Pinning praktisch ein CUDA-Pfad ist und bei CPU/XPU nicht als falsches Versprechen erscheinen soll.

Wissenschaftlicher Kern fuer Aion:

- Trainingslaeufe sollen reproduzierbarer werden, ohne alte Checkpoints oder Modellarchitekturen zu veraendern.
- DataLoader-Einstellungen gehoeren in CLI und GUI, weil sie Speicher, I/O, Geschwindigkeit und Reproduzierbarkeit beeinflussen.
- Ein separater Daten-Seed ist ein kleiner, aber wichtiger Schritt in Richtung vergleichbarer Experimente: gleiche Datenreihenfolge kann unabhaengig von anderen Modellzufaellen gesetzt werden.
- Pin-Memory darf nicht als allgemeiner "schneller"-Schalter verkauft werden. Bei CPU und Intel XPU laesst Aion ihn aus und loggt die Grenze klar.

Code-Verfeinerung aus dieser Quelle:

- `TrainConfig` hat jetzt `data_seed` und `pin_memory`.
- `build_data_generator(...)` erzeugt einen deterministischen `torch.Generator` fuer DataLoader-Shuffle, wenn `--data-seed` gesetzt ist.
- `dataloader_pin_memory_enabled(...)` aktiviert Pin-Memory nur auf CUDA. Bei CPU/XPU wird eine klare Logzeile geschrieben, wenn der Schalter angefordert wurde.
- `aion train` hat neue Argumente `--data-seed` und `--pin-memory`; das bestehende `--num-workers` wird validiert.
- Die PySide6-GUI zeigt im Training-Tab `DataLoader Workers`, `Daten Seed (0 = Trainings Seed)` und `CUDA Pinned Memory` mit Hover-Erklaerungen.
- Die Befehls- und GUI-Doku erklaeren, wann Worker, Daten-Seed und Pin-Memory sinnvoll sind.

Verifikation:

```text
ruff: passed
mypy: passed
pytest: 130 passed
GUI-Import: gui import ok
CLI-Smoke: aion.cli train mit --data-seed 2026 --num-workers 0 --pin-memory
  schreibt .tmp/ai20_training_arguments_smoke/checkpoints/latest.pt und loggt
  Daten-Seed, DataLoader-Worker sowie CUDA-only-Pin-Memory-Grenze auf CPU.
```

Naechste Quelle:

- `ai21` HF Datasets Streaming.

## Quellenreview 2026-06-07: ai21 HF Datasets Streaming

Komplett gepruefte lokale Quelle:

- `_research/downloaded_sources/ai_python/ai21_HF_Datasets_Streaming.html`

Relevante Inhalte aus der Quelle:

- Dataset-Streaming arbeitet ohne kompletten Download: Daten werden geliefert, waehrend man ueber das Dataset iteriert.
- Die Quelle nennt Streaming besonders fuer sehr grosse Datasets, knappen Plattenplatz und schnelles Erkunden weniger Beispiele. Als Beispiel wird FineWeb genannt, wo ein ganzer Split sehr gross sein kann, aber Streaming sofort ein erstes Beispiel liefert.
- `load_dataset(..., streaming=True)` liefert ein `IterableDataset`, das fuer lineares Iterieren gedacht ist.
- Fuer lokale oder bereits geladene Datasets kann `to_iterable_dataset()` sinnvoll sein; fuer sehr grosse Remote-Datasets bleibt `streaming=True` der wichtige Pfad.
- Die Quelle zeigt auch Streaming lokaler Dateisammlungen, etwa `load_dataset("json", data_files=..., split="train", streaming=True)`, damit grosse JSONL/JSONL.GZ-Sammlungen nicht erst vollstaendig in Arrow umgewandelt werden muessen.
- `IterableDataset.shuffle(buffer_size=...)` mischt nicht das ganze Dataset im RAM, sondern nutzt einen begrenzten Shuffle-Puffer und mischt Shards/Beispiele beim Iterieren.
- `take(n)` liefert die ersten n Beispiele, `skip(n)` ueberspringt n Beispiele. Die Quelle weist darauf hin, dass man vor `skip/take` shufflen sollte, wenn eine gemischte Auswahl gewuenscht ist.

Wissenschaftlicher Kern fuer Aion:

- Aions HF-Importer hatte zwar einen `--streaming`-Schalter, sammelte exportierte Texte aber erst in einer Python-Liste und schrieb am Ende. Das widerspricht dem Streaming-Ziel bei grossen Korpora.
- Ein Streaming-Exporter muss direkt in die Output-Datei schreiben, damit RAM-Verbrauch mit der Ausgabedateigroesse nicht mitwaechst.
- Fuer grosse Webkorpora braucht die GUI nicht nur `max_rows`, sondern auch einen Weg, spaetere Ausschnitte und reproduzierbar gemischte Samples zu erzeugen.
- Die Reihenfolge soll der Quelle folgen: zuerst optional shufflen, danach skip/take-artig begrenzen.

Code-Verfeinerung aus dieser Quelle:

- `download_huggingface_dataset(...)` schreibt Beispiele jetzt direkt in die Output-Datei, statt alle Teile in `parts` im RAM zu sammeln.
- Neue Importoptionen: `data_files`, `skip_rows`, `shuffle_buffer` und `shuffle_seed`.
- Bei Streaming nutzt Aion, wenn vorhanden, `dataset.shuffle(buffer_size=..., seed=...)`, danach `dataset.skip(...)` und danach `dataset.take(...)`.
- Die CLI `download-hf-dataset` hat neue Argumente `--data-files`, `--skip-rows`, `--shuffle-buffer` und `--shuffle-seed`.
- Die GUI im Quellen-Tab hat neue Felder `Data Files`, `Start-Zeilen ueberspringen`, `Shuffle Buffer (0 = aus)` und `Shuffle Seed (0 = auto)` mit Hover-Erklaerungen.
- Tests nutzen ein Fake-`IterableDataset`, damit die Streaming-Reihenfolge ohne Netzwerk und ohne echten HF-Download geprueft wird.

Verifikation:

```text
ruff: passed
mypy: passed
pytest: 132 passed
GUI-Import: gui import ok
CLI-Parser: download-hf-dataset --help zeigt --data-files, --skip-rows,
  --shuffle-buffer und --shuffle-seed.
Streaming-Test: Fake-IterableDataset prueft Reihenfolge load -> shuffle -> skip -> take
  ohne Netzwerk und ohne echten HF-Download.
Lokaler JSONL-CLI-Smoke: unter Windows/datasets nicht abgeschlossen innerhalb
  180s; erzeugte nur .tmp/ai21_hf_streaming_smoke/sample.jsonl, keine Output-Datei.
```

Naechste Quelle:

- `ai22` HF Datasets Loading.

## Quellenreview 2026-06-07: ai22 HF Datasets Loading

Komplett gepruefte lokale Quelle:

- `_research/downloaded_sources/ai_python/ai22_HF_Datasets_Loading.html`

Relevante Inhalte aus der Quelle:

- `load_dataset(...)` kann Daten vom Hugging-Face-Hub, aus lokalen Dateien, aus remote Dateien, aus In-Memory-Strukturen, offline und aus Split-Slices laden.
- Hub-Datasets koennen mehrere Versionen haben; `revision` waehlt Branch, Tag oder Commit und ist damit fuer reproduzierbare Datenimporte relevant.
- Datasets erkennen Splitnamen teilweise aus Dateinamen; robuster ist ein explizites `data_files`-Mapping wie `{"train": "train.csv", "test": "test.csv"}`.
- `data_files` und `data_dir` koennen gezielt Unterdateien oder Unterordner in sehr grossen Dataset-Repositories laden, statt alles zu lesen.
- Lokale und remote Dateien werden ueber Loader wie `csv`, `json`, `text` und `parquet` geladen.
- JSON-Dateien koennen unterschiedliche Formate haben. Wenn die eigentlichen Beispiele in einem Top-Level-Feld liegen, nutzt die Quelle `field="data"`.

Wissenschaftlicher Kern fuer Aion:

- Aion soll Daten nicht nur von bekannten Hub-Datasets importieren, sondern auch robuste lokale Trainingssammlungen aus CSV/JSON/Text/Parquet vorbereiten koennen.
- Ein einzelner `--data-files`-String reicht nicht fuer gute Dataset-Hygiene: Train/Validation/Test-Mappings muessen ausdrueckbar sein, sonst wird versehentlich der falsche Split exportiert.
- Reproduzierbare Datenimporte brauchen eine optionale Revision, damit spaetere Downloads nicht heimlich andere Daten liefern.
- JSON-`field` ist praktisch fuer SQuAD-artige oder eigene Exportformate, deren Beispiele in einem Feld wie `data` liegen.

Code-Verfeinerung aus dieser Quelle:

- `parse_data_files_spec(...)` versteht jetzt einfache Pfade/Globs, Semikolon-Listen, JSON-Listen/-Mappings und kurze `split=pfad`-Mappings wie `train=train.jsonl;validation=valid.jsonl`.
- `download_huggingface_dataset(...)` gibt `data_files`, `data_dir`, `revision` und JSON-`field` an `load_dataset(...)` weiter und laesst `config_name` weg, wenn es leer ist.
- Die CLI `download-hf-dataset` hat neue Argumente `--data-dir`, `--revision` und `--field`; `--data-files` ist dadurch deutlich maechtiger.
- Die GUI im Quellen-Tab hat neue Felder `Data Dir`, `Revision` und `JSON Field`. `Data Files` erklaert nun Pfade, Globs und Split-Mappings.
- Tests pruefen `data_files`-Parsing und dass Loading-Optionen korrekt an einen Fake-`load_dataset`-Aufruf weitergereicht werden.

Verifikation:

```text
ruff: passed
mypy: passed
pytest: 134 passed
GUI-Import: gui import ok
CLI-Parser: download-hf-dataset --help zeigt --data-dir, --revision und --field.
Parser-Smoke: parse_data_files_spec('train=train.jsonl;validation=valid.jsonl')
  ergibt ein Split-Mapping fuer train und validation.
```

Naechste Quelle:

- `ai23` HF Tokenizers Quicktour.

## Quellenreview 2026-06-07: ai23 HF Tokenizers Quicktour

Komplett gepruefte lokale Quelle:

- `_research/downloaded_sources/ai_python/ai23_HF_Tokenizers_Quicktour.html`

Relevante Inhalte aus der Quelle:

- Die Quelle zeigt einen kompletten Tokenizer-Lebenszyklus: `Tokenizer(BPE(...))`
  erstellen, Trainer konfigurieren, Pre-Tokenizer setzen, Dateien trainieren,
  Tokenizer als JSON speichern und spaeter mit `Tokenizer.from_file(...)`
  wieder laden.
- `BpeTrainer` bekommt Spezialtokens wie `[UNK]`, `[CLS]`, `[SEP]`, `[PAD]`
  und `[MASK]`. Fuer Aion wurden daraus eigene kausale Spezialtokens
  `[PAD]`, `[BOS]`, `[EOS]` und `[UNK]` abgeleitet.
- Die Quelle trennt Training und Benutzung: erst `tokenizer.train(...)`, dann
  `tokenizer.encode(...)`; die Ausgabe liefert Tokens, IDs und Offsets.
- Post-Processing und Padding werden in der Quelle fuer BERT-artige Aufgaben
  gezeigt. Fuer Aion ist das nicht direkt uebernommen, weil Aion ein
  Decoder-only-/Causal-LM ist und BOS/EOS selbst setzt.
- Beim Test zeigte sich zusaetzlich: ein reiner Whitespace-BPE kann beim
  Dekodieren kuenstliche Leerzeichen in Wortstuecke einfuegen. Deshalb nutzt
  Aion fuer den trainierbaren BPE-Pfad ByteLevel-PreTokenization plus
  ByteLevel-Decoder, damit generierter Text sauber roundtrip-faehig bleibt.

Wissenschaftlicher Kern fuer Aion:

- Der Tokenizer ist Teil des Modellvertrags. Wenn ein Modell mit einem
  bestimmten Vokabular trainiert wurde, duerfen Resume, Prompting und Export
  nicht still auf einen anderen Tokenizer wechseln.
- Aion nutzt jetzt einen einzigen Standard-Tokenizer: trainierten
  Hugging-Face-ByteLevel-BPE. Alte Checkpoints ohne Tokenizer-Sidecar werden
  nicht mehr automatisch fortgesetzt.
- Tokenizer-Artefakte muessen neben dem Checkpoint liegen, damit ein Modell
  nach Umbenennen, Kopieren, Pause oder PC-Neustart weiter mit demselben
  Vokabular genutzt wird.
- Die GUI soll Tokenizer-Training nicht mit Modelltraining vermischen: Im
  Quellen-Tab wird vorbereitet, im Training-Tab wird der Tokenizer ausgewaehlt.

Code-Verfeinerung aus dieser Quelle:

- `aion.tokenizer` enthaelt jetzt ein gemeinsames `AionTokenizer`-Protokoll,
  einen `HfTokenizerAdapter` fuer HF-JSON-Dateien und die Funktionen
  `train_bpe_tokenizer(...)`, `load_tokenizer(...)` sowie
  Checkpoint-Sidecar-Helfer.
- `aion train-tokenizer --input ... --output tokenizers/aion_bpe.json`
  trainiert den Standard-ByteLevel-BPE-Tokenizer mit Aion-Spezialtokens,
  vollstaendigem ByteLevel-Alphabet und `--max-token-length 64`.
- `aion train` nutzt ohne `--tokenizer` automatisch `tokenizers/aion_bpe.json`,
  setzt die Modell-Vokabulargroesse passend und kopiert die `tokenizer.json`
  in den Checkpointordner.
- Resume, PyTorch-Generierung und OpenVINO-Export/-Generierung laden den
  Tokenizer automatisch aus dem Checkpoint-Sidecar oder aus dem gespeicherten
  Trainingsconfig-Pfad und validieren die Vokabulargroesse.
- Der Quellen-Tab der GUI hat einen Tokenizer-Abschnitt mit Outputpfad,
  Vokabulargroesse, Mindestfrequenz und Button `Tokenizer aus markierter
  Trainingsdatei trainieren`.
- Der Training-Tab hat `Tokenizer JSON (leer = Standard)`. Leer bedeutet bei
  neuem Training `tokenizers/aion_bpe.json`; bei Resume wird der
  Checkpoint-Sidecar verlangt.

Verifikation:

```text
ruff: passed
mypy: passed
Tokenizer-Test: Standardpfad, BPE-Training, Speichern, Laden und Decode-Roundtrip passed
```

### Online-Recherche Tokenizer-Standard 2026-06-11

Nach der zusaetzlichen Online-Recherche zu HF Tokenizers API und OpenAI
tiktoken wurde die Zwischenloesung entfernt:

- ByteLevel-BPE bleibt der Standard, weil es beliebigen UTF-8-Text ueber ein
  ByteLevel-Alphabet abdeckt und durch BPE haeufige Subworte kompakter macht.
- `BpeTrainer` wird mit Aion-Spezialtokens, ByteLevel-Initialalphabet und
  `max_token_length=64` genutzt, damit Web-/Wiki-Wiederholungsmuster das
  Vokabular nicht dominieren.
- `load_tokenizer()` laedt ohne expliziten Pfad nur noch
  `tokenizers/aion_bpe.json` und bricht klar ab, wenn diese Datei fehlt.
- Resume, Prompting und OpenVINO verlangen einen `tokenizer.json`-Sidecar am
  Checkpoint. Das verhindert unbemerkte Tokenizer-Wechsel.

### Quelle ai24: HF Tokenizers Trainers

Lokale Quelle:

- `_research\downloaded_sources\ai_python\ai24_HF_Tokenizers_Trainers.html`

Wissenschaftlicher Kern fuer Aion:

- `BpeTrainer` ist ein expliziter Trainingsvertrag. Neben `vocab_size` und
  `min_frequency` gehoeren auch `show_progress`, `special_tokens`,
  `limit_alphabet`, `initial_alphabet`, `continuing_subword_prefix`,
  `end_of_word_suffix`, `max_token_length` und `words` dazu.
- Fuer Aions ByteLevel-BPE sind `special_tokens`, ein vollstaendiges
  ByteLevel-`initial_alphabet` und `max_token_length` direkt relevant.
- `limit_alphabet` ist gefaehrlich, wenn es unter die ByteLevel-Abdeckung faellt:
  dann waere der Tokenizer nicht mehr so robust fuer beliebigen UTF-8-Text.
- Prefix-/Suffix-Optionen gehoeren eher zu WordPiece-artiger Subword-Markierung
  und werden fuer den aktuellen ByteLevel-BPE-Standard nicht als GUI-Option
  angeboten.

Code-Verfeinerung aus dieser Quelle:

- `train_bpe_tokenizer(...)` akzeptiert jetzt `show_progress` und
  `limit_alphabet`.
- `limit_alphabet < 256` wird bei ByteLevel-BPE abgelehnt, weil das volle
  ByteLevel-Alphabet erhalten bleiben muss.
- CLI: `aion train-tokenizer` hat `--limit-alphabet` und
  `--no-tokenizer-progress`.
- GUI: Der Quellen-Tab hat `Alphabet Limit (0 = voll)` und
  `Fortschritt anzeigen`, jeweils mit Hovertexten zur sicheren Nutzung.
- Tests pruefen, dass ein zu kleines Alphabetlimit abbricht und dass
  Tokenizer-Training auch ohne Fortschrittsausgabe laeuft.

Verifikation:

```text
pytest tests\test_tokenizer.py: 4 passed
ruff check .: passed
mypy src: passed
pytest: 135 passed
CLI-Smoke train-tokenizer mit --limit-alphabet 256 und --no-tokenizer-progress: passed
```

### Quelle ai25: HF Accelerate Quicktour

Lokale Quelle:

- `_research\downloaded_sources\ai_python\ai25_HF_Accelerate_Quicktour.html`

Wissenschaftlicher Kern fuer Aion:

- Accelerate ist laut Quelle zuerst ein Installations-, Konfigurations- und
  Launch-Werkzeug. Der richtige Einstieg ist `pip install accelerate`, danach
  `accelerate config`.
- Fuer Minimal-Setups kann die Quelle eine Config per
  `write_basic_config(mixed_precision='fp16')` schreiben.
- `accelerate env` ist die empfohlene Verifikation: Version, Plattform,
  PyTorch-Backend, RAM/GPU-Infos und Default-Config werden sichtbar.
- Die Quelle zeigt Config-Schluessel wie `compute_environment`,
  `distributed_type`, `mixed_precision`, `gpu_ids`, `use_cpu`, `debug`,
  `machine_rank`, `num_machines` und `same_network`.
- Fuer Aion ist daraus die konservative Entscheidung: erst Readiness und Config
  sichtbar machen; kein falscher Multi-Process-Start, solange Checkpoints,
  Dataloader, Modellverwaltung, Pause/Stop und GUI nicht rank-sicher sind.

Code-Verfeinerung aus dieser Quelle:

- Neues Modul `aion.accelerate_support` erkennt optional installiertes
  Accelerate, liest Version und Default-Config-Pfad und extrahiert relevante
  Config-Schluessel ohne harte YAML-Abhaengigkeit.
- `aion doctor` zeigt jetzt den Accelerate-Status, Installationshinweis,
  Minimal-Config-Befehl, `accelerate env`-Hinweis und den Aion-Status
  `Single-Process-Pfad`.
- Der GUI-Hardwarestatus zeigt dieselbe Accelerate-Readiness wie `doctor`.
- `pyproject.toml` hat ein optionales Extra `accelerate`.
- Tests pruefen Config-Pfad-Prioritaet, Config-Parsing und Doctor-Summaries fuer
  fehlendes sowie vorhandenes Accelerate.

Verifikation:

```text
ruff check .: passed
mypy src: passed
pytest tests\test_accelerate_support.py: 5 passed
pytest: 140 passed
aion doctor: passed; HF-Accelerate-Sektion zeigt Install-/Config-/Pruefbefehle
```

### Quelle ai26: HF PEFT LoRA

Lokale Quelle:

- `_research\downloaded_sources\ai_python\ai26_HF_PEFT_LoRA.html`

Wissenschaftlicher Kern fuer Aion:

- LoRA ist Parameter-Efficient Fine-Tuning: das Basismodell bleibt eingefroren,
  und trainiert werden kleine Low-Rank-Adapter in ausgewaehlten Linear-Modulen.
- Die Quelle nennt als zentrale Konfigurationswerte `r` bzw. Rank,
  `lora_alpha`, `target_modules`, Bias-Training, Dropout und
  `modules_to_save`.
- rsLoRA nutzt `lora_alpha / sqrt(r)` statt `lora_alpha / r` und ist laut
  Quelle stabiler bei hoeheren Ranks.
- Die empfohlene Standardinitialisierung setzt A mit Kaiming-uniform und B auf
  Null. Dadurch ist der Adapter zu Beginn praktisch eine Identitaets-Erweiterung:
  der erste Forward entspricht dem Basismodell.
- Fuer Aion ist die konservative Umsetzung: native Adapter fuer `nn.Linear`,
  Standardziel nur Attention-Projektionen, Rank 0 als klares Aus, und kein
  impliziter Fallback auf alte Tokenizer- oder Volltraining-Pfade.

Code-Verfeinerung aus dieser Quelle:

- `ModelConfig` hat LoRA-Felder fuer Rank, Alpha, Dropout, Zielmodule, rsLoRA
  und optionales Bias-Training.
- `aion.model.LoRALinear` kapselt eine eingefrorene `nn.Linear`-Schicht und
  addiert einen trainierbaren Low-Rank-Adapter.
- `AionGPT` wendet LoRA nach der normalen Gewichtsinitialisierung an, damit die
  Basisgewichte initialisiert sind und der Adapter mit Null-B-Matrix startet.
- Der Trainingsloop optimiert nur Parameter mit `requires_grad=True`.
- Resume kann einen alten Voll-Checkpoint mit neu angefordertem LoRA-Rank
  weitertrainieren: Aion laedt zuerst den alten Zustand, fuegt Adapter hinzu und
  initialisiert den Optimizer neu, falls der alte Optimizer-State nicht zur
  neuen trainierbaren Parametergruppe passt.
- CLI: `aion train` hat `--lora-rank`, `--lora-alpha`, `--lora-dropout`,
  `--lora-target-modules`, `--lora-no-rslora` und `--lora-train-bias`.
- GUI: Der Training-Tab hat einen eigenen Abschnitt
  `LoRA Adapter-Finetuning` mit Hovertexten fuer Rank, Alpha, Dropout,
  Zielmodule, rsLoRA und Bias.

Verifikation:

```text
ruff check src\aion\config.py src\aion\model.py src\aion\train.py src\aion\cli.py src\aion\gui.py tests\test_config.py tests\test_model_shapes.py tests\test_train_resources.py: passed
pytest tests\test_config.py tests\test_model_shapes.py tests\test_train_resources.py: 46 passed
```

### Quelle ai27: HF TRL GRPO Trainer

Lokale Quelle:

- `_research\downloaded_sources\ai_python\ai27_HF_TRL_GRPO_Trainer.html`

Wissenschaftlicher Kern fuer Aion:

- GRPO wird in der Quelle als Online-Lernverfahren beschrieben: das Modell
  erzeugt waehrend des Trainings eigene Completions, statt nur feste
  Supervised-Targets nachzuahmen.
- Der Ablauf ist klar in Schritte getrennt: mehrere Completions pro Prompt
  generieren, Reward je Completion berechnen, daraus gruppenrelative Advantages
  ableiten, eine KL-Nahe zur Referenzpolicy schaetzen und daraus die Policy
  optimieren.
- `num_generations` ist ein zentraler Wert, weil die Rewards innerhalb einer
  Prompt-Gruppe verglichen werden. Ohne Gruppen gibt es keine sinnvolle
  relative Advantage.
- Die Quelle zeigt Custom Reward Functions mit Signaturen, die `prompts`,
  `completions`, `completion_ids` und zusaetzliche Datensatzspalten bekommen
  koennen.
- Konkrete Reward-Beispiele in der Quelle: laengere Completions belohnen,
  ein strukturiertes `<think>...</think><answer>...</answer>`-Format pruefen,
  Ground-Truth-/Accuracy-Reward mit referenzierten Antworten berechnen,
  mehrere Rewards gleichzeitig nutzen und Gewichte setzen.
- Fuer Aion ist die sichere erste Umsetzung nicht ein vollstaendiger
  RL-Trainer. Dafuer fehlen noch Sampling-aus-dem-aktuellen-Modell,
  Replay-/Batch-Organisation, KL zur Referenzpolicy, robuste Checkpoints fuer
  Policy/Reference und GUI-Laufkontrolle. Die saubere Vorstufe ist ein
  testbares Reward-/Advantage-Modul.

Code-Verfeinerung aus dieser Quelle:

- Neues Modul `aion.grpo`:
  - `GrpoExample` fuer Prompt, Completion, optionale Ground Truth und optionale
    `completion_ids`.
  - JSONL-Loader fuer einfache Textfelder und Chat-Message-Listen.
  - Reward-Funktionen `length-chars`, `length-tokens`,
    `think-answer-format` und `boxed-answer`.
  - Gewichtete Reward-Kombination ueber `reward_weights`.
  - Gruppenrelative Advantages ueber `num_generations`, mit
    `scale_rewards=group` fuer Normalisierung oder `none` fuer reines
    Zentrieren.
  - Report-Metriken fuer Anzahl Beispiele, Gruppen, Reward-Mittelwert,
    Reward-Std, Advantage-Std, mittlere Completion-Laenge und
    Reward-spezifische Mittelwerte.
- CLI: `aion score-grpo-rewards` liest JSONL-Beispiele und schreibt einen
  JSON-Report. Damit koennen spaetere GRPO-Datasets und Reward-Kandidaten
  geprueft werden, bevor sie in echtes Training gehen.
- Bewusst nicht umgesetzt: echtes GRPO-Policy-Training. Das kommt erst, wenn
  die Trainingsschleife Sampling, Reference-Policy, KL-Term, Checkpoints,
  Resume und GUI-Abbruch/Pause fuer Online-RL sauber zusammenbringt.

Verifikation:

```text
pytest tests\test_grpo.py: 7 passed
ruff check src\aion\grpo.py src\aion\cli.py tests\test_grpo.py: passed
mypy src: passed
pytest: 151 passed
```

### Quelle ai28: HF Evaluate

Lokale Quelle:

- `_research\downloaded_sources\ai_python\ai28_HF_Evaluate.html`

Wissenschaftlicher Kern fuer Aion:

- Die lokale Quelle ist die Hub-/Evaluate-Startseite, nicht die komplette
  API-Referenz. Deshalb wurden keine API-Details wie `add_batch` oder konkrete
  Paketklassen erfunden.
- Die Quelle beschreibt drei Wege, Modelle auf dem Hub sichtbar zu bewerten:
  Community-Leaderboards, Modellkarten und Bibliotheken/Packages.
- Modellkarten sollen die Faehigkeiten und Grenzen eines Modells nachvollziehbar
  machen; Leaderboards vergleichen Modelle fuer eine Aufgabe oder Domain.
- Evaluate wird als Bibliothek beschrieben, mit der Modelle und Datasets lokal
  oder in verteilten Setups konsistent und reproduzierbar bewertet werden
  koennen.
- Die Quelle verweist konzeptionell auf Evaluationstypen wie Metriken,
  Messwerte und Vergleiche. Fuer Aion bedeutet das: Loss und Perplexity sind
  Metriken, Laufzeit/RAM/Steps sind Messwerte, und echte Vergleiche kommen erst
  spaeter, wenn mehrere Modelle oder Checkpoints nebeneinander reportet werden.

Code-Verfeinerung aus dieser Quelle:

- Neues Modul `aion.evaluation`:
  - liest `trainer_metrics.jsonl`, `train_results.json` und `all_results.json`
    aus einem Checkpoint-Ordner.
  - baut daraus `EvaluationItem`-Eintraege mit Typ `metric`, `measurement` oder
    spaeter `comparison`.
  - erzeugt eine Model-Card-nahe JSON-Struktur unter `model_card`.
  - rendert eine Markdown-Tabelle mit Split, Typ, Wert und Richtung
    `niedriger besser` oder `hoeher besser`.
- Am Trainingsende schreibt Aion automatisch:
  - `evaluation_report.json`
  - `evaluation_report.md`
- CLI: `aion eval-report` kann vorhandene Checkpoint-Ordner nachtraeglich
  zusammenfassen und optionale Ausgabeziele fuer JSON/Markdown setzen.
- GUI/Modellwirkung: Kein neuer Trainingsparameter. Die Auswirkung ist in der
  Modellverwaltung und im Checkpoint-Ordner sichtbar, weil jedes trainierte
  Modell jetzt reproduzierbare Evaluationsartefakte neben den rohen
  Trainer-Metriken bekommt.

Verifikation:

```text
pytest tests\test_evaluation.py: 4 passed
ruff check src\aion\evaluation.py src\aion\train.py src\aion\cli.py tests\test_evaluation.py: passed
mypy src: passed
pytest: 155 passed
```

Naechste Quelle:

- `ai29` Safetensors.

### Quelle ai29: Safetensors

Lokale Quelle:

- `_research\downloaded_sources\ai_python\ai29_Safetensors.html`

Wissenschaftlicher Kern fuer Aion:

- Safetensors wird in der Quelle als einfaches Tensorformat beschrieben, das
  Tensoren sicherer speichert als Pickle und trotzdem schnell bleiben soll.
- Die Quelle zeigt zwei Kernoperationen: Tensoren mit
  `safetensors.torch.save_file(...)` schreiben und mit `safe_open(...)` oder
  `load_file(...)` wieder laden. Aion nutzt fuer das komplette Modell die
  Safetensors-Modell-API, weil `token_embedding.weight` und `lm_head.weight`
  geteilt sind und rohe Tensor-Dateien solche Aliase nicht doppelt speichern
  sollen.
- Der Vorteil ist fuer Modellgewichte besonders wichtig: Fremde oder spaetere
  Modellgewichte sollten nicht unnoetig als Pickle-Objekte geladen werden.
- Die Quelle zeigt ausserdem partielles Laden einzelner Tensoren oder Slices.
  Das ist fuer spaetere grosse Modelle, Sharding und Multi-GPU-Inference
  relevant, wird in Aion aber noch nicht behauptet, solange die Checkpoints
  nicht geshardet sind.
- Optimizer-State und Trainingslauf-Metadaten sind keine reine flache
  Tensorliste. Deshalb wird nicht so getan, als koenne der komplette
  Trainingszustand ohne weitere Struktur in eine einzelne Safetensors-Datei.

Code-Verfeinerung aus dieser Quelle:

- `aion.checkpoint` schreibt neue Checkpoints jetzt dreigeteilt:
  - `latest.safetensors` enthaelt die Modellgewichte.
  - `latest.pt` enthaelt Trainingsmetadaten, Modellkonfiguration,
    Checkpoint-Format, Safetensors-Verweis und Optimizer-State fuer Resume.
  - `latest.json` enthaelt die lesbaren Metadaten inklusive Modellkonfiguration
    und Safetensors-Dateiname.
- Die Modellgewichte werden als CPU-Snapshot geschrieben, damit Speichern auch
  bei XPU/CUDA/Hybrid-Training stabil bleibt und das laufende Modell nicht fuer
  den Checkpoint umplatziert werden muss.
- `load_model_from_checkpoint` ist rueckwaertskompatibel:
  - alte Legacy-`.pt`-Checkpoints mit `model_state` werden weiter geladen.
  - neue `.pt`-Checkpoints laden ihre Gewichte aus der referenzierten
    `.safetensors`-Datei.
  - direkte `.safetensors`-Pfade koennen ueber den passenden `.json`-Sidecar
    geladen werden.
- Training-Resume behandelt Checkpoints ohne Optimizer-State kontrolliert und
  initialisiert den Optimizer neu, statt mit einem unklaren KeyError
  abzubrechen.
- GUI-/Modellwirkung: Im Modellordner liegt neben `checkpoints/latest.pt` und
  `checkpoints/latest.json` nun auch `checkpoints/latest.safetensors`. Fuer die
  GUI bleibt die Modellwahl gleich; intern sind Modellgewichte besser getrennt
  und fuer spaetere sichere Inferenzpfade vorbereitet.

Verifikation:

```text
pytest tests\test_checkpoint.py: 3 passed
ruff check src\aion\checkpoint.py src\aion\train.py tests\test_checkpoint.py: passed
mypy src: passed
pytest: 156 passed
ruff check .: passed
```

Naechste Quelle:

- `ai30` vLLM Docs.

### Quelle ai30: vLLM Docs

Lokale Quelle:

- `_research\downloaded_sources\ai_python\ai30_vLLM_Docs.html`

Wissenschaftlicher Kern fuer Aion:

- vLLM beschreibt sich als schnelle und einfache Bibliothek fuer LLM-Inference
  und Serving. Die Quelle ist also primaer eine Serving-/Deployment-Quelle,
  nicht eine Trainingsarchitektur-Quelle.
- Der zentrale Performance-Kern ist effizientes Management von Attention-Key-
  und Value-Speicher ueber PagedAttention. Fuer Aion heisst das: KV-Speicher ist
  bei Inference ein eigenes Planungsthema und darf nicht nur als Trainingsdetail
  betrachtet werden.
- Die Quelle nennt Continuous Batching, Chunked Prefill und Prefix Caching.
  Diese Punkte zeigen, dass produktive Inference aus Scheduling,
  Speicherverwaltung und Request-Lebenszyklen besteht, nicht nur aus
  `model.generate(...)`.
- vLLM nennt flexible Decoding-Algorithmen wie parallel sampling und beam
  search, Streaming Outputs, OpenAI-kompatible API-Server, Structured Outputs,
  Tool Calling, Reasoning Parser, Multi-LoRA und diverse Hardwarepfade.
- vLLM listet Decoder-only-LLMs, Mixture-of-Expert-Modelle und multimodale
  Modelle als unterstuetzte Modellklassen. Fuer Aion passt das zur bestehenden
  MoE- und Multimodal-Roadmap, ersetzt aber nicht deren konkrete Umsetzung.
- Wichtig fuer wissenschaftliche Sauberkeit: Aion bekommt daraus jetzt keinen
  behaupteten PagedAttention-/Continuous-Batching-Kernel. Das waere ein eigener
  Inference-Engine-Umbau. Die naechste sinnvolle Stufe ist ein klarer lokaler
  Serving-Vertrag, der spaeter optimiert werden kann.

Code-Verfeinerung aus dieser Quelle:

- Neues Modul `aion.serving`:
  - `OpenAIServingConfig` kapselt Checkpoint, Modellname, Device-Auswahl,
    CPU-Offload, Torch/OpenVINO-Backend und OpenVINO-Device.
  - `/health` liefert einen einfachen Status fuer lokale UIs oder Skripte.
  - `/v1/models` liefert ein OpenAI-nahe Modelllistenformat.
  - `/v1/completions` nimmt `prompt`, `model`, `max_tokens`, `temperature`,
    `top_p`, `stop`, `decoding_strategy` und `num_beams` entgegen und ruft den
    bestehenden `generate_text`-Pfad auf.
  - `/v1/chat/completions` wandelt Chat-Messages in einen einfachen
    Rollenprompt um und liefert eine OpenAI-nahe Chat-Antwort.
  - `stream=true` gibt ein SSE-kompatibles Antwortformat aus, aktuell als
    kompletter Antwortchunk plus `[DONE]`. Echtes Token-fuer-Token-Streaming
    bleibt Roadmap, weil Aions Generator noch keinen inkrementellen Yield-Pfad
    hat.
- CLI: `aion serve-openai` startet den lokalen HTTP-Server ohne zusaetzliche
  FastAPI-Abhaengigkeit:

```powershell
aion serve-openai --checkpoint models\test\checkpoints\latest.pt --host 127.0.0.1 --port 8000 --device auto
```

- Bewusst nicht umgesetzt:
  - PagedAttention.
  - Continuous Batching.
  - Prefix Cache.
  - echtes paralleles Request-Scheduling.
  - echtes Token-Streaming.

Diese Punkte bleiben als vLLM-inspirierte Roadmap fuer eine spaetere
Inference-Engine, sobald Aion groessere Modelle und mehrere parallele Nutzer
sinnvoll bedienen soll.

GUI-/Modellwirkung:

- Kein neuer Trainingsparameter.
- Modelle bleiben ueber dieselben Checkpoints waehlbar.
- Der neue Nutzen liegt im Deployment: externe lokale Tools koennen Aion ueber
  OpenAI-nahe HTTP-Endpunkte ansprechen, ohne den Python-Code direkt zu
  importieren.

Verifikation:

```text
pytest tests\test_serving.py: 5 passed
ruff check src\aion\serving.py src\aion\cli.py tests\test_serving.py: passed
aion serve-openai --help: passed
mypy src: passed
pytest: 161 passed
ruff check .: passed
```

### Quelle ai31: llama.cpp GitHub

Lokale Quelle:

- `_research\downloaded_sources\ai_python\ai31_llama.cpp_GitHub.html`

Wissenschaftlicher und praktischer Kern fuer Aion:

- llama.cpp beschreibt nicht nur einen Inference-Kern, sondern ein ganzes
  lokales Werkzeug-Set: `llama-cli`, `llama-server`, GGUF-Konvertierung,
  Quantisierung, LoRA-Konvertierung, Grammatikdateien, Embeddings,
  Reranking, OpenAI-kompatible Endpunkte und `llama-perplexity`.
- Fuer Aion ist daraus die konservative direkte Umsetzung nicht ein
  behaupteter GGUF-/Quantisierungs-Exporter. Dafuer muesste das Modellformat
  zuerst sauber abgebildet werden.
- Der sauber messbare naechste Schritt ist ein Perplexity-Werkzeug wie
  `llama-perplexity`: ein vorhandener Checkpoint wird gegen eine Textdatei
  bewertet, ohne den Trainingszustand zu veraendern.
- Perplexity ist fuer Sprachmodelle eine wichtige Vergleichsmetrik, aber nur
  sinnvoll, wenn Tokenizer, Kontextlaenge, Datenfenster und Batchbegrenzung
  sichtbar bleiben.

Code-Verfeinerung aus dieser Quelle:

- Neues Modul `aion.perplexity`:
  - laedt Checkpoint und passenden Tokenizer-Sidecar.
  - validiert, dass die Eval-Kontextlaenge den Checkpoint-Kontext nicht
    uebersteigt.
  - nutzt `build_dataset(...)` mit steuerbarem `data_stride`; Standard `0`
    bedeutet volle Kontextfenster statt maximaler Ueberlappung.
  - nutzt denselben `evaluate_loss(...)`-Pfad wie Trainingsevaluation:
    `model.eval()`, `torch.no_grad()` und anschliessende Wiederherstellung des
    Trainingsmodus.
  - gibt Loss, Perplexity, genutzte/verfuegbare Batches, Kontext, Stride,
    Device und Placement als `PerplexityResult` zurueck.
- CLI: `aion perplexity` misst Checkpoints auf UTF-8-Textdateien:

```powershell
aion perplexity --checkpoint models\test\checkpoints\latest.pt --data data\validation.txt --device auto --batch-size 8 --max-batches 100
```

- Optional schreibt `--output reports\perplexity.json` einen JSON-Report.
- GUI-/Modellwirkung: Kein neuer Trainingsparameter. Der Nutzen liegt in der
  Modellbewertung: du kannst Checkpoints nach einem Training, nach Resume oder
  nach Datensatzwechsel mit derselben Datei vergleichen.

Bewusst nicht umgesetzt:

- Kein GGUF-Export.
- Keine Quantisierung.
- Keine llama.cpp-Server-Einbettung.
- Keine Behauptung, dass Aion-Checkpoints direkt llama.cpp-kompatibel sind.

Verifikation:

```text
pytest tests\test_perplexity.py: passed
ruff check src\aion\perplexity.py src\aion\cli.py tests\test_perplexity.py: passed
mypy src: passed
pytest: passed
ruff check .: passed
```

Naechste Quelle:

- `ai32` bitsandbytes Docs.

### Quelle ai32: bitsandbytes Docs

Lokale Quelle:

- `_research\downloaded_sources\ai_python\ai32_bitsandbytes_Docs.html`

Wissenschaftlicher und praktischer Kern fuer Aion:

- bitsandbytes wird in der lokalen Quelle als PyTorch-Bibliothek fuer
  k-bit-Quantisierung beschrieben, mit dem Ziel, grosse Sprachmodelle
  zugaenglicher zu machen.
- Die Quelle nennt drei Hauptfunktionen zur deutlichen Speicherreduktion:
  8-bit Optimizer, LLM.int8() fuer Inference und QLoRA/4-bit-Quantisierung
  fuer Training mit LoRA-Gewichten.
- 8-bit Optimizer nutzen laut Quelle blockweise Quantisierung, um nahe an
  32-bit-Optimizer-Performance zu bleiben und trotzdem deutlich weniger
  Optimizer-State-Speicher zu brauchen.
- LLM.int8() und QLoRA sind fuer Aion als Roadmap wichtig, aber aktuell nicht
  direkt uebertragbar, weil Aion ein eigenes kleines Modell und keinen
  Transformers-/bitsandbytes-Linear-Kernelpfad nutzt.
- Aion hat bereits LoRA. Der naechste ehrliche, kleine Schritt ist deshalb ein
  optionaler 8-bit-AdamW-Optimizer fuer Trainingslaeufe, bei denen
  bitsandbytes in der lokalen Runtime wirklich installiert und nutzbar ist.

Code-Verfeinerung aus dieser Quelle:

- Neues Modul `aion.optimizers`:
  - `create_optimizer(...)` erzeugt entweder PyTorch `AdamW` oder
    `bitsandbytes.optim.AdamW8bit`.
  - `optimizer_display_name(...)` formatiert den aktiven Optimizer fuer Logs.
  - `bitsandbytes_runtime_summary(...)` zeigt im Doctor/GUI-Hardwarestatus, ob
    bitsandbytes importierbar ist und `AdamW8bit` bereitstellt.
- `TrainConfig` hat jetzt `optimizer="adamw"` als Standard.
- CLI: `aion train --optimizer adamw|adamw8bit`.
- GUI: Im Training-Tab gibt es im Abschnitt `Batch, Kontext und Optimizer` ein
  Dropdown `Optimizer`.
- Trainingslog: Aion schreibt `Optimizer: AdamW (torch)` oder
  `Optimizer: AdamW 8-bit (bitsandbytes)`.
- `pyproject.toml` hat ein optionales Extra `bitsandbytes`, damit die
  Abhaengigkeit bewusst installiert werden kann und nicht jede CPU/XPU-Runtime
  belastet.

Wichtiges Verhalten:

- Wenn `adamw8bit` gewaehlt wird und bitsandbytes fehlt oder kein
  `optim.AdamW8bit` anbietet, bricht Aion mit klarer Fehlermeldung ab.
- Es gibt keinen stillen Fallback auf AdamW. Das ist Absicht, weil sonst der
  Nutzer glaubt, speichersparend zu trainieren, obwohl der normale Optimizer
  laeuft.

Bewusst nicht umgesetzt:

- Keine 4-bit-Modellquantisierung.
- Keine QLoRA-Quantisierung des Basismodells.
- Kein LLM.int8-Inference-Kernel.
- Keine Behauptung, dass bitsandbytes auf jedem lokalen Windows-/XPU-/CPU-
  Backend funktioniert. Die Verfuegbarkeit wird im Doctor angezeigt.

Verifikation:

```text
pytest tests\test_optimizers.py: passed
ruff check src\aion\optimizers.py src\aion\train.py src\aion\cli.py src\aion\gui.py tests\test_optimizers.py tests\test_train_resources.py: passed
mypy src: passed
pytest: passed
ruff check .: passed
```

Naechste Quelle:

- `ai33` TensorBoard PyTorch Tutorial.

### Quelle ai33: TensorBoard PyTorch Tutorial

Lokale Quelle:

- `_research\downloaded_sources\ai_python\ai33_TensorBoard_PyTorch_Tutorial.html`

Wissenschaftlicher und praktischer Kern fuer Aion:

- TensorBoard wird in der Quelle als Visualisierungswerkzeug fuer
  Machine-Learning-Experimente beschrieben.
- Der praktisch wichtigste PyTorch-Pfad ist `torch.utils.tensorboard` mit
  `SummaryWriter`.
- Skalare Metriken werden mit `add_scalar(tag, scalar_value, global_step)`
  geschrieben. Die Quelle zeigt `Loss/train` als typischen Tag.
- `flush()` sorgt dafuer, dass ausstehende Events auf die Platte geschrieben
  werden; `close()` beendet den Writer sauber.
- Das `logdir` ist der Wurzelordner, in dem TensorBoard rekursiv nach
  Eventdateien sucht. Dadurch lassen sich mehrere Trainingslaeufe vergleichen.
- TensorBoard ersetzt keine rohen Metrikdateien, sondern macht dieselben Zahlen
  als Kurven sichtbar. Fuer Aion bleibt `trainer_metrics.jsonl` deshalb die
  robuste, maschinenlesbare Spur.

Code-Verfeinerung aus dieser Quelle:

- Neues Modul `aion.tensorboard_logging`:
  - kapselt den optionalen Import von `torch.utils.tensorboard.SummaryWriter`.
  - mappt Aion-Metriken auf stabile TensorBoard-Tags wie `Loss/train`,
    `LearningRate/train`, `Resources/ram_gb`, `Perplexity/eval` und `MoE/...`.
  - schreibt nur endliche numerische Skalare und ueberspringt Texte, Booleans
    und `inf`/`nan`.
  - ruft nach Log-Ereignissen `flush()` und beim Trainingsende `close()` auf.
  - bricht mit klarer Installationsmeldung ab, wenn TensorBoard angefordert,
    aber nicht installiert ist.
- `TrainConfig` hat jetzt `tensorboard` und `tensorboard_log_dir`.
- CLI: `aion train --tensorboard --tensorboard-log-dir runs\aion-test`.
- GUI: Im Training-Tab gibt es `TensorBoard Logging` und `TensorBoard Logdir`
  mit Hovertext. Leer bedeutet in der GUI `models/<modell>/tensorboard`.
- `pyproject.toml` hat das optionale Extra `tensorboard`.
- `aion.model` stellt `moe_routing_metrics(...)` bereit. Der Trainingsloop
  schreibt die bisher nur als Text sichtbaren MoE-Werte jetzt auch strukturiert
  in `trainer_metrics.jsonl` und bei aktivem TensorBoard als Kurven.

Bewusst nicht umgesetzt:

- Kein automatisches Starten eines TensorBoard-Servers aus der GUI. Das waere
  ein eigener Prozess-/Port-Workflow und nicht Kern der Quelle.
- Keine Histogramme, Bilder oder Modellgraphen. Die Quelle erwaehnt diese
  Moeglichkeiten, aber Aion profitiert im naechsten kleinen Schritt am meisten
  von stabilen Trainingsskalarwerten.
- Kein stiller Fallback ohne TensorBoard. Wenn der Nutzer Eventdateien will,
  muss die Runtime TensorBoard wirklich enthalten.

Verifikation:

```text
pytest tests\test_tensorboard_logging.py tests\test_train_resources.py tests\test_model_shapes.py: passed
ruff check src\aion\tensorboard_logging.py src\aion\config.py src\aion\model.py src\aion\train.py src\aion\cli.py src\aion\gui.py tests\test_tensorboard_logging.py tests\test_train_resources.py tests\test_model_shapes.py: passed
mypy src: passed
ruff check .: passed
pytest: 178 passed
aion.cli train --help: zeigt --tensorboard und --tensorboard-log-dir
GUI-Import: from aion.gui import AionMainWindow -> gui import ok
TensorBoard Runtime-Status: nicht installiert; optionaler Fehlerpfad getestet und dokumentiert
```

Naechste Quelle:

- `ai34` Attention Is All You Need.

### Quelle ai34: Attention Is All You Need

Lokale Quelle:

- `_research\downloaded_sources\ai_python\ai34_Attention_Is_All_You_Need.html`

Quellenlage und wissenschaftlicher Kern:

- Die lokal gespeicherte Quelle ist die arXiv-Abstract-Seite, nicht der
  Paper-Volltext. Sie enthaelt Titel, Autor:innen, Abstract, PDF-/HTML-Links
  und bibliografische Daten.
- Der abstraktseitig belegte Kern ist eng: Der Transformer basiert allein auf
  Attention, verzichtet auf Rekurrenz und Convolutions und ist dadurch besser
  parallelisierbar.
- Der offizielle Volltext-PDF-Abruf wurde fuer diese Runde versucht, war aber
  nicht erreichbar und erzeugte keine lokale PDF-Datei. Deshalb wurden keine
  unlesbaren Detailaussagen zu Label Smoothing, Positionskodierung oder der
  originalen Learning-Rate-Formel als Quelle ausgegeben.

Code-Verfeinerung aus dieser Quelle:

- Aion hatte bereits einen Decoder-only-Transformer mit kausaler
  Self-Attention und nativer `F.scaled_dot_product_attention(...)`-Nutzung.
- Der nun entfernte Altpfad hielt trotzdem pro Attention-Layer einen
  persistenten `causal_mask`-Buffer der Groesse `Kontextlaenge x
  Kontextlaenge` vor und konnte auf manuell implementierte Attention
  zurueckfallen.
- `CausalSelfAttention` nutzt jetzt verpflichtend PyTorchs native
  Scaled-Dot-Product-Attention mit `is_causal=True`. Die Projektabhaengigkeit
  `torch>=2.3` garantiert diesen API-Pfad.
- Der quadratische Maskenbuffer wird nicht mehr im Modell, nicht mehr im
  Checkpoint und nicht mehr einmal pro Layer reserviert. Das ist ein fester
  Speichervorteil bei groesseren Kontextkonfigurationen, auch wenn es den
  eigentlichen Attention-/KV-Speicher nicht magisch beseitigt.
- `checkpoint.py` entfernt beim Laden alter Legacy-`.pt`-Checkpoints nur Keys
  mit dem bekannten Suffix `.attn.causal_mask`. Dadurch bleiben fruehere
  Checkpoints trotz der Bereinigung nutzbar.

Bewusst nicht umgesetzt:

- Kein behaupteter 1-Million-Token-Support. Ohne spezialisierte Attention- und
  KV-Cache-Strategien bleibt voller Attention-Speicher quadratisch in der
  Sequenzlaenge.
- Keine Paper-Details aus dem nicht lokal vorliegenden Volltext.
- Keine Aenderung an Modellarchitektur, Tokenizer, MoE-Routing oder
  Checkpoint-Gewichten.

Verifikation:

```text
pytest tests\test_model_shapes.py tests\test_checkpoint.py: 18 passed
ruff check src\aion\model.py src\aion\checkpoint.py tests\test_model_shapes.py tests\test_checkpoint.py: passed
mypy src: passed
ruff check .: passed
pytest: 181 passed
git diff --check: passed
```

Naechste Quelle:

- `ai35` Language Models are Unsupervised Multitask Learners GPT-2.

### Quelle ai35: Language Models are Unsupervised Multitask Learners GPT-2

Lokale Quelle:

- `_research\downloaded_sources\ai_python\ai35_Language_Models_are_Unsupervised_Multitask_Learners_GPT-2.html`
- Die Dateiendung ist irrefuehrend: Der Header ist `%PDF-1.5`; die Quelle hat
  24 Seiten. Seite 4 wurde sowohl als Text extrahiert als auch gerendert
  geprueft.

Quellenerkenntnisse:

- GPT-2 verwendet Byte-Level-BPE, Pre-LayerNorm an jedem Sub-Block,
  eine abschliessende LayerNorm und eine skalierte Initialisierung der
  Residualzweige.
- Die Quelle gibt fuer Residualgewichte einen Initialisierungsfaktor von
  `1/sqrt(N)` an, wobei `N` die Zahl der Residualzweige ist.
- Aion besitzt die Byte-Level-BPE-Strategie sowie Pre-LayerNorm und End-LayerNorm
  bereits. Diese Teile wurden deshalb nicht dupliziert oder umbenannt.

Code-Verfeinerung aus dieser Quelle:

- `ModelConfig.residual_init_scaling` dokumentiert die neue Standardentscheidung
  im Checkpoint-Konfigurationsblock und ist fuer neue Modelle standardmaessig an.
- Nach der allgemeinen Gewichtsinitialisierung skaliert `AionGPT` die
  Attention-Ausgabeprojektion und die zweite FFN-Linearprojektion jedes
  Transformer-Blocks mit `0.02 / sqrt(2 * num_layers)`.
- Die Abbildung `N = 2 * num_layers` ist explizit: Jeder Aion-Block hat einen
  Attention- und einen FFN-Residualzweig. Bei Sparse MoE wird die gleiche Regel
  fuer die Ausgabeprojektionen aller gerouteten und gemeinsamen Experten
  angewandt.
- Das betrifft ausschliesslich frisch initialisierte Modelle. Beim Resume oder
  Laden eines Checkpoints ersetzen die gespeicherten Parameter die anfänglichen
  Werte vollstaendig; es gibt keine Migration und keine Gewichtsveraenderung.
- Ein Modelltest misst die erwartete Standardabweichung fuer dichte FFN- sowie
  MoE-Experten-Ausgabeprojektionen und stellt zugleich sicher, dass QKV bei der
  normalen Basisskalierung bleibt.

Bewusst nicht umgesetzt:

- Kein zweiter Tokenizer oder BPE-Umbau: Aion verwendet bereits den einen
  trainierbaren Byte-Level-BPE-Standard.
- Kein Claim, dass groessere Modellkapazitaet oder Webdaten allein
  Halluzinationen, Bias oder Aufgabenleistung loesen. Das Paper zeigt diese
  Eigenschaften fuer sein eigenes Training, nicht als Garantie fuer Aion.
- Kein GUI-Schalter: Die Skalierung ist eine Startwertregel fuer neue Modelle,
  kein Laufzeitmodus. Sie bleibt dennoch als Checkpoint-Konfiguration
  reproduzierbar festgehalten.

Verifikation:

```text
pytest tests\test_model_shapes.py: 14 passed
mypy src: passed
ruff check .: passed
pytest: 182 passed
git diff --check: passed
```

Naechste Quelle:

- `ai36` Language Models are Few-Shot Learners GPT-3.

### Quelle ai36: Language Models are Few-Shot Learners GPT-3

Lokale Quelle:

- `_research\downloaded_sources\ai_python\ai36_Language_Models_are_Few-Shot_Learners_GPT-3.html`
- Die lokale Datei ist die arXiv-Abstract-Seite mit Titel, Metadaten,
  Abstract und einem Verweis auf das Volltext-PDF. Ein Volltext-PDF liegt fuer
  diese Iteration nicht lokal vor; die Umsetzung bleibt deshalb auf den im
  Abstract explizit belegten Few-Shot-Kern beschraenkt.

Quellenerkenntnisse:

- GPT-3 beschreibt Aufgaben und Few-Shot-Demonstrationen als Textinteraktion,
  ohne Gradientenupdates oder Fine-Tuning fuer die jeweilige Aufgabe.
- Skalierung kann Few-Shot-Verhalten verbessern, ist aber laut Abstract keine
  Garantie: Manche Aufgaben bleiben schwierig, und grosse Webkorpora bringen
  methodische Risiken mit.

Code-Verfeinerung aus dieser Quelle:

- `aion.generate.read_few_shot_examples(...)` liest eine JSONL-Datei in
  stabiler Dateireihenfolge. Jede nicht leere Zeile muss ein Objekt mit den
  nicht leeren Stringfeldern `prompt` und `completion` sein; fehlerhafte Zeilen
  brechen mit Datei- und Zeilennummer klar ab.
- `build_few_shot_prompt(...)` setzt jede Demonstration als exakte
  `prompt + completion`-Fortsetzung vor die aktuelle Aufgabe. Dadurch kann die
  Nutzerin oder der Nutzer das gewünschte Format vollstaendig kontrollieren.
- `aion generate` erhaelt `--few-shot-file` sowie
  `--few-shot-max-examples` (0 = alle). Die Demonstrationen werden fuer den
  PyTorch- und OpenVINO-Pfad identisch vorbereitet.
- Im Tab `Benutzung` gibt es die Felder `Few-Shot Beispiele JSONL` und
  `Few-Shot Max Beispiele (0 = alle)`, eine Dateiauswahl und genaue Tooltips.
  Das Beispiel-Limit hilft, Platz im Kontextfenster fuer die eigentliche
  Aufgabe zu bewahren.
- Few-Shot-Prompting ist ausschliesslich Inference-Kontext: Es startet kein
  Training, veraendert keine Gewichte und erzeugt keinen neuen Checkpoint.

Bewusst nicht umgesetzt:

- Kein behaupteter GPT-3-Volltext-Review und keine Ableitung von nicht lokal
  belegten Architektur-, Daten- oder Skalierungsdetails.
- Keine automatische Auswahl oder Erfindung von Few-Shot-Beispielen. Das waere
  selbst eine inhaltliche Entscheidung und kann Bias oder unpassende Formate
  einschleusen.
- Keine Lockerung des strikten Groundings: Ohne Kontextquelle bleibt dessen
  `Ich weiss es nicht.`-Verhalten unveraendert.

Verifikation:

```text
pytest tests\test_generate.py: 17 passed
ruff check src\aion\generate.py src\aion\cli.py src\aion\gui.py tests\test_generate.py: passed
from aion.gui import AionMainWindow: gui import ok
Offscreen-GUI-Test: Few-Shot-Dateifeld und Beispiel-Limit vorhanden
mypy src: passed
ruff check .: passed
pytest: 183 passed
aion.cli generate --help: zeigt --few-shot-file und --few-shot-max-examples
PDF-Katalog: 55 Dateien, 55 Katalogeintraege, keine fehlenden Dateinamen
git diff --check: passed
```

Naechste Quelle:

- `ai37` Training Compute-Optimal Large Language Models.

### Quelle ai37: Training Compute-Optimal Large Language Models

Lokale Quelle:

- `_research\downloaded_sources\ai_python\ai37_Training_Compute-Optimal_Large_Language_Models.html`
- Die lokale Datei ist die arXiv-Abstract-Seite. Sie enthaelt Titel, Abstract,
  Metadaten und Volltext-Verweis, jedoch kein lokal lesbares Volltext-PDF.

Quellenerkenntnisse:

- Die Abstract-Ergebnisse zeigen: Unter einem gegebenen Compute-Budget sollen
  Modellgroesse und Zahl der Trainings-Tokens gemeinsam wachsen; grosse Modelle
  mit gleichbleibender Datenmenge koennen untertrainiert sein.
- Die Untersuchung trennt Modellgroesse und Tokenmenge als zwei messbare
  Groessen. Sie liefert aus dem lokalen Abstract aber keine universelle
  Zielquote, die sich ohne weitere Annahmen auf Aions Datenqualitaet, MoE und
  Hardware uebertragen laesst.

Code-Verfeinerung aus dieser Quelle:

- Neues, PyTorch-freies Modul `aion.training_plan` erstellt einen
  `TrainingTokenPlan` fuer neue Laeufe und Resume-Laeufe. Es unterscheidet
  zusaetzlich geplante Micro-Steps von der konfigurierten Ziel-Gesamtmenge.
- Der Plan rechnet `batch_size * context_length` Tokens pro Micro-Step,
  beruecksichtigt bei Resume nur die noch auszufuehrenden Schritte und zeigt die
  ungefaehre Zahl der Optimizer-Updates bei Gradient Accumulation.
- Der Tokenplan zeigt `dataset_tokens` und eine Schaetzung der Datenpaesse.
  Diese ist absichtlich als Schaetzung markiert, weil Data-Stride und wiederholte
  DataLoader-Epochen Tokenpositionen mehrfach sehen koennen.
- Gesamtparameter und aktive Parameter pro Token werden fuer Sparse MoE getrennt
  ausgewiesen. Dadurch bleibt sichtbar, ob sich eine Aussage auf gespeicherte
  Modellkapazitaet oder auf die aktiv genutzte Kapazitaet bezieht.
- Der Trainingsstart schreibt den kompakten Plan ins Status-Log. Im Training-Tab
  erklaeren die Hovertexte von `Steps` und `Gradient Accumulation` die
  Tokenrechnung und den Unterschied zu Optimizer-Updates.

Bewusst nicht umgesetzt:

- Kein fest verdrahtetes Chinchilla-Verhaeltnis und kein automatisches Aendern
  von Steps, Modellgroesse oder Daten. Das lokale Abstract rechtfertigt keine
  universelle Zahl fuer dieses Projekt.
- Keine Aussage, dass mehr Tokens schlechte Daten, Halluzinationen oder Bias
  loesen. Datenqualitaet, Held-out-Evaluation und Grounding bleiben eigene
  Anforderungen.
- Kein Volltext-PDF-Review und keine nicht lokal belegten Skalierungsdetails.

Verifikation:

```text
pytest tests\test_train_resources.py: 34 passed
ruff check src\aion\training_plan.py src\aion\data.py src\aion\train.py tests\test_train_resources.py: passed
mypy src: passed
ruff check .: passed
pytest: 184 passed
Offscreen-GUI-Test: Tokenplan- und Optimizer-Update-Tooltips vorhanden
PDF-Katalog: 55 Dateien, 55 Katalogeintraege, keine fehlenden Dateinamen
git diff --check: passed
```

Naechste Quelle:

- `ai38` Scaling Laws for Neural Language Models.

### Quelle ai38: Scaling Laws for Neural Language Models

Lokale Quelle:

- `_research\downloaded_sources\ai_python\ai38_Scaling_Laws_for_Neural_Language_Models.html`
- Die lokale Datei ist eine arXiv-Abstract-Seite mit Titel, Metadaten, Abstract
  und einem Volltext-Verweis. Ein Volltext-PDF liegt fuer diese Iteration nicht
  lokal vor; daher wurden keine paper-spezifischen Exponenten oder Formeln
  uebernommen.

Quellenerkenntnisse:

- Der Abstract beschreibt Cross-Entropy-Loss als empirisch abhaengig von
  Modellgroesse, Datenmenge und Trainings-Compute.
- Er nennt Overfitting, Datenmenge und Trainingsgeschwindigkeit als messbare
  Zusammenhaenge. Damit braucht ein Trainingslauf mehr als eine Schrittzahl:
  beobachtete Tokenexposition und getrennte Validierung muessen sichtbar sein.

Code-Verfeinerung aus dieser Quelle:

- `aion.training_plan.TrainingScaleProgress` berechnet ausschliesslich die
  waehrend der aktuellen Prozessausfuehrung gesehenen Tokens. Bei Resume werden
  fruehere Laeufe nicht geschaetzt oder als neu beobachtete Tokens ausgegeben.
- Jeder JSONL-Metrikpunkt in `trainer_metrics.jsonl` enthaelt jetzt
  `run_tokens_seen`, `run_token_progress`,
  `run_tokens_per_total_parameter` und
  `run_tokens_per_active_parameter`. Dadurch bleibt der Unterschied zwischen
  gespeicherter und pro Token aktivierter MoE-Kapazitaet sichtbar.
- Dieselben Skalare erscheinen in TensorBoard unter `Scale/...`. Das Log zeigt
  bei jedem Metrikpunkt ausserdem die echte Tokenzahl und den Fortschritt des
  aktuell gestarteten Laufs.
- Wenn eine Validierung stattfindet, schreibt Aion `eval_train_loss_gap` als
  `eval_loss - aktueller_train_loss` in JSONL und TensorBoard. Der Hovertext von
  `Eval alle n Steps` ordnet ihn als Warnsignal ein, nicht als alleinigen
  Generalisierungs- oder Overfitting-Beweis.

Bewusst nicht umgesetzt:

- Keine automatische Anpassung von Modellgroesse, Datenmenge oder Steps und
  keine feste Power-Law- oder Compute-Zielzahl. Die lokale Quelle liefert nur
  den Abstract und keine auf Aion uebertragbare Konstante.
- Kein als exakt deklarierter FLOPs-Zaehler. Ohne einen fuer Aions Sparse-MoE,
  Offload, Mixed Precision und Hardwarepfad validierten Kostenzaehler waere das
  nur eine scheinbare Messgenauigkeit.
- Keine Aussage, dass ein kleiner Loss-Gap Bias, Halluzinationen oder
  Aufgabenqualitaet garantiert behebt. Hierzu bleiben Datenpruefung, Grounding
  und getrennte Evaluation notwendig.

Verifikation:

```text
pytest tests\test_train_resources.py tests\test_tensorboard_logging.py: 42 passed
ruff check src\aion\training_plan.py src\aion\tensorboard_logging.py src\aion\train.py src\aion\gui.py tests\test_train_resources.py tests\test_tensorboard_logging.py: passed
mypy src: passed (28 source files)
Offscreen-GUI-Import: gui import ok
```

Naechste Quelle:

- `ai39` SentencePiece Paper.

### Quelle ai39: SentencePiece Paper

Lokale Quelle:

- `_research\downloaded_sources\ai_python\ai39_SentencePiece_Paper.html`
- Die lokale Datei ist eine arXiv-Abstract-Seite mit Titel, Metadaten, Abstract
  und PDF-Verweis. Ein Volltext-PDF liegt fuer diese Iteration nicht lokal vor.

Quellenerkenntnisse:

- SentencePiece beschreibt sprachunabhaengige Subword-Tokenisierung und
  Detokenisierung direkt auf rohen Saetzen. Der aufrufende Datenpfad muss dafuer
  keine vorgelagerte Wortsegmentierung erfinden.
- Der lokale Abstract berichtet vergleichbare NMT-Ergebnisse fuer direkte
  Subword-Ausbildung auf Rohsaetzen, gibt aber keine allgemeine Rangfolge oder
  Konfiguration, die einen Austausch von Aions ByteLevel-BPE rechtfertigt.

Code-Verfeinerung aus dieser Quelle:

- `aion.inspect-tokenizer` laedt den bestehenden Aion-Tokenizer und untersucht
  rohe UTF-8-Textproben ohne vorherige Wortzerlegung oder Textmutation.
- Die Analyse meldet Zeichen, Tokens, Tokens pro Zeichen, UNK-Tokens,
  UNK-Anteil und die Zahl exakter Decode-Roundtrips. Damit ist die
  Sprach-/Unicode-Abdeckung konkret messbar, statt nur aus der Konfiguration
  angenommen zu werden.
- `--max-chars-per-file` begrenzt die Stichprobe pro Datei standardmaessig auf
  100.000 Zeichen. Das haelt die Diagnose auf grossen Korpora RAM-schonend;
  `--output` kann den Report als JSON speichern.
- Im Quellen-Tab prueft `Tokenizer auf Rohtext pruefen` die markierte
  Trainingsdatei mit dem gespeicherten Standard-Tokenizer. Das GUI-Log erhaelt
  dieselben Kennzahlen; ein Hovertext erklaert Nutzung und Speichergrenze.

Bewusst nicht umgesetzt:

- Kein zweiter Tokenizer, kein Legacy-Fallback und keine stillschweigende
  Umstellung bestehender Checkpoints. Aion behaelt den einen trainierten
  ByteLevel-BPE-Standard mit Tokenizer-Sidecar bei.
- Keine Aussage, dass eine niedrige Tokenrate oder ein UNK-freier Roundtrip
  Sprachqualitaet, Fairness oder faktische Korrektheit garantiert. Die Werte
  pruefen nur die Tokenisierungsabdeckung der gewaehlten Textprobe.
- Kein Volltext-Review und keine Uebernahme nicht lokal belegter
  SentencePiece-Konfigurationsdetails.

Verifikation:

```text
pytest tests\test_tokenizer.py tests\test_activity_log.py tests\test_gui_activity_log.py: 12 passed
ruff check src\aion\tokenizer.py src\aion\cli.py src\aion\gui.py tests\test_tokenizer.py: passed
mypy src: passed (29 source files)
aion inspect-tokenizer --tokenizer tokenizers\aion_bpe.json --input data\sample.txt: chars=329 tokens=65 unk=0 roundtrip_ok=1/1
```

Naechste Quelle:

- `ai40` Neural Machine Translation of Rare Words with Subword Units.

### Quelle ai40: Neural Machine Translation of Rare Words with Subword Units

Lokale Quelle:

- `_research\downloaded_sources\ai_python\ai40_Neural_Machine_Translation_of_Rare_Words_with_Subword_Units.html`
- Die lokale Datei ist eine arXiv-Abstract-Seite mit Titel, Metadaten, Abstract
  und PDF-Verweis. Der Volltext wurde in dieser Iteration nicht lokal gelesen.

Quellenerkenntnisse:

- Der Abstract beschreibt ein Kernproblem fester Vokabulare: Sprache bleibt
  offen, seltene und unbekannte Woerter kommen immer vor.
- Subword-Einheiten sind laut Quelle besonders fuer Namen, Komposita, verwandte
  Woerter und Lehnwoerter geeignet, weil diese oft ueber kleinere Einheiten
  kopiert, transliteriert, zusammengesetzt oder morphologisch verarbeitet werden
  koennen.
- Als Segmentierung wird neben einfachen Character-n-grammen explizit
  Byte-Pair-Encoding genannt. Das stuetzt Aions aktuellen ByteLevel-BPE-Pfad,
  ersetzt aber nicht automatisch die Notwendigkeit, den konkreten Tokenizer auf
  dem eigenen Korpus zu pruefen.

Code-Verfeinerung aus dieser Quelle:

- `aion inspect-tokenizer` meldet nun nicht nur globale Kennzahlen, sondern
  zusaetzlich die am staerksten fragmentierten Rohtext-Segmente.
- Ein fragmentiertes Segment enthaelt: Quelle, Startposition, Textvorschau,
  Zeichenlaenge, Tokenanzahl, Tokens pro Zeichen, UNK-Tokens und
  Nicht-ASCII-Hinweis im JSON-Report.
- Neue CLI-Optionen:
  - `--rare-segment-limit`: Anzahl auffaelliger Segmente im Report; `0`
    deaktiviert die Liste.
  - `--rare-segment-max-chars`: begrenzt die Textvorschau je Segment.
- Der Quellen-Tab hat neue Felder `Fragmentierte Segmente` und
  `Segment-Vorschau Zeichen`. Damit kann man direkt nach dem
  Tokenizer-Training sehen, welche seltenen Woerter, Komposita, Namen oder
  Unicode-Faelle besonders teuer tokenisiert werden.

Bewusst nicht umgesetzt:

- Kein Austausch des Standards: Aion bleibt bei einem trainierten
  Hugging-Face-ByteLevel-BPE-Tokenizer mit Sidecar-Vertrag.
- Kein zweiter Tokenizer und kein Legacy-Fallback. ai40 stuetzt Subword-BPE,
  fordert aber aus der lokal gelesenen Quelle keinen parallelen Tokenizerpfad.
- Kein Qualitaetsversprechen: wenig Fragmentierung hilft Effizienz und
  Abdeckung, garantiert aber keine Fairness, Faktenrichtigkeit oder gute
  Antworten.

Verifikation:

```text
pytest: 196 passed
ruff check .: passed
mypy src: passed (29 source files)
Offscreen-GUI-Import: gui import ok
aion inspect-tokenizer --tokenizer tokenizers\aion_bpe.json --input data\sample.txt --rare-segment-limit 5: chars=329 tokens=65 fragmented_segments=5
PDF-Katalogabgleich: pdfs=55 missing=0
```

Naechste Quelle:

- `ai41` AdamW Decoupled Weight Decay.

### Quelle ai41: AdamW Decoupled Weight Decay

Lokale Quelle:

- `_research\downloaded_sources\ai_python\ai41_AdamW_Decoupled_Weight_Decay.html`
- Die lokale Datei ist eine arXiv-Abstract-Seite mit Titel, Metadaten, Abstract,
  DOI und PDF-Verweis. Der Volltext wurde in dieser Iteration nicht lokal
  gelesen.

Quellenerkenntnisse:

- Der Abstract trennt L2-Regularisierung und Weight Decay: Bei klassischem SGD
  sind sie, passend skaliert, gleichwertig; bei adaptiven Optimierern wie Adam
  gilt diese Gleichwertigkeit laut Quelle nicht.
- AdamW stellt die urspruengliche Weight-Decay-Idee wieder her, indem der Decay
  vom Optimierungsschritt bezogen auf die Loss-Gradienten entkoppelt wird.
- Der Abstract berichtet, dass diese Entkopplung die Wahl des
  Weight-Decay-Faktors von der Learning Rate entkoppelt und die
  Generalisierung von Adam verbessern kann. Daraus folgt fuer Aion: Der
  Trainingslog soll nicht nur `AdamW` nennen, sondern sichtbar machen, dass
  Decay wirklich als AdamW-/AdamW8bit-Regularisierung laeuft.

Code-Verfeinerung aus dieser Quelle:

- `aion.optimizers` hat jetzt `OptimizerRegularizationReport`.
- `build_optimizer_regularization_report(...)` zaehlt Optimizer-Gruppen,
  trainierte Parameter, Parameter mit/ohne Weight Decay sowie aktive Learning-
  Rate- und Weight-Decay-Werte.
- `format_optimizer_regularization(...)` formatiert den Vertrag fuer den
  Trainingslog, z.B.:
  `Optimizer-Regularisierung: decoupled_weight_decay=ja groups=1 ...`
- Der Trainingsstart druckt diese Zeile direkt nach `Optimizer: ...`.
- Der GUI-Hovertext fuer `Weight Decay` erklaert nun explizit, dass es
  decoupled AdamW/AdamW8bit Weight Decay ist und keine zusaetzliche L2-Strafe
  im Loss.

Bewusst nicht umgesetzt:

- Kein Wechsel weg von AdamW. Aion nutzte bereits PyTorch AdamW und optional
  bitsandbytes AdamW8bit; ai41 bestaetigt diesen Pfad.
- Keine neue LR/Weight-Decay-Heuristik aus dem Abstract abgeleitet. Die lokale
  Quelle enthaelt keine allgemein uebertragbare Zielkonstante fuer Aions MoE,
  Datenmischungen oder Hardware.
- Keine Parameter-Ausnahmen wie Bias/Norm/Embedding ohne eigene Quelle
  eingefuehrt. Der aktuelle Report zeigt transparent, welche Parametergruppen
  tatsaechlich Decay bekommen.

Verifikation:

```text
pytest tests\test_optimizers.py: 7 passed
pytest: 198 passed
ruff check .: passed
mypy src: passed (29 source files)
Offscreen-GUI-Import: gui import ok
aion train --device cpu --steps 1 --optimizer adamw --weight-decay 0.1: Optimizer-Regularisierung decoupled_weight_decay=ja
PDF-Katalogabgleich: pdfs=55 missing=0
```

Naechste Quelle:

- `ai42` Layer Normalization.

### Quelle ai42: Layer Normalization

Lokale Quelle:

- `_research\downloaded_sources\ai_python\ai42_Layer_Normalization.html`
- Die lokale Datei ist eine arXiv-Abstract-Seite mit Titel, Metadaten, Abstract,
  DOI und PDF-Verweis. Der Volltext wurde in dieser Iteration nicht lokal
  gelesen.

Quellenerkenntnisse:

- Der Abstract begruendet Normalisierung als Mittel, Trainingszeit und
  instabile Aktivitaetsdynamiken in tiefen Netzen zu reduzieren.
- Batch Normalization nutzt laut Abstract Mini-Batch-Statistiken; deren Wirkung
  haengt von der Batchgroesse ab und ist nicht offensichtlich auf rekurrente
  Netze uebertragbar.
- Layer Normalization berechnet Mittelwert und Varianz dagegen aus allen
  Inputs einer Layer fuer einen einzelnen Trainingsfall.
- LayerNorm gibt jedem Neuron danach eine eigene adaptive Skalierung und einen
  Bias und fuehrt laut Abstract in Training und Test exakt dieselbe Berechnung
  aus. Fuer Aion heisst das: Die vorhandene Pre-LN-Transformer-Struktur soll
  nicht stillschweigend angenommen, sondern sichtbar und pruefbar sein.

Code-Verfeinerung aus dieser Quelle:

- `ModelConfig.layer_norm_eps` ist jetzt ein expliziter, validierter
  Modellparameter. Der Default bleibt `1e-5`, also kompatibel mit der bisherigen
  PyTorch-LayerNorm-Nutzung.
- Alle Transformer-Pre-LayerNorms (`norm1`, `norm2`) und die abschliessende
  Modell-LayerNorm nutzen denselben konfigurierten `layer_norm_eps`.
- `aion.model` hat `LayerNormSummary`, `layer_norm_summary(...)` und
  `format_layer_norm_summary(...)`.
- Der Trainingsstart loggt jetzt eine Zeile wie:
  `LayerNorm: contract=ok pre_ln_blocks=6/6 final_ln=ja modules=13/13 eps=1e-05 ...`
- Die Ausgabe macht sichtbar, ob Aions erwarteter Pre-LN-Vertrag erhalten ist:
  zwei LayerNorms pro Transformer-Block plus eine End-LayerNorm. Ausserdem
  zeigt sie die aktiven `eps`-Werte und die Anzahl affiner Norm-Parameter.

Bewusst nicht umgesetzt:

- Kein Wechsel zu RMSNorm, ScaleNorm oder anderer Normalisierung. Diese Quelle
  belegt LayerNorm, aber liefert aus dem lokal gelesenen Abstract keinen Grund
  fuer einen Architekturwechsel.
- Keine BatchNorm in das Sprachmodell eingebaut. Gerade die Batchgroessen-
  Abhaengigkeit ist laut Abstract ein Grund fuer LayerNorm.
- Keine Aussage ueber Paper-Details ausserhalb des lokal vorhandenen Abstracts.

Verifikation:

```text
pytest tests\test_model_shapes.py: 16 passed
pytest: 200 passed
ruff check .: passed
mypy src: passed (29 source files)
Offscreen-GUI-Import: gui import ok
Trainings-Smoke: LayerNorm-Logzeile contract=ok pre_ln_blocks=6/6 final_ln=ja modules=13/13 eps=1e-05
PDF-Katalogabgleich: pdfs=55 missing=0, ai42 liegt nur als arXiv-Abstract-Seite vor
```

Naechste Quelle:

- `ai43` LoRA Paper.

### Quelle ai43: LoRA Paper

Lokale Quelle:

- `_research\downloaded_sources\ai_python\ai43_LoRA_Paper.html`
- Die lokale Datei ist eine arXiv-Abstract-Seite mit Titel, Metadaten, Abstract,
  Kommentarzeile, DOI, PDF-/HTML-Verweis und GitHub-Link. Der Volltext wurde in
  dieser Iteration nicht lokal gelesen.

Quellenerkenntnisse:

- Der Abstract stellt LoRA als Alternative zum vollen Fine-Tuning grosser
  pretrained Modelle dar, weil vollstaendige Kopien aller Parameter fuer jede
  Aufgabe oder Domaene teuer werden.
- LoRA friert pretrained Gewichte ein und injiziert trainierbare
  Low-Rank-Zerlegungsmatrizen in Transformer-Layer. Das reduziert laut Abstract
  die Zahl trainierbarer Parameter und den GPU-Speicherbedarf deutlich.
- Der Abstract nennt als wichtiges Abgrenzungsmerkmal zu klassischen Adaptern:
  keine zusaetzliche Inferenzlatenz. Fuer Aion war genau das der fehlende
  Vertrag, weil der bisherige LoRA-Wrapper bei jeder Inferenz noch den
  Adapterpfad `B(A(x))` ausfuehrte.

Code-Verfeinerung aus dieser Quelle:

- `LoRALinear` hat jetzt `merge()` und `unmerge()`.
- `merge()` berechnet die Low-Rank-Aenderung `B @ A * scaling` und addiert sie
  direkt auf `base.weight`. Danach nutzt `forward(...)` nur noch den
  eingefrorenen Basis-Linear-Layer.
- `unmerge()` subtrahiert dieselbe Aenderung wieder, damit Tests oder spaetere
  Trainingspfade den Adapterzustand zurueckbekommen koennen.
- Neue Modell-Helfer:
  - `merge_lora_adapters(model)`
  - `unmerge_lora_adapters(model)`
  - `lora_adapter_summary(model)`
- PyTorch-Generierung ruft den Merge nach Device-Platzierung und vor der
  Token-Erzeugung automatisch auf.
- OpenVINO-Export merged LoRA vor `ov.convert_model(...)`, sodass der exportierte
  Graph keine separaten LoRA-Matrixmultiplikationen enthalten muss.
- Trainingsstarts mit aktivem LoRA loggen zusaetzlich den Adapterzustand, z.B.
  `LoRA: layers=2 ranks=8 merged=0/2 adapter_trainable=...`.

Bewusst nicht umgesetzt:

- Kein neues LoRA-Zielmodul aus dem Abstract abgeleitet. Der Abstract nennt
  Transformer-Layer allgemein; Aions bisherige Zielmodule bleiben explizit
  konfigurierbar.
- Kein Multi-LoRA-Routing und keine Adapter-Bibliothek importiert. Die Quelle
  belegt den Low-Rank-Ansatz, nicht die Notwendigkeit eines externen PEFT-Pfads.
- Kein Speicher- oder Qualitaetsversprechen fuer Aions kleine lokale Modelle:
  die im Abstract genannten Faktoren beziehen sich auf die dort untersuchten
  Grossmodelle und Setups.

Verifikation:

```text
pytest tests\test_model_shapes.py: 17 passed
pytest: 201 passed
ruff check .: passed
mypy src: passed (29 source files)
Offscreen-GUI-Import: gui import ok
Trainings-Smoke mit --lora-rank 2: LoRA: layers=12 ranks=2 merged=0/12 adapter_trainable=18,432
Generierungs-Smoke aus LoRA-Checkpoint: erfolgreich, automatischer Mergepfad laeuft
PDF-Katalogabgleich: pdfs=55 missing=0, ai43 liegt nur als arXiv-Abstract-Seite vor
```

Naechste Quelle:

- `ai44` FlashAttention.

## ai44 - FlashAttention

Quelle:

- `../_research/downloaded_sources/ai_python/ai44_FlashAttention.html`
- arXiv: `FlashAttention: Fast and Memory-Efficient Exact Attention with
  IO-Awareness`

Lokaler Quellenstand:

- Lokal liegt die arXiv-Abstract-Seite vor, nicht der vollstaendige PDF-Text.
  Deshalb wurden nur Titel, Abstract und Metadaten verarbeitet.

Kernerkenntnisse aus der Quelle:

- Self-Attention ist bei langen Sequenzen zeit- und speicherquadratisch.
- Der Abstract nennt IO-Bewusstsein als fehlendes Prinzip vieler frueherer
  Attention-Optimierungen: entscheidend sind nicht nur FLOPs, sondern auch
  Lese-/Schreibzugriffe zwischen GPU-HBM und On-Chip-SRAM.
- FlashAttention ist im Abstract als exakter Attention-Algorithmus beschrieben,
  der Tiling nutzt, HBM-Zugriffe reduziert und dadurch lange Kontexte schneller
  und speichereffizienter macht.
- Block-sparse FlashAttention wird ebenfalls genannt, aber der lokal
  verfuegbare Abstract reicht nicht fuer eine eigene block-sparse
  Implementierung.

Code-Review vor der Aenderung:

- `CausalSelfAttention` nutzte bereits
  `torch.nn.functional.scaled_dot_product_attention(...)` mit `is_causal=True`.
- Der alte persistente quadratische `causal_mask`-Buffer war schon aus neuen
  Modellen entfernt; alte Checkpoints werden im Loader nur fuer diesen
  Alt-Buffer bereinigt.
- Was fehlte, war ein sichtbarer, testbarer Vertrag: Beim Training war nicht
  sofort erkennbar, ob Aion wirklich den nativen SDPA-Pfad ohne persistenten
  Masken-Buffer nutzt.

Umsetzung:

- `AttentionKernelSummary` in `aion.model` dokumentiert den Attention-Vertrag:
  Anzahl Attention-Module, SDPA-Pfad, kausalen Modus, persistente
  `causal_mask`-Buffer, Dropoutwerte und PyTorch-Laufzeitdispatch.
- `format_attention_kernel_summary(model)` gibt eine kurze Trainingslog-Zeile
  aus, z.B.:

```text
Attention: contract=ok torch_sdpa=ja causal=ja modules=6 causal_mask_buffers=0 dropout=0.1 flash_backend=PyTorch_runtime_dispatch
```

- `train.py` loggt diese Zeile beim Trainingsstart direkt nach der
  Parameteruebersicht.
- `tests/test_model_shapes.py` prueft, dass der Vertrag `contract=ok` meldet,
  SDPA aktiv ist und keine persistenten quadratischen Masken-Buffer vorhanden
  sind.

Was bewusst nicht umgesetzt wurde:

- Keine eigene FlashAttention-Kernel-Implementierung. Das waere ohne
  vollstaendige Quelle, Kernel-Tests und hardwareabhaengige Backends riskant.
- Keine Behauptung, dass jeder Lauf garantiert den FlashAttention-Kernel nutzt.
  Aion nutzt PyTorch-SDPA; PyTorch waehlt je nach Hardware, dtype, Build und
  Tensorform den konkreten Backend-Kernel.
- Kein block-sparse Attention-Pfad aus dem Abstract abgeleitet.

Auswirkung in GUI/Modell:

- Die Modellarchitektur bleibt kompatibel.
- In der GUI erscheint die neue Information im Trainingslog. Nutzer sehen, ob
  der speicherschonende SDPA-Vertrag eingehalten wird.
- Fuer Langkontext bleibt dies eine Grundlage, ersetzt aber noch nicht
  KV-Cache, Sliding Window, Paging oder echte Million-Token-Architektur.

Verifikation:

```text
pytest tests\test_model_shapes.py: 18 passed
pytest: 202 passed
ruff check .: passed
mypy src: passed (29 source files)
Offscreen-GUI-Import: gui import ok
Trainings-Smoke CPU mit 1 Step: Attention: contract=ok torch_sdpa=ja causal=ja modules=6 causal_mask_buffers=0
PDF-Katalogabgleich: pdfs=55 missing=0, ai44 liegt nur als arXiv-Abstract-Seite vor
```

Naechste Quelle:

- `ai45` FlashAttention-2.

## ai45 - FlashAttention-2

Quelle:

- `../_research/downloaded_sources/ai_python/ai45_FlashAttention-2.html`
- arXiv: `FlashAttention-2: Faster Attention with Better Parallelism and Work
  Partitioning`

Lokaler Quellenstand:

- Lokal liegt die arXiv-Abstract-Seite vor, nicht der vollstaendige PDF-Text.
  Deshalb wurden nur Titel, Abstract und Metadaten verarbeitet.

Kernerkenntnisse aus der Quelle:

- Lange Sequenzen bleiben laut Abstract ein zentrales Skalierungsproblem fuer
  Sprache, hochaufloesende Bilder, Code, Audio und Video.
- FlashAttention-2 adressiert nicht nur Speicherzugriffe, sondern vor allem
  Work Partitioning: weniger Nicht-Matmul-FLOPs, mehr Parallelisierung auch bei
  einem einzelnen Head und weniger Shared-Memory-Kommunikation zwischen Warps.
- Die Quelle berichtet hoeheren theoretischen FLOP-Nutzungsgrad und schnellere
  GPT-artige Trainingslaeufe auf A100. Diese Zahlen wurden nicht auf Aion
  uebertragen, weil Aions lokale Hardware, PyTorch-Build und Modellgroesse
  anders sind.

Code-Review vor der Aenderung:

- Nach `ai44` loggte Aion bereits den nativen PyTorch-SDPA-Pfad, kausalen
  Modus und fehlende persistente `causal_mask`-Buffer.
- Fuer FlashAttention-2 fehlte im Log aber die parallelisierungsrelevante
  Attention-Geometrie: Anzahl Heads, Head-Dim, Kontextlaenge und ob Q/K/V in
  einer fused Projektion erzeugt werden.

Umsetzung:

- `AttentionKernelSummary` meldet jetzt zusaetzlich:
  - `num_heads`
  - `head_dims`
  - `context_length`
  - `fused_qkv_projection`
  - `exposes_parallel_attention_geometry`
- `format_attention_kernel_summary(model)` schreibt diese Werte in die
  Trainingslog-Zeile:

```text
Attention: contract=ok torch_sdpa=ja causal=ja modules=6 heads=8 head_dim=32 context=256 qkv_fused=ja causal_mask_buffers=0 dropout=0.1 flash_backend=PyTorch_runtime_dispatch work_partitioning=backend
```

- `tests/test_model_shapes.py` prueft, dass Heads, Head-Dim, Kontextlaenge und
  fused QKV korrekt berichtet werden.

Was bewusst nicht umgesetzt wurde:

- Keine eigene FlashAttention-2-CUDA-/Triton-Implementierung.
- Kein falscher Schalter `--flash-attention-2`, der mehr verspricht als die
  installierte Runtime leisten kann.
- Keine Uebertragung der im Abstract genannten A100-Speedups auf CPU, XPU,
  NPU oder kleine lokale Aion-Modelle.

Auswirkung in GUI/Modell:

- Die Modellarchitektur bleibt kompatibel.
- Im GUI-Trainingslog ist sichtbar, ob Aion dem Backend eine saubere
  parallelisierbare Head-/QKV-Struktur gibt.
- Die konkrete Work-Partitionierung bleibt Aufgabe von PyTorch-SDPA und dem
  darunterliegenden Kernel.

Verifikation:

```text
pytest tests\test_model_shapes.py: 18 passed
pytest: 202 passed
ruff check .: passed
mypy src: passed (29 source files)
Offscreen-GUI-Import: gui import ok
Trainings-Smoke CPU mit 1 Step: Attention: contract=ok torch_sdpa=ja causal=ja modules=6 heads=8 head_dim=32 context=32 qkv_fused=ja causal_mask_buffers=0 work_partitioning=backend
PDF-Katalogabgleich: pdfs=55 missing=0, ai45 liegt nur als arXiv-Abstract-Seite vor
```

Naechste Quelle:

- `ai46` RoFormer Rotary Position Embedding.

## ai46 - RoFormer Rotary Position Embedding

Quelle:

- `../_research/downloaded_sources/ai_python/ai46_RoFormer_Rotary_Position_Embedding.html`
- arXiv: `RoFormer: Enhanced Transformer with Rotary Position Embedding`

Lokaler Quellenstand:

- Lokal liegt die arXiv-Abstract-Seite vor, nicht der vollstaendige PDF-Text.
  Deshalb wurden nur Titel, Abstract und Metadaten verarbeitet.

Kernerkenntnisse aus der Quelle:

- Die Quelle beschreibt Positionskodierung als wirksame Zusatzinformation fuer
  Transformer, damit Abhaengigkeiten zwischen Elementen verschiedener
  Sequenzpositionen gelernt werden koennen.
- RoPE kodiert absolute Positionen mit einer Rotationsmatrix und bringt zugleich
  eine explizite relative Positionsabhaengigkeit in die Self-Attention.
- Als Eigenschaften nennt der Abstract flexiblere Sequenzlaengen, abnehmende
  Inter-Token-Abhaengigkeit bei groesserer relativer Distanz und die
  Moeglichkeit, relative Positionskodierung auch mit linearer Self-Attention zu
  verbinden.

Code-Review vor der Aenderung:

- Aion nutzte bisher ausschliesslich eine gelernte
  `position_embedding`-Tabelle, die Token-Embeddings additiv ergaenzt.
- Dieser Pfad speichert fuer jede Kontextposition Gewichte und bindet die
  Positionsdarstellung direkt an die trainierte Kontextlaenge.
- In der Attention-Zusammenfassung fehlte ein klarer Hinweis, welche
  Positionskodierung aktiv ist.

Umsetzung:

- `ModelConfig` hat jetzt `position_encoding=rope|learned` und `rope_theta`.
  Neue Modelle starten standardmaessig mit `rope`.
- `CausalSelfAttention` rotiert bei `rope` Query und Key direkt vor
  `torch.nn.functional.scaled_dot_product_attention(...)`.
- Bei `rope` erzeugt `AionGPT` keine gelernte Positions-Tabelle mehr; bei
  `learned` bleibt die alte Tabelle explizit verfuegbar.
- `attention_kernel_summary(...)` und das Trainingslog melden jetzt:

```text
Attention: contract=ok torch_sdpa=ja causal=ja modules=6 heads=8 head_dim=32 context=256 pos=rope rope_theta=10000 learned_pos_table=nein qkv_fused=ja causal_mask_buffers=0 dropout=0.1 flash_backend=PyTorch_runtime_dispatch work_partitioning=backend
```

- CLI und GUI bekommen neue Trainingsfelder:
  - `--position-encoding rope|learned`
  - `--rope-theta`
  - GUI-Felder `Positionskodierung` und `RoPE theta`
- Checkpoints ohne neues Config-Feld werden als `learned` geladen, weil deren
  gespeicherter State real eine `position_embedding.weight`-Tabelle enthaelt.
  Das ist kein zweiter Trainingsstandard, sondern ein Checkpoint-Migrationsschutz.

Was bewusst nicht umgesetzt wurde:

- Kein dynamisches RoPE-Scaling oder Million-Token-Kontext aus dieser
  Abstract-Seite abgeleitet.
- Keine Behauptung, dass RoPE allein ein 1-Million-Token-Modell loest. Dafuer
  braucht Aion spaeter zusaetzlich KV-Cache-/Paging-/Attention-Strategien,
  Daten- und Evaluationsarbeit.
- Keine Loeschung alter Checkpoints; sie bleiben architektonisch korrekt ladbar.

Auswirkung in GUI/Modell:

- Neue Trainingsstarts nutzen standardmaessig RoPE und sparen die gelernte
  Positions-Tabelle ein.
- Im Training-Tab ist die Positionskodierung auswaehlbar. Beim Resume gibt der
  Checkpoint seine Architektur vor; Aion loggt, wenn ein GUI-/CLI-Wert deshalb
  ignoriert wird.
- Das Trainingslog macht sichtbar, ob `rope` oder `learned` aktiv ist.

Verifikation:

```text
pytest tests\test_model_shapes.py tests\test_config.py tests\test_checkpoint.py: 32 passed
pytest: 207 passed
ruff check .: passed
mypy src: passed (29 source files)
Offscreen-GUI-Import: gui import ok
Trainings-Smoke CPU mit 1 Step: Attention: ... pos=rope rope_theta=10000 learned_pos_table=nein
PDF-Katalogabgleich: pdfs=55 missing=0, ai46 liegt nur als arXiv-Abstract-Seite vor
```

Naechste Quelle:

- `ai47` GLU Variants Improve Transformer.

## ai47 - GLU Variants Improve Transformer

Quelle:

- Lokal: `..\_research\downloaded_sources\ai_python\ai47_GLU_Variants_Improve_Transformer.html`
- Original: https://arxiv.org/abs/2002.05202
- Stand: gelesen am 2026-06-27.

Quellenstatus:

- Die lokale Datei ist eine arXiv-Abstract-Seite, nicht der Volltext.
- Belegt sind Titel, Autor, Datum und Abstract. Der Abstract beschreibt GLU als
  komponentenweises Produkt zweier linearer Projektionen, wobei eine Projektion
  durch Sigmoid geht. Er sagt ausserdem, dass Varianten moeglich sind, indem
  Sigmoid durch andere nichtlineare oder lineare Funktionen ersetzt wird, und
  dass einige dieser Varianten in Transformer-Feed-Forward-Sublayern bessere
  Qualitaet als typische ReLU- oder GELU-Aktivierungen liefern.

Gezogene Erkenntnisse:

- Der FFN-Block ist kein reines Implementierungsdetail: Aktivierungs- und
  Gate-Struktur beeinflussen Modellqualitaet direkt.
- Ein GLU-artiger FFN braucht zwei lineare Eingangsprojektionen: einen
  Wertepfad und einen Gatepfad.
- Verschiedene Gatefunktionen muessen explizit waehlbar und im Checkpoint
  gespeichert sein, weil sie Gewichtsnamen und Gewichtformen aendern.
- Bestehende Aion-Checkpoints duerfen nicht still auf eine andere FFN-Struktur
  umgedeutet werden.

Umsetzung:

- `ModelConfig.feed_forward_variant` ist neu und akzeptiert
  `swiglu`, `geglu`, `glu`, `bilinear` und `gelu`.
- Neue Modelle nutzen standardmaessig `swiglu`. Das ist der moderne gated
  Pfad; `gelu` bleibt als explizite Legacy-/Vergleichsoption vorhanden.
- `FeedForward` baut fuer `gelu` weiterhin den alten Sequential-Pfad
  `net.0/net.2`, damit alte Checkpoints ihre gespeicherten Gewichte exakt
  wiederfinden.
- Gated Varianten nutzen `input_projection`, `gate_projection` und
  `output_projection`; Gatefunktionen sind:
  `swiglu -> silu`, `geglu -> gelu`, `glu -> sigmoid`, `bilinear -> linear`.
- Gated Varianten skalieren die Hidden-Groesse mit `2/3`. Dadurch bleibt das
  Parameterbudget nahe am klassischen `Linear -> GELU -> Linear`-FFN, statt
  durch die zweite Eingangsprojektion unkontrolliert zu wachsen.
- Der Checkpoint-Lader setzt fehlendes `feed_forward_variant` auf `gelu`.
  Dadurch bleiben alte Checkpoints architektonisch korrekt.
- CLI und GUI haben `--feed-forward-variant` bzw. `Feed-Forward Variante`.
  Beim Resume wird der Wert aus dem Checkpoint verwendet und ein abweichender
  GUI-/CLI-Wert nur geloggt, nicht heimlich angewendet.
- Trainingsstarts loggen jetzt zusaetzlich:

```text
FeedForward: contract=ok modules=... variant=swiglu gated=... gelu_legacy=... hidden=... gate=silu gated_hidden_scale=0.666667
```

Auswirkung in GUI/Modell:

- Im Training-Tab steht die FFN-Variante bei Batch/Kontext/Architektur.
- Fuer MoE betrifft die Einstellung sowohl dense FFN-Layer als auch routed und
  shared Experts.
- Im Log sieht man sofort, ob ein neuer gated FFN oder ein alter GELU-Pfad
  aktiv ist.

Grenzen:

- Aus der lokalen Abstract-Seite wurde kein vollstaendiger Tabellenvergleich
  der GLU-Varianten entnommen. Wenn spaeter der Volltext/PDF lokal liegt,
  koennen Default, Hidden-Rundung und Vergleichsdoku weiter praezisiert werden.
- Diese Aenderung macht Aion nicht automatisch groesser oder multimodal; sie
  verbessert die FFN-Basis fuer neue Transformer-/MoE-Modelle.

Verifikation:

```text
pytest tests\test_model_shapes.py tests\test_config.py tests\test_checkpoint.py: 35 passed
pytest: 210 passed
ruff check .: passed
mypy src: passed (29 source files)
Offscreen-GUI-Import: gui import ok
Trainings-Smoke CPU mit 1 Step: FeedForward: contract=ok modules=12 variant=swiglu gated=12 gelu_legacy=0 hidden=170 gate=silu gated_hidden_scale=0.666667
PDF-Katalogabgleich: pdfs=55 missing=0, ai47 liegt nur als arXiv-Abstract-Seite vor
```

Naechste Quelle:

- `ai48` minGPT GitHub.

## ai48 - minGPT GitHub

Quelle:

- Lokal: `..\_research\downloaded_sources\ai_python\ai48_minGPT_GitHub.html`
- Original: https://github.com/karpathy/minGPT
- Stand: gelesen am 2026-06-27.

Quellenstatus:

- Die lokale Datei ist eine GitHub-HTML-Seite der minGPT-README.
- Belegt sind die README-Aussagen zu Ziel, Aufbau und Nutzung von minGPT:
  kleine, saubere, interpretierbare PyTorch-GPT-Implementierung; Trennung in
  Modell, BPE-Tokenizer und Trainer; GPT als Token-Sequenz rein,
  naechste-Token-Verteilung raus; praktische Komplexitaet entsteht besonders
  durch effizientes Batching ueber Beispiele und Sequenzlaenge.
- Die README verweist ausserdem auf GPT-3-Notizen: gleicher GPT-2-naher
  Modellstil, Pre-Norm, reversible Tokenisierung und ein graduelles Erhoehen
  der Batchgroesse von kleinen Token-Batches auf volle Groesse.

Gezogene Erkenntnisse:

- Aion sollte beim Training sichtbar zwischen Micro-Batches,
  effektiver Batchgroesse und Optimizer-Updates unterscheiden.
- Effizientes Batching ist kein GUI-Nebenthema, sondern ein Kernhebel fuer
  RAM-/VRAM-sparendes Training.
- Eine direkte Erhoehung der echten Batch Size waehrend des Laufs waere auf
  Consumer-Hardware riskant, weil sie den Speicherbedarf sprunghaft aendert.
- Gradient Accumulation ist fuer Aion der robustere lokale Mechanismus: gleiche
  Micro-Batch-Groesse, aber schrittweise groessere effektive Batches.

Umsetzung:

- `TrainConfig.gradient_accumulation_warmup_steps` ist neu.
- `aion.training_plan` kennt jetzt
  `gradient_accumulation_steps_for_update(...)` und
  `estimate_optimizer_steps_for_micro_steps(...)`. Der Tokenplan schaetzt
  Optimizer-Updates jetzt auch bei einer Accumulation-Rampe.
- Der Trainingsloop waehlt den aktiven Accumulation-Wert pro
  Optimizer-Fenster. Innerhalb eines Fensters bleibt die Loss-Skalierung stabil;
  erst nach dem Optimizer-Step wird fuer das naechste Fenster neu geplant.
- Bei Resume wird aus den bisherigen Micro-Steps abgeschaetzt, wie viele
  Optimizer-Updates bereits erfolgt sind. Ist die Rampe rechnerisch schon
  vorbei, startet der fortgesetzte Lauf direkt mit der Ziel-Accumulation.
- CLI: `--gradient-accumulation-warmup-steps`.
- GUI: Feld `Gradient Accumulation Warmup` neben
  `Gradient Accumulation Steps`, mit Hovertext zur Batch-Rampe.
- Trainingsmetriken enthalten `gradient_accumulation_steps_active`,
  `gradient_accumulation_micro_step` und `optimizer_update_step`.
- Trainingslogs zeigen `grad_accum=<aktiv>/<ziel>`.

Was bewusst nicht umgesetzt wurde:

- Keine Kopie der minGPT-Dateistruktur. Aion hat bereits getrennte Module fuer
  Modell, Tokenizer, Trainer, GUI, OpenVINO und Datenquellen.
- Keine echte Batch-Size-Rampe, weil das RAM/VRAM-Spitzen erzeugen wuerde.
- Keine Ableitung neuer Modellgroessen aus README-Notizen zu GPT-1/2/3. Diese
  Werte sind historische Referenzen, keine passenden Defaults fuer Aions
  kleines lokales MoE-Setup.

Auswirkung in GUI/Modell:

- Im Training-Tab kann der Zielwert fuer Gradient Accumulation gesetzt werden.
  Optional kann er ueber mehrere Optimizer-Updates sanft anlaufen.
- Beim Start sieht man im Log Tokenplan, Ziel-Accumulation, Warmup und pro
  Log-Zeile den gerade aktiven Wert.
- Auf CPU, CUDA und Intel XPU bleibt die echte Micro-Batch-Groesse gleich; die
  Rampe wirkt ueber die Zahl der Micro-Batches pro Optimizer-Step.

Verifikation:

```text
pytest tests\test_train_resources.py tests\test_config.py: 44 passed
pytest: 212 passed
ruff check .: passed
mypy src: passed (29 source files)
Offscreen-GUI-Import: gui import ok
Trainings-Smoke CPU mit Accumulation-Rampe:
  Tokenplan: optimizer_steps~=3 grad_accum=3 grad_accum_warmup=3
  Log: grad_accum=1/3 -> 2/3 -> 3/3
  Artefakt bleibt liegen: .tmp\ai48_accum_ramp_smoke_final
```

Naechste Quelle:

- `ai49` nanoGPT GitHub.

## ai49 - nanoGPT GitHub

Quelle:

- Lokal: `..\_research\downloaded_sources\ai_python\ai49_nanoGPT_GitHub.html`
- Original: https://github.com/karpathy/nanoGPT
- Stand: gelesen am 2026-06-28.

Quellenstatus:

- Die lokale Datei ist eine GitHub-HTML-Seite der nanoGPT-README.
- Belegt sind die README-Aussagen zu Ziel und Nutzung von nanoGPT:
  einfacher, schneller GPT-Trainingscode, praktisches Finetuning,
  OpenWebText-/Shakespeare-Beispiele, Checkpoints im Output-Ordner und
  Sampling aus dem besten Modell nach Abschluss des Trainings.
- Die README enthaelt ausserdem praktische Kleinlauf-Hinweise fuer CPU:
  kleinere Kontextlaenge, kleinere Batch Size, kleineres Modell und weniger
  Eval-Iterationen statt unrealistische Hardwareannahmen.

Gezogene Erkenntnisse:

- Aion sollte `latest.pt` und den besten Validierungsstand trennen:
  `latest.pt` ist fuer Resume und kontrolliertes Pausieren wichtig, aber nicht
  automatisch der qualitativ beste Checkpoint.
- Ein "bester Checkpoint" ist nur ehrlich, wenn eine Validierungsdatei aktiv
  ist. Ohne Eval-Daten kann Aion keinen externen Qualitaetsvergleich ableiten.
- Das passt zu Aions bestehender Trainer-artiger Metriklinie: Eval-Loss,
  Perplexity, Metrikdateien und Evaluation-Reports sollen nicht nur geloggt,
  sondern in wiederverwendbare Artefakte uebersetzt werden.

Umsetzung:

- `best_checkpoint_path(...)` erzeugt den festen Checkpointnamen `best.pt` im
  jeweiligen Checkpoint-Ordner.
- Der Trainingsloop vergleicht bei jedem Eval-Lauf den neuen `eval_loss` mit
  `best_eval_loss`.
- Bei Verbesserung schreibt Aion sofort `best.pt`, `best.safetensors` und
  `best.json`. `latest.pt` bleibt unveraendert der Checkpoint fuer Pause,
  Stop, Resume und den letzten Trainingszustand.
- Beim Weitertrainieren liest Aion einen vorhandenen `best.pt`-Sidecar oder
  die bisherigen Trainer-Ergebnisse. Ein schlechterer erster Eval-Lauf nach
  Resume ueberschreibt den alten Best-Checkpoint dadurch nicht.
- Trainingslogs melden:

```text
Best-Checkpoint gespeichert: ...\best.pt step=<n> eval_loss=<wert>
... eval_loss=<wert> eval_ppl=<wert> best=ja
```

- `trainer_metrics.jsonl` und `train_results.json` enthalten bei Validierung
  `best_eval_loss`, `best_eval_step`, `eval_improved` und `best_checkpoint`.
- GUI-Hovertexte bei `Validierungsdatei` und `Eval alle n Steps` erklaeren,
  dass ein besserer Eval-Loss `best.pt`/`best.safetensors` schreibt.
- README, `BEFEHLE.md` und `TRAINING_STEUERUNG_UND_LIMITS.md` unterscheiden
  jetzt zwischen Resume-Checkpoint und bestem Eval-Checkpoint.

Was bewusst nicht umgesetzt wurde:

- Keine Uebernahme der nanoGPT-Dateistruktur. Aion hat bereits getrennte
  Module fuer GUI, CLI, Training, Checkpoints, Evaluation und Hardwarepfade.
- Keine automatische Nutzung von `best.pt` fuer Resume. Ein bester Eval-Stand
  kann aelter als der letzte Optimizer-State sein; Resume soll deshalb weiter
  vom kontrollierten `latest.pt` ausgehen.
- Keine neue torch.compile-/FSDP-/Distributed-Implementierung aus den
  nanoGPT-TODOs. Diese Punkte bleiben spaetere, groessere Quellenzyklen.

Auswirkung in GUI/Modell:

- Wer im Training-Tab eine Validierungsdatei setzt, bekommt automatisch einen
  besten Eval-Checkpoint im Modellordner.
- In der Benutzung kann spaeter bewusst `best.pt` gewaehlt werden, wenn der
  beste validierte Stand statt des letzten Trainingsstands gepromptet werden
  soll.
- Modelle ohne Validierungsdatei behalten das bisherige Verhalten und schreiben
  keinen scheinbaren Best-Checkpoint.

Verifikation:

```text
pytest tests\test_train_resources.py::test_train_writes_best_checkpoint_when_eval_improves tests\test_train_resources.py::test_train_preserves_existing_better_best_checkpoint: 2 passed
pytest tests\test_train_resources.py tests\test_checkpoint.py tests\test_evaluation.py: 51 passed
ruff check .: passed
mypy src: passed (29 source files)
Offscreen-GUI-Import: gui import ok
pytest: 215 passed
Trainings-Smoke CPU mit Eval:
  Best-Checkpoint gespeichert: .tmp\ai49_best_checkpoint_smoke\checkpoints\best.pt step=1 eval_loss=10.0718
  Dateien vorhanden: best.pt, best.safetensors, best.json
  Artefakt bleibt liegen: .tmp\ai49_best_checkpoint_smoke
```

Naechste Quelle:

- `ai50` llm.c GitHub.

## ai50 - llm.c GitHub

Quelle:

- Lokal: `..\_research\downloaded_sources\ai_python\ai50_llm.c_GitHub.html`
- Original: https://github.com/karpathy/llm.c
- Stand: gelesen am 2026-06-28.

Quellenstatus:

- Die lokale Datei ist eine GitHub-HTML-Seite der llm.c-README.
- Belegt sind die README-Aussagen zu Ziel und Aufbau: LLM-Training in
  einfachem C/CUDA, mit kleinem CPU-fp32-Referenzpfad, CUDA-Pfaden und
  paralleler PyTorch-Referenz.
- Die Quick-Start-Ausgabe zeigt fuer kleine Laeufe Modellkonfiguration,
  Trainings- und Validierungs-Batches, `val loss`, pro Step `train loss` und
  eine direkte Zeitmessung in Millisekunden.
- Die README beschreibt ausserdem Token-Dateien mit Header und uint16-Stream
  sowie Tests, die Logits, Loss und mehrere Adam-Updates gegen eine
  PyTorch-Referenz vergleichen.

Gezogene Erkenntnisse:

- Aion braucht fuer Performance-Arbeit eine billige Standardmessung im normalen
  Trainingslog. Ein optionaler Profiler ist gut fuer Tiefenanalyse, aber zu
  schwer fuer jeden kurzen CPU/XPU/CUDA-Vergleich.
- Die wichtigste Messgroesse aus dieser Quelle ist nicht ein neuer Kernel,
  sondern ein reproduzierbarer Schrittvertrag: Wie lange dauert ein echter
  Trainingsstep, und wie viele Tokens pro Sekunde schafft die aktuelle
  Einstellung?
- Die Quellenphilosophie passt zu Aion: Lesbarkeit und ein klarer Referenzpfad
  bleiben wichtiger als grosse, schwer wartbare Kernel-Umbauten ohne direkte
  Messbasis.

Umsetzung:

- `tokens_per_second(...)` berechnet eine robuste Tokenrate und behandelt
  extrem kurze oder nicht-finite Zeitwerte explizit.
- `format_step_timing(...)` formatiert die normale Logausgabe als
  `step_ms=<wert> tok_s=<wert>`.
- Der Trainingsloop misst pro Step `train_step_seconds` und
  `train_tokens_per_second` direkt nach dem Loss/Backward/Optimizer-Pfad.
- Jede Logzeile enthaelt jetzt zusaetzlich zur Loss-/LR-/RAM-Zeile die
  Stepdauer und Tokens pro Sekunde.
- `trainer_metrics.jsonl` und der bestehende TensorBoard-Pfad erhalten die
  Rohwerte `train_step_seconds` und `train_tokens_per_second`, sodass
  spaetere Sweeps ueber Batch, Kontext, Device, Offload und Limits auswertbar
  sind.
- README, `BEFEHLE.md` und `TRAINING_STEUERUNG_UND_LIMITS.md` dokumentieren
  die neuen Metriken.

Was bewusst nicht umgesetzt wurde:

- Kein C/CUDA-Neuschreiben des Aion-Trainingspfads. Das waere ein eigenes
  Architekturprojekt und nicht die naechste kleine, quellenbasierte
  Verbesserung.
- Keine manuelle cuBLAS-/cuDNN-Kernel-Auswahl. Aion bleibt in diesem Zyklus bei
  PyTorch/OpenVINO-Backends und misst erst sauber, wo Engpaesse liegen.
- Kein neues binaeres Token-Cache-Format. Die llm.c-bin-Dateien sind wichtig,
  aber Aion hat gerade den Tokenizer- und Datenpfad umgebaut; ein Cache-Format
  braucht eine eigene Quellenrunde mit Migration und Validierung.
- Kein Distributed-/MPI-/NCCL-Pfad. Aion ist in diesem Stand weiterhin
  Single-Process mit Device-/Offload-Auswahl.

Auswirkung in GUI/Modell:

- Es gibt keinen neuen Pflichtschalter in der GUI.
- Trainingslogs zeigen jetzt sofort, ob eine Einstellung schneller oder
  langsamer laeuft.
- Die Werte helfen besonders bei CPU/XPU/CUDA-Vergleichen, RAM-/VRAM-Limits,
  Offload-Layern, Batch Size, Kontextlaenge und Gradient Accumulation.
- Das Modell selbst bleibt unveraendert; verbessert wurde die Messbarkeit des
  Trainingssystems.

Verifikation:

```text
pytest tests\test_train_resources.py::test_step_timing_reports_tokens_per_second tests\test_train_resources.py::test_tokens_per_second_rejects_negative_tokens: 2 passed
pytest tests\test_train_resources.py tests\test_evaluation.py tests\test_tensorboard_logging.py: 53 passed
ruff check .: passed
mypy src: passed (29 source files)
Offscreen-GUI-Import: gui import ok
pytest: 217 passed
Trainings-Smoke CPU:
  Log: step_ms=388.1 tok_s=82.5
  trainer_metrics.jsonl: train_step_seconds=0.38806676864624023 train_tokens_per_second=82.46003673963395
  Artefakt bleibt liegen: .tmp\ai50_step_timing_smoke
```

Naechste Quelle:

- `ai51` Build a Large Language Model From Scratch GitHub.

## ai51 - Build a Large Language Model From Scratch GitHub

Quelle:

- Lokal: `..\_research\downloaded_sources\ai_python\ai51_Build_a_Large_Language_Model_From_Scratch_GitHub.html`
- Original: https://github.com/rasbt/LLMs-from-scratch
- Stand: gelesen am 2026-07-01.

Quellenstatus:

- Die lokale Datei ist eine GitHub-HTML-Seite der README des offiziellen
  Code-Repositories zum Buch `Build a Large Language Model (From Scratch)`.
- Die README beschreibt Code fuer Entwicklung, Pretraining und Finetuning eines
  GPT-aehnlichen LLMs und nennt ausdruecklich eine schrittweise Umsetzung von
  innen heraus.
- Die Inhaltsuebersicht gliedert den Weg in Textdaten, Attention, GPT-Modell,
  Pretraining, Classification-Finetuning und Instruction-Finetuning.
- Das Bonusmaterial nennt weitere Bausteine: DPO, Instruction-Dataset-Erzeugung
  und -Verbesserung, Evaluation mit externen Modellen, Project-Gutenberg-
  Pretraining, Hyperparameter-Tuning, UI, Tokenizer-Erweiterung, Speed-Tipps,
  Memory-efficient Weight Loading, MoE-Architekturen und Qwen-/Llama-/Gemma-
  Drop-in-Varianten.

Gezogene Erkenntnisse:

- Aion sollte Trainingslaeufe nicht nur als rohe Metriktabellen behandeln,
  sondern als Stationen in einem LLM-Lifecycle: Pretraining, Classification-
  Finetuning, Instruction-Finetuning, Preference-/RL-Finetuning oder spaetere
  Reasoning-Evaluation.
- Diese Stufe gehoert in reproduzierbare Evaluation-Reports und in die
  Model-Card-nahe JSON-Struktur, weil Loss/Perplexity ohne Kontext schnell
  missverstanden werden koennen.
- Fuer diese Iteration ist eine kleine Report-Erweiterung sinnvoller als ein
  grosser Architekturimport aus dem Repo. Aion hat bereits eigene Module fuer
  Tokenizer, Attention, MoE, LoRA, GRPO, GUI und Evaluation; der naechste
  robuste Schritt ist bessere Einordnung der vorhandenen Ergebnisse.

Umsetzung:

- `EvaluationReport` enthaelt jetzt `training_stage`.
- `infer_training_stage(task)` leitet aus Task-Namen grobe Stufen ab:
  `pretraining`, `classification-finetuning`, `instruction-finetuning`,
  `preference-or-rl-finetuning`, `reasoning-evaluation` oder `custom`.
- `resolve_training_stage(...)` validiert explizite Stufen und akzeptiert
  Unterstriche als bequeme Eingabeform.
- `build_evaluation_report(...)` nimmt optional `training_stage` entgegen; ohne
  Wert wird die Stufe aus `task` abgeleitet.
- `aion eval-report` hat den neuen Schalter `--training-stage`.
- JSON-Report, Markdown-Report und `model_card` enthalten die Trainingsstufe.
- Automatische Trainingsreports fuer den bestehenden Task `language-modeling`
  werden dadurch als `pretraining` gekennzeichnet.
- README und `BEFEHLE.md` dokumentieren die neue Report-Metadatenzeile.

Was bewusst nicht umgesetzt wurde:

- Kein Import der LLMs-from-scratch-Beispielmodelle als parallele Architektur.
  Aion bleibt bei seiner eigenen GPT/MoE-Implementierung und nutzt Quellen
  schrittweise als Verbesserungsbasis.
- Kein neues Classification- oder Instruction-Finetuning-Trainingsziel in
  diesem Schritt. Die Stufe wird vorbereitet und dokumentiert; echte Loss- und
  Dataset-Vertraege dafuer brauchen eigene Quellenzyklen.
- Keine automatische externe LLM-Judge-Evaluation. Das bleibt spaeteren
  Evaluationsquellen vorbehalten und muss datenschutz-/kostenbewusst
  umgesetzt werden.
- Keine sofortige Qwen-/Llama-/Gemma-Drop-in-Kompatibilitaet. Das waere ein
  groesserer Modellkompatibilitaetsplan.

Auswirkung in GUI/Modell:

- Das Modellverhalten bleibt unveraendert.
- Trainingsreports sind jetzt klarer einordenbar: ein normaler Sprachmodelllauf
  ist `pretraining`, ein spaeterer Instruction-Lauf kann als
  `instruction-finetuning` ausgewiesen werden.
- In der CLI kann die Stufe fuer alte Checkpoint-Ordner nachtraeglich gesetzt
  werden:

```powershell
aion eval-report --checkpoint-dir models\test\checkpoints --task instruction-sft --training-stage instruction-finetuning
```

- In Markdown-Reports steht zusaetzlich:

```text
- Training Stage: `pretraining`
```

Verifikation:

```text
pytest tests\test_evaluation.py: 6 passed
ruff check .: passed
mypy src: passed (29 source files)
Offscreen-GUI-Import: gui import ok
pytest: 219 passed
Smoke eval-report:
  aion eval-report --task instruction-sft --training-stage instruction-finetuning
  CLI: Trainingsstufe: instruction-finetuning
  report.json: training_stage=instruction-finetuning
  report.md: - Training Stage: `instruction-finetuning`
  Artefakt bleibt liegen: .tmp\ai51_eval_stage_smoke
```

Naechste Quelle:

- `ai52` LitGPT GitHub.

## ai52 - LitGPT GitHub

Quelle:

- Lokal: `..\_research\downloaded_sources\ai_python\ai52_LitGPT_GitHub.html`
- Original: https://github.com/Lightning-AI/litgpt
- Stand: gelesen am 2026-07-01.

Quellenstatus:

- Die lokale Datei ist eine GitHub-HTML-Seite der LitGPT-README.
- Die README beschreibt LitGPT als Sammlung von 20+ high-performance LLMs mit
  Recipes fuer Pretraining, Finetuning und Deployment.
- Als Funktionsumfang werden unter anderem Flash Attention, FSDP, LoRA, QLoRA
  und Adapter genannt.
- Der CLI-Workflow trennt Aktionen klar: `serve`, `finetune`, `pretrain`,
  `chat` und `evaluate`.
- Die Quelle dokumentiert Finetuning auf eigenen Daten, Continued Pretraining,
  Deployment eines trainierten Modells, Chat/Inference und Evaluation mit
  Tasks wie `truthfulqa_mc2,mmlu`.
- Besonders relevant fuer Aion ist der Abschnitt `Training recipes`: LitGPT
  nutzt validierte YAML-Konfigurationen aus einem Config-Hub, die auf
  Parametern basieren, die unter verschiedenen Trainingsbedingungen gut
  funktionieren.

Gezogene Erkenntnisse:

- Reproduzierbarkeit ist nicht nur eine Frage von Checkpoints. Ein guter
  Trainingslauf braucht einen lesbaren Recipe-/Config-Snapshot, der spaeter
  erklaert, mit welchem Workflow und welchen effektiven Parametern er erzeugt
  wurde.
- LitGPT trennt Workflow-Namen von Modellnamen. Fuer Aion heisst das: Ein
  Resume-Lauf, Continued Pretraining oder LoRA-Finetuning soll im Artefakt
  ausdruecklich sichtbar sein, statt nur aus einzelnen CLI-Flags erraten zu
  werden.
- Ein kleiner, automatisch geschriebener JSON-Snapshot passt besser in Aions
  aktuellen Checkpoint-Vertrag als ein sofortiger Import eines ganzen YAML-
  Config-Hubs.
- Aion hat bereits eigene LoRA-, Checkpoint-, Evaluation-, Serving- und
  Prompting-Pfade. Der naechste robuste Schritt ist deshalb eine bessere
  Reproduzierbarkeit der vorhandenen Trainingslaeufe.

Umsetzung:

- `training_recipe_path(...)` liefert den stabilen Pfad
  `training_recipe.json` im Checkpoint-Ordner.
- `infer_training_workflow(...)` klassifiziert Trainingslaeufe in
  `pretraining`, `continued-pretraining` und `lora-finetuning`.
- `build_training_recipe(...)` erstellt einen kompakten Snapshot aus der
  effektiven `TrainConfig`, dem Workflow und abgeleiteten Werten.
- `infer_recipe_training_stage(...)` ist konservativ: Pretraining und
  Continued Pretraining werden als `pretraining` eingeordnet; LoRA-Finetuning
  bleibt ohne separaten Task-/Datensatzvertrag auf der groben Stufe `custom`.
- `save_training_recipe(...)` schreibt den Snapshot mit sortierten JSON-Keys
  und ASCII-sicherer Ausgabe.
- `train(...)` schreibt das Rezept nach Resume-/Tokenizer-/Config-Aufloesung
  und vor dem eigentlichen Dataset-Lauf, damit auch fehlgeschlagene Starts
  ihren reproduzierbaren Parameterzustand hinterlassen.
- Der Trainingsstart loggt den Pfad als `Trainings-Rezept: ...`.
- README und `BEFEHLE.md` dokumentieren das neue Checkpoint-Artefakt.
- Tests pruefen stabilen Pfad, Workflow-Klassifikation und Inhalt des
  geschriebenen JSON-Snapshots.

Was bewusst nicht umgesetzt wurde:

- Kein Import von LitGPT als zweites Trainingsframework. Aion bleibt bei seinem
  eigenen PyTorch-Modell, Sparse-MoE, Tokenizer-, GUI- und Checkpoint-Vertrag.
- Kein YAML-Config-Hub in diesem Schritt. Dafuer braucht Aion spaeter eine
  eigene Schema-/Migrationsrunde, damit GUI, CLI und Docs nicht auseinander
  laufen.
- Kein FSDP- oder Distributed-Training. Fruehere Quellen haben festgelegt, dass
  rank-sichere Checkpoints, Sampler und Logs zuerst sauber gebaut werden
  muessen.
- Keine QLoRA-/4-bit-Training-Behauptung. Aion hat LoRA und optionalen
  8-bit-Optimizer; echte QLoRA braucht einen eigenen Quantisierungsvertrag.
- Keine neuen externen Benchmark-Aufgaben aus LitGPT. Die naechste Quelle
  `ai53` behandelt genau Evaluation-Harnesses und ist dafuer der bessere Ort.

Auswirkung in GUI/Modell:

- Es gibt keinen neuen Pflichtschalter in der GUI.
- Jeder GUI- oder CLI-Trainingslauf erzeugt im Checkpoint-Ordner
  `training_recipe.json`.
- Das Modellverhalten bleibt unveraendert; verbessert wurde die
  Nachvollziehbarkeit, warum ein Run genau diese Parameter, diesen Workflow und
  diesen Daten-Stride hatte.
- Bei spaeteren Vergleichen koennen Logs, `trainer_metrics.jsonl`,
  `evaluation_report.json` und `training_recipe.json` gemeinsam gelesen
  werden.

Verifikation:

```text
pytest tests\test_train_resources.py::test_training_recipe_path_is_stable tests\test_train_resources.py::test_training_recipe_captures_effective_config tests\test_train_resources.py::test_infer_training_workflow_distinguishes_resume_modes tests\test_train_resources.py::test_infer_recipe_training_stage_is_conservative: 4 passed
ruff check .: passed
mypy src: passed (29 source files)
Offscreen-GUI-Import: gui import ok
pytest: 223 passed
Trainings-Smoke CPU:
  Log: Trainings-Rezept: .tmp\ai52_training_recipe_smoke\checkpoints\training_recipe.json
  training_recipe.json: format=aion-training-recipe
  training_recipe.json: workflow=pretraining
  training_recipe.json: training_stage=pretraining
  training_recipe.json: data_stride_effective=1
  Artefakt bleibt liegen: .tmp\ai52_training_recipe_smoke
```

Naechste Quelle:

- `ai53` EleutherAI lm-evaluation-harness.

## ai53 - EleutherAI lm-evaluation-harness

Quelle:

- Lokal: `..\_research\downloaded_sources\ai_python\ai53_EleutherAI_lm-evaluation-harness.html`
- Original: https://github.com/EleutherAI/lm-evaluation-harness
- Stand: gelesen am 2026-07-01.

Quellenstatus:

- Die lokale Datei ist eine GitHub-HTML-Seite der README des
  `lm-evaluation-harness`.
- Die README beschreibt das Projekt als Framework fuer Few-Shot-Evaluation von
  Sprachmodellen.
- Die Uebersicht nennt ueber 60 akademische Standard-Benchmarks mit vielen
  Subtasks und Varianten, oeffentliche Prompts fuer Reproduzierbarkeit und
  Vergleichbarkeit, Custom-Prompts und Custom-Metriken.
- Die Nutzung trennt Modellbackend, Tasks, Device und Batch Size. Beispiele
  zeigen unter anderem `--tasks`, `--num_fewshot`, `--limit`,
  `--check_integrity`, `--output_path`, `--log_samples`, `--use_cache` und
  `--cache_requests`.
- Die Quelle erwaehnt Wildcards in Task-Namen, z.B. fuer Lambada-Varianten.
- Fuer neue Tasks empfiehlt die Quelle, etablierte Evaluationsprozeduren zu
  nutzen, wenn es verbreiteten Konsens gibt.
- Die README nennt weitere Backend-/Skalierungspfade wie HF, vLLM, OpenVINO,
  SGLang, APIs, lokale Completion-Server und LoRA/PEFT-Auswertung. Das ist fuer
  Aion als Roadmap relevant, aber kein Grund fuer einen sofort behaupteten
  Vollimport.

Gezogene Erkenntnisse:

- Evaluation ist ein eigener Vertrag: Task-Auswahl, Few-Shot-Anzahl, Limit,
  Datenintegritaet, Cache, Output-Pfad und Sample-Logging muessen reproduzierbar
  dokumentiert werden.
- Ein Benchmark-Report ohne Taskliste und Few-Shot-Kontext ist wissenschaftlich
  schwach, selbst wenn Loss/Perplexity korrekt sind.
- `--limit 10` aus der Quelle passt zu Aions bisherigen Smoke- und
  Ressourcenprinzipien: erst kleine Plausibilitaetslaeufe, dann grosse
  Benchmarks.
- Sample-Logging ist wichtig, weil generative Benchmarks nicht nur eine Zahl
  liefern sollten. Man muss spaeter sehen koennen, was das Modell geantwortet
  hat und ob Antwort-Extraktion/Scoring sinnvoll waren.
- Cache-/Resume-Informationen gehoeren in den Report, damit ein abgebrochener
  Evaluationslauf nicht als anderer Lauf missverstanden wird.

Umsetzung:

- `BenchmarkConfig` beschreibt einen optionalen Benchmark-Plan im
  Evaluation-Report.
- `parse_benchmark_tasks(...)` akzeptiert mehrfach angegebene oder
  kommagetrennte Tasks, erhaelt Wildcards und entfernt Duplikate stabil.
- `build_benchmark_config(...)` validiert:
  - Benchmark-Optionen brauchen mindestens einen Task.
  - `--num-fewshot` darf nicht negativ sein.
  - `--limit` muss mindestens 1 sein.
  - `--sample-log` braucht ausdruecklich `--log-samples`.
- `EvaluationReport.to_dict()` schreibt den Benchmark-Plan in den Report und in
  den Model-Card-nahen Block.
- `render_evaluation_markdown(...)` bekommt einen Abschnitt `Benchmark-Plan`
  mit Tasks, Few-Shot, Limit, Sample-Logging, Sample-Log, Cache und
  Integritaetscheck.
- `aion eval-report` hat neue Optionen:
  `--benchmark-task`, `--num-fewshot`, `--limit`, `--log-samples`,
  `--sample-log`, `--cache-dir`, `--check-integrity`.
- README und `BEFEHLE.md` dokumentieren den neuen Report-Vertrag.

Was bewusst nicht umgesetzt wurde:

- Kein vollstaendiger `lm_eval`-Runner in Aion. Fuer echte Benchmarks braucht
  Aion spaeter entweder eine Adapter-Schicht zum externen Harness oder eigene
  Task-Implementierungen mit klarer Prompt-/Scoring-Definition.
- Keine automatische Installation von `lm_eval`. Die aktuelle lokale Runtime
  bleibt schlank; die Quelle selbst trennt inzwischen Base-Paket und Backends.
- Kein Multimodal-Benchmarkpfad in diesem Schritt. Die Quelle nennt
  Multimodalitaet als Prototyp/weiteres Projektfeld; Aion hat dafuer noch
  keinen stabilen Modell-/Tokenizer-/Datenvertrag.
- Keine neue GUI-Oberflaeche. Der aktuelle Schritt betrifft den
  reproduzierbaren Report; GUI-Felder fuer Benchmarks koennen spaeter auf
  denselben CLI-/Report-Vertrag aufsetzen.

Auswirkung in GUI/Modell:

- Das Modellverhalten bleibt unveraendert.
- Die GUI selbst bekommt keinen neuen Button, aber Berichte aus CLI oder
  spaeterer GUI koennen denselben Benchmark-Plan tragen.
- In JSON/Markdown ist klar sichtbar, ob ein Report nur Trainingsmetriken
  zusammenfasst oder auch einen geplanten/ausgefuehrten Benchmark-Vertrag wie
  `hellaswag`, `mmlu_abstract_algebra`, Few-Shot 5 und Limit 10 dokumentiert.

Verifikation:

```text
pytest tests\test_evaluation.py: 10 passed
ruff check .: passed
mypy src: passed (29 source files)
Offscreen-GUI-Import: gui import ok
pytest: 227 passed
Smoke eval-report Benchmark-Plan:
  aion eval-report --task hellaswag --benchmark-task hellaswag,mmlu_abstract_algebra --num-fewshot 5 --limit 10 --log-samples --sample-log .tmp\ai53_eval_plan_smoke\samples.jsonl --cache-dir .tmp\ai53_eval_plan_smoke\cache --check-integrity
  CLI: Trainingsstufe: custom
  report.json: benchmark.tasks=[hellaswag, mmlu_abstract_algebra]
  report.json: num_fewshot=5 limit=10 log_samples=true check_integrity=true
  report.md: ## Benchmark-Plan
  Artefakt bleibt liegen: .tmp\ai53_eval_plan_smoke
```

Naechste Quelle:

- `ai54` The Illustrated Transformer.

## ai54 - The Illustrated Transformer

Quelle:

- Lokal: `..\_research\downloaded_sources\ai_python\ai54_The_Illustrated_Transformer.html`
- Original: https://jalammar.github.io/illustrated-transformer/
- Stand: gelesen am 2026-07-01.

Quellenstatus:

- Die lokale Datei enthaelt den vollstaendigen Blogpost.
- Der Text erklaert Self-Attention zuerst intuitiv und dann als Matrixrechnung.
- Fuer die aktuelle Codeverfeinerung wurden nur die direkt belegten
  Architekturmechaniken uebernommen, nicht visuelle Beispiele oder externe
  Notebook-Funktionen.

Gezogene Erkenntnisse:

- Self-Attention erzeugt pro Token Query-, Key- und Value-Projektionen aus der
  Eingaberepraesentation.
- Attention-Scores entstehen durch Query-Key-Dotproducts.
- Die Scores werden durch die Wurzel der Key-Dimension geteilt, damit die
  Gradienten stabiler bleiben.
- Softmax normalisiert die Scores zu positiven Gewichten, die zusammen 1
  ergeben.
- Das Attention-Ergebnis ist die Summe der Value-Vektoren, gewichtet mit diesen
  Softmax-Scores.
- Multi-Head Attention nutzt mehrere Q/K/V-Unterraeume und fuehrt sie danach
  wieder ueber eine Ausgabeprojektion zusammen.
- Positionsinformation und kausales Masking sind fuer Sequenzen wichtig; Aion
  hatte diese Pfade bereits ueber RoPE beziehungsweise `is_causal=True`.

Umsetzung:

- `AttentionKernelSummary` beschreibt jetzt nicht mehr nur den Backendpfad,
  sondern auch den mechanischen Scaled-Dot-Product-Attention-Vertrag:
  - `qkv_projection_ratios`
  - `score_scale_key_dims`
  - `score_scale_denominators`
  - `softmax_normalized_attention`
  - `value_weighted_sum`
  - `matches_scaled_dot_product_contract`
- `format_attention_kernel_summary(...)` schreibt die neuen Felder in die
  Trainingslog-Zeile:

```text
qkv_ratio=3 score_scale=1/sqrt(32) softmax=ja value_sum=ja
```

- Der bestehende PyTorch-SDPA-Pfad bleibt unveraendert. Die Quelle fuehrt hier
  also zu besserer Pruefbarkeit und Transparenz, nicht zu einem neuen manuellen
  Attention-Kernel.
- `tests/test_model_shapes.py` prueft den neuen Vertrag fuer ein kleines
  Transformer-Modell.
- `BEFEHLE.md` erklaert die neuen Logfelder.

Was bewusst nicht umgesetzt wurde:

- Keine Attention-Visualisierung in der GUI. Die Quelle ist stark visuell, aber
  Aion braucht zuerst robuste Modell- und Laufzeitvertraege.
- Kein manueller Attention-Fallback. Der fruehere Altpfad wurde bereits aus
  Speichergruenden entfernt; PyTorch-SDPA bleibt der bessere lokale Standard.
- Keine Encoder-Decoder-Cross-Attention, weil Aion aktuell ein kausales
  GPT-aehnliches Modell ist.
- Kein behaupteter 1-Million-Token-Support. Die Quelle erklaert klassische
  Transformer-Attention; Langkontext braucht zusaetzliche KV-/Sparse-/Window-
  Strategien.

Auswirkung in GUI/Modell:

- Das Modellverhalten bleibt gleich.
- Trainingslogs werden nuetzlicher: Wer ein Modell startet, sieht jetzt direkt,
  dass Aion Query/Key/Value als 3x-Projektion, skalierte Scores, Softmax und
  gewichtete Value-Summen nutzt.
- Die GUI profitiert indirekt ueber denselben Logtext im Status-/Logbereich.

Verifikation:

```text
pytest tests\test_model_shapes.py::test_attention_summary_tracks_sdpa_contract_without_persistent_mask: 1 passed
ruff check .: passed
mypy src: passed (29 source files)
Offscreen-GUI-Import: gui import ok
pytest: 227 passed
Smoke train CPU mit 1 Step:
  Attention: ... qkv_ratio=3 score_scale=1/sqrt(32) softmax=ja value_sum=ja ...
  Artefakt bleibt liegen: .tmp\ai54_attention_mechanics_smoke
```

Naechste Quelle:

- `ai55` The Annotated Transformer.

## ai55 - The Annotated Transformer

Quelle:

- Lokal: `..\_research\downloaded_sources\ai_python\ai55_The_Annotated_Transformer.html`
- Original: https://nlp.seas.harvard.edu/annotated-transformer/
- Stand: gelesen am 2026-07-01.

Quellenstatus:

- Die lokale Datei enthaelt das vollstaendige Annotated-Transformer-Notebook.
- Das Notebook ist eine kommentierte PyTorch-Implementierung des originalen
  Transformer-Papers mit Architektur, Masking, Training Loop, Optimizer,
  Scheduling und Inference-Beispielen.
- Fuer diesen Schritt wurde der Trainingsschedule-Teil ausgewaehlt, weil Aion
  bereits Attention-, RoPE-, LayerNorm- und Optimizer-Diagnosen hat, aber nur
  den bisherigen Cosine/Constant-LR-Pfad.

Gezogene Erkenntnisse:

- Der Transformer-Trainingsplan nutzt eine Lernrate
  `d_model^-0.5 * min(step^-0.5, step * warmup^-1.5)`.
- Dieser Plan steigt waehrend der Warmup-Phase linear an.
- Nach dem Warmup faellt die Lernrate proportional zur inversen Quadratwurzel
  der Schrittzahl.
- `warmup_steps=4000` wird im Notebook als Standardbeispiel genannt.
- Der Quellentext markiert diesen Optimizer-/Schedule-Teil als besonders
  wichtig fuer das Training.
- Aion sollte deshalb den Plan nicht nur dokumentieren, sondern als
  reproduzierbare Trainingsoption anbieten.

Umsetzung:

- `TrainConfig` hat jetzt `lr_schedule` mit den Werten `cosine` und
  `transformer`.
- `compute_learning_rate(...)` unterstuetzt:
  - `cosine`: bisheriger Aion-Pfad mit optionalem Warmup, optionalem
    `min_learning_rate` und Cosine Decay.
  - `transformer`: Annotated-Transformer/Noam-Plan mit `model_size^-0.5`,
    linearer Warmup-Phase und inverser Quadratwurzel danach.
- Fuer `lr_schedule=transformer` validiert Aion:
  - `lr_warmup_steps` muss groesser als 0 sein.
  - `model_size` muss gesetzt und positiv sein.
  - `min_learning_rate` ist nicht erlaubt, weil die Formel keinen festen
    Endwert kennt.
- CLI:
  - Neuer Schalter `--lr-schedule cosine|transformer`.
- GUI:
  - Neues Dropdown `LR Schedule` im Trainingsabschnitt fuer Batch, Kontext und
    Optimizer.
  - Hovertext erklaert Cosine und Transformer/Noam und weist auf Warmup hin.
- Trainingslog:

```text
LR-Schedule: transformer base_lr=1 warmup_steps=4000 model_size=256
```

- `training_recipe.json` enthaelt den Plan automatisch, weil er Teil von
  `TrainConfig` ist.
- `BEFEHLE.md` und README dokumentieren den neuen Pfad.

Was bewusst nicht umgesetzt wurde:

- Kein Default-Wechsel. `cosine` bleibt Standard, damit alte GUI-/CLI-Laeufe
  nicht ploetzlich eine andere Lernratenkurve bekommen.
- Kein harter Adam-Beta-/Epsilon-Zwang aus der Quelle. Aion nutzt weiter den
  bereits dokumentierten AdamW/AdamW8bit-Pfad; ein zusaetzlicher Optimizer-
  Hyperparameter-Schritt kann spaeter separat erfolgen.
- Kein Encoder-Decoder-Transformer-Umbau. Aion bleibt aktuell ein kausales
  Decoder-only-Sprachmodell.
- Keine dynamische Token-Batch-Gruppierung nach Satzlaenge. Aion trainiert auf
  Tokenfenstern aus Textkorpora; bucketing fuer variable Sequenzen gehoert in
  eine spaetere Datenpipeline.

Auswirkung in GUI/Modell:

- Das Modell selbst bleibt architektonisch unveraendert.
- Training kann jetzt wahlweise Aions bisherigen Cosine-/Constant-LR-Pfad oder
  den originalen Transformer/Noam-Plan nutzen.
- In der GUI ist die Wahl explizit und im Log nachvollziehbar.

Verifikation:

```text
pytest tests\test_train_resources.py::test_compute_learning_rate_warmup_and_cosine_decay ...: passed
pytest tests\test_train_resources.py::test_compute_learning_rate_transformer_inverse_sqrt_schedule: passed
pytest tests\test_train_resources.py::test_make_train_config_maps_runtime_options: passed
ruff check .: passed
mypy src: passed (29 source files)
Offscreen-GUI-Import: gui import ok
pytest: 229 passed
Smoke train CPU mit 1 Step:
  aion train ... --lr-schedule transformer --lr-warmup-steps 4 --learning-rate 1.0
  LR-Schedule: transformer base_lr=1 min_lr=- warmup_steps=4 model_size=256
  step=1 ... lr=7.81e-03 ...
  training_recipe.json: lr_schedule=transformer
  Artefakt bleibt liegen: .tmp\ai55_transformer_lr_smoke
```

Naechste Quelle:

- `ai56` Open R1 GitHub.

## ai56 - Open R1 GitHub

Quelle:

- Lokal: `..\_research\downloaded_sources\ai_python\ai56_Open_R1_GitHub.html`
- Original: https://github.com/huggingface/open-r1
- Stand: gelesen am 2026-07-02.

Quellenstatus:

- Die lokale Datei enthaelt die gerenderte GitHub-README von Hugging Face
  Open R1.
- Die README beschreibt eine offene DeepSeek-R1-Reproduktion mit SFT-
  Distillation, GRPO, vLLM-Rollouts, LightEval-Reasoning-Benchmarks,
  Slurm-/Cluster-Rezepten, Datenmischungen, Daten-Generierung und
  Decontamination.
- Fuer diesen Schritt wurde der Evaluationsabschnitt genutzt, weil Aion
  bereits `eval-report` mit Benchmark-Plan hat, aber noch keine
  Reasoning-spezifischen Samplingparameter dokumentiert.

Gezogene Erkenntnisse:

- Open R1 nutzt fuer Reasoning-Evaluation `lighteval` mit vLLM.
- Die dokumentierten Generierungsparameter fuer R1-nahe Evaluation sind
  `temperature=0.6`, `top_p=0.95` und sehr lange Antwortbudgets wie
  `max_new_tokens=32768`.
- Die Quelle nutzt Chat-Templates fuer die Benchmarks.
- Fuer reproduzierbare pass@1-Schaetzungen werden mehrere Antworten pro
  Prompt gesampelt; die README nennt:
  - AIME 2024: 64 Antworten pro Prompt.
  - MATH-500: 4 Antworten pro Prompt.
  - GPQA Diamond: 8 Antworten pro Prompt.
  - LiveCodeBench: 16 Antworten pro Prompt.
- Gerade kleine Benchmarks wie AIME24 haben hohe Varianz, wenn zu wenige
  Antworten pro Prompt gesampelt werden.
- Open R1 trennt klar Training/Rollouts/Evaluation. Aion sollte daher den
  Evaluationsvertrag dokumentieren, ohne einen externen LightEval/vLLM-Runner
  zu behaupten.

Umsetzung:

- `BenchmarkConfig` enthaelt jetzt zusaetzlich:
  - `responses_per_prompt`
  - `responses_per_prompt_by_task`
  - `generation_temperature`
  - `generation_top_p`
  - `generation_max_new_tokens`
  - `use_chat_template`
  - `parallelism`
- Neue Hilfsfunktionen in `aion.evaluation`:
  - `normalize_open_r1_benchmark_task(...)`
  - `open_r1_responses_for_task(...)`
  - `build_responses_per_prompt_by_task(...)`
- `--open-r1-reasoning-defaults` setzt fuer `eval-report`:
  - `temperature=0.6`
  - `top_p=0.95`
  - `max_new_tokens=32768`
  - Chat-Template-Nutzung
  - bekannte Antwortzahlen fuer AIME24, MATH-500, GPQA Diamond und
    LiveCodeBench.
- Manuelle CLI-Optionen:
  - `--responses-per-prompt`
  - `--benchmark-temperature`
  - `--benchmark-top-p`
  - `--benchmark-max-new-tokens`
  - `--benchmark-use-chat-template`
  - `--benchmark-parallelism single|data|tensor`
- `infer_training_stage(...)` erkennt jetzt auch `aime`, `gpqa`,
  `livecodebench`, `lcb` und `codegeneration` als
  `reasoning-evaluation`.
- JSON, Model-Card-Block und Markdown-Report zeigen die neuen Felder im
  Benchmark-Plan.
- `BEFEHLE.md` dokumentiert ein Open-R1-nahes `eval-report`-Beispiel.

Was bewusst nicht umgesetzt wurde:

- Kein echter LightEval/vLLM-Runner. Aion hat noch keinen stabilen externen
  Benchmark-Executor in der lokalen Runtime.
- Kein Open-R1-GRPO-Training. Die Quelle nutzt vLLM-Rollouts, Accelerate,
  Slurm, Sandbox-Code-Rewards und groessere Clusterpfade; Aions aktueller
  Stand bleibt bei reproduzierbaren Reports und vorhandener GRPO-Reward-
  Bewertung.
- Keine automatische Installation von vLLM, LightEval, Distilabel oder
  Cluster-Skripten.
- Keine Behauptung, dass Aions kleine lokale Checkpoints Open-R1-Metriken
  erreichen. Der neue Code dokumentiert den Plan, nicht das Resultat.

Auswirkung in GUI/Modell:

- Das Modellverhalten bleibt unveraendert.
- CLI-Reports koennen Reasoning-Benchmarks jetzt Open-R1-naeher planen.
- Die GUI profitiert indirekt ueber dieselben Reportdateien, bekommt aber in
  diesem Schritt keinen eigenen Benchmark-Runner.

Verifikation:

```text
pytest tests\test_evaluation.py: 11 passed
ruff check src\aion\evaluation.py src\aion\cli.py tests\test_evaluation.py: passed
```

Naechste Quelle:

- `ai57` NVIDIA Megatron Bridge DeepSeek V2.

## ai57 - NVIDIA Megatron Bridge DeepSeek V2

Quelle:

- Lokal: `..\_research\downloaded_sources\ai_python\ai57_NVIDIA_Megatron_Bridge_DeepSeek_V2.html`
- Original: https://docs.nvidia.com/nemo/megatron-bridge/nightly/models/llm/deepseek-v2.html
- Stand: gelesen am 2026-07-02.

Quellenstatus:

- Die lokale Datei enthaelt die NVIDIA-Megatron-Bridge-Dokumentation zu
  DeepSeek-V2 und DeepSeek-V2-Lite.
- Die Quelle ist eine Implementierungs-/Bridge-Dokumentation, keine
  vollstaendige wissenschaftliche Modellkarte. Deshalb wurden nur die dort
  konkret genannten Architektur- und Parallelisierungsdaten uebernommen.
- Fuer diesen Schritt war besonders der MoE-/Expert-Parallelism-Teil
  relevant, weil Aion bereits Sparse-MoE nutzt, aber noch keine statische
  Architektur- und EP-Statusanzeige hatte.

Gezogene Erkenntnisse:

- DeepSeek-V2 nutzt Sparse MoE und unterscheidet klar zwischen
  Gesamtparametern und pro Token aktivierten Parametern.
- DeepSeek-V2-Lite wird mit 16B Gesamtparametern und 2.4B aktivierten
  Parametern pro Token beschrieben.
- DeepSeek-V2 wird mit 236B Gesamtparametern und 21B aktivierten Parametern
  pro Token beschrieben.
- Die Quelle nennt Multi-Head Latent Attention als Mechanismus zur
  KV-Cache-Reduktion und DeepSeekMoE als sparsamen Trainings- und
  Inferenzpfad.
- Fuer professionelle Skalierung werden Expert Parallelism und Pipeline
  Parallelism geplant: Lite mit EP=8, V2 mit EP=32 und PP=4.
- RoPE, Pre-Norm/RMSNorm, selective recomputation und lange Kontexte bis 128K
  werden als wichtige Architektur-/Trainingsdetails genannt.
- Fuer Aion folgt daraus: Der lokale Single-Process-Pfad muss sichtbar von
  einem spaeteren Expert-Parallelism-Plan getrennt werden.

Umsetzung:

- `MoeArchitectureSummary` fasst die statische Sparse-MoE-Struktur vor dem
  ersten Routing-Log zusammen.
- `moe_architecture_summary(...)` berechnet:
  - Anzahl der MoE-Layer.
  - routed Experts pro MoE-Layer.
  - shared Experts pro MoE-Layer.
  - aktive routed Experts pro Token.
  - aktive routed Expert-Quote.
  - routed/shared Expert-Slots ueber alle MoE-Layer.
  - Expert-Parallelism-Groesse, Experts pro geplantem EP-Rank und ob die
    Aufteilung glatt aufgeht.
- `format_moe_architecture_summary(...)` erzeugt eine kompakte Logzeile
  `MoE-Architektur: ...`.
- Der Trainingsstart loggt diese Zeile direkt nach der Parameterzusammenfassung.
- Tests pruefen sowohl eine echte Sparse-MoE-Konfiguration als auch den
  dense-FFN-Fall.

Was bewusst nicht umgesetzt wurde:

- Kein echter Megatron-/NVIDIA-Expert-Parallelism ueber mehrere GPUs.
- Keine NCCL-/Distributed-Expert-Shards.
- Kein MLA-Umbau in diesem Schritt; Aion dokumentiert KV-Cache-Schaetzungen
  bereits separat, aber Multi-Head Latent Attention bleibt eine spaetere
  Architekturarbeit.
- Kein automatischer 128K- oder 1M-Kontext. Die Quelle bestaetigt lange
  Kontextziele, ersetzt aber keine eigene Speicher-/Attention-Architektur.

Auswirkung in GUI/Modell:

- Das Modellverhalten bleibt unveraendert.
- Trainingslogs zeigen klarer, wie viele MoE-Experten insgesamt vorhanden sind
  und wie viele pro Token aktiv werden.
- `ep_mode=single_process` bedeutet: Aion trainiert lokal in einem Prozess.
- `ep_mode=plan_only` ist nur eine interne Plan-/Validierungsdarstellung fuer
  spaetere Multi-GPU-Expert-Parallelism-Arbeit und behauptet keine echte
  Verteilung.

Verifikation:

```text
pytest tests\test_model_shapes.py::test_moe_architecture_summary_reports_static_expert_parallel_plan tests\test_model_shapes.py::test_moe_architecture_summary_reports_dense_ffn: 2 passed
ruff check src\aion\model.py src\aion\train.py tests\test_model_shapes.py: passed
ruff check .: passed
mypy src: passed (29 source files)
Offscreen-GUI-Import: gui import ok
pytest: 232 passed
Smoke train CPU mit 1 Step:
  MoE-Architektur: moe_layers=6 routed_per_layer=4 shared_per_layer=1 active_routed_per_token=2 active_routed_share=0.50 routed_slots=24 shared_slots=6 ep_mode=single_process ep_size=1 experts_per_ep_rank=4 ep_even_split=ja
  Artefakt bleibt liegen: .tmp\ai57_moe_architecture_smoke
```

Naechste Quelle:

- `ai58` PySide6 Qt for Python.

## ai58 - PySide6 Qt for Python

Quelle:

- Lokal: `..\_research\downloaded_sources\ai_python\ai58_PySide6_Qt_for_Python.html`
- Original: https://www.qt.io/qt-for-python
- Stand: gelesen am 2026-07-02.

Quellenstatus:

- Die lokale Datei ist eine Qt-Produkt-/Einstiegsseite fuer Qt for Python.
- Sie beschreibt keine Detail-API wie `QProcess` oder `QThread`, aber den
  grundsaetzlichen Rahmen: PySide6 stellt Qt6-APIs fuer Python-Anwendungen
  bereit, Qt liefert fertige Komponenten und Controls, und Python kann
  performante Qt/C++-Bausteine nutzen.
- Fuer diesen Schritt wurde daraus keine neue Fachlogik fuer das Modell
  abgeleitet, sondern eine GUI-Entscheidung: lange Prozessausgaben sollen
  Qt-freundlich ueber die Ereignisschleife in sichtbare Widgets gelangen.

Gezogene Erkenntnisse:

- PySide6 ist der offizielle Weg, Qt6-APIs in Python-Anwendungen zu nutzen.
- Qt for Python ist fuer plattformuebergreifende GUIs gedacht und stellt
  fertige UI-Komponenten/Controls bereit.
- Die Quelle betont, dass komplexere UI-Arbeit in Python moeglich bleibt,
  ohne Qt/C++ neu zu schreiben.
- Fuer Aion heisst das: Die GUI sollte vorhandene Qt-Bausteine wie Widgets,
  `QProcess` und `QTimer` nutzen, statt lange Arbeit oder viel Rendering direkt
  in einem engen Python-Pfad laufen zu lassen.

Umsetzung:

- Sichtbare Konsolenlogs in der GUI werden jetzt in `_pending_log_lines`
  gepuffert.
- Ein Single-Shot-`QTimer` mit kurzem Intervall flushes diese Zeilen gebuendelt
  nach `QTextEdit`.
- `ActivityLogger` bleibt unveraendert sofort aktiv: Jeder GUI-Konsoleneintrag
  wird weiterhin direkt in die rotierenden Logdateien geschrieben.
- Beim Schliessen der GUI wird der Puffer explizit geflusht, damit keine letzte
  sichtbare Statusmeldung verloren geht.
- Ein neuer Offscreen-GUI-Test prueft, dass sichtbare Logs gebuendelt werden
  und Activity-Log-Eintraege trotzdem vollstaendig erhalten bleiben.

Was bewusst nicht umgesetzt wurde:

- Kein Wechsel des GUI-Frameworks. Aion bleibt bei PySide6.
- Kein QThread-Umbau. Die bestehenden Langlaeufer starten bereits ueber
  `QProcess`; die naechsten detaillierteren Qt-Quellen koennen spaeter gezielt
  `QProcess`, `QThread`, Layouts und Widgets vertiefen.
- Kein Abschalten des vollstaendigen Activity-Logs. Sichtbare Ausgabe wird
  gebuendelt, Datei-Logging bleibt granular.

Auswirkung in GUI/Modell:

- Das Modellverhalten bleibt unveraendert.
- Training, Dataset-Download, Quellenaufbereitung und Prompting koennen weiter
  viele Zeilen loggen.
- Die Status-/Log-Ansicht rendert diese Zeilen in kleinen Batches, wodurch die
  GUI bei sehr geschaeftigen Ausgaben weniger ruckeln sollte.

Verifikation:

```text
ruff check src\aion\gui.py tests\test_gui_activity_log.py: passed
pytest tests\test_gui_activity_log.py: 2 passed
Offscreen-GUI-Import: gui import ok
ruff check .: passed
mypy src: passed (29 source files)
pytest: 233 passed
```

Naechste Quelle:

- `ai59` Dear PyGui Docs.

## ai59 - Dear PyGui Docs

Quelle:

- Lokal: `..\_research\downloaded_sources\ai_python\ai59_Dear_PyGui_Docs.html`
- Original: https://dearpygui.readthedocs.io/
- Stand: gelesen am 2026-07-02.

Quellenstatus:

- Die lokale Datei ist die Dear-PyGui-Dokumentations-Startseite.
- Sie beschreibt Dear PyGui als dynamisches, GPU-beschleunigtes,
  plattformuebergreifendes GUI-Toolkit fuer Python.
- Die Quelle nennt klassische GUI-Elemente, Layouts, dynamische Plots,
  Tabellen, Zeichnungen, Debugger und Resource-Viewer als Schwerpunkte.
- Fuer Aion wurde daraus keine Framework-Migration abgeleitet, sondern eine
  kleine GUI-Qualitaetsregel: Laufzeit-Zustaende sollen schnell sichtbar sein
  und nicht nur in langen Logs versteckt bleiben.

Gezogene Erkenntnisse:

- Interaktive ML-/Daten-GUIs profitieren von dynamischem Zustand direkt in der
  Oberflaeche.
- Plots, Tabellen und Resource-Viewer sind typische Werkzeuge fuer daten- und
  wissenschaftsnahe GUI-Anwendungen.
- Aions PySide6-Status-Tab kann von dieser Idee profitieren, ohne Dear PyGui
  als zusaetzliches Framework einzufuehren.
- Der wichtigste sofortige Zustand ist: Welche Langlaeufer sind gerade aktiv?

Umsetzung:

- Der Status-Tab enthaelt jetzt ein eigenes Label `Laufende Aufgaben`.
- `start_process(...)`, `process_finished(...)` und `process_error(...)`
  aktualisieren diesen Status.
- Die Anzeige nennt die aktuell laufenden Prozesslabels, z.B. `Training` oder
  `Prompting`.
- Jede Aktualisierung wird als `gui_process_status` im Activity-Log erfasst.
- Ein Offscreen-Test prueft, dass die Statusanzeige Prozessnamen darstellt und
  den gleichen Zustand ins Log schreibt.

Was bewusst nicht umgesetzt wurde:

- Kein Wechsel von PySide6 zu Dear PyGui.
- Keine neuen Plot-/Tabellen-Komponenten in diesem Schritt. Die naechste Quelle
  `ai60` PyQtGraph passt besser fuer konkrete Live-Plot- oder Kurvenarbeit.
- Keine GPU-Rendering-Abhaengigkeit fuer die GUI. Aion soll weiterhin auf
  normalen Windows-/CPU-Setups robust starten.

Auswirkung in GUI/Modell:

- Das Modellverhalten bleibt unveraendert.
- Nutzer sehen im Status-Tab sofort, ob gerade Training, Prompting,
  Quellenaufbereitung, Download oder ein anderer GUI-Prozess laeuft.
- Das Activity-Log wird aussagekraeftiger, weil Prozesszustandswechsel separat
  maschinenlesbar sind.

Verifikation:

```text
ruff check src\aion\gui.py tests\test_gui_activity_log.py: passed
pytest tests\test_gui_activity_log.py: 3 passed
Offscreen-GUI-Import: gui import ok
ruff check .: passed
mypy src: passed (29 source files)
pytest: 234 passed
```

Naechste Quelle:

- `ai60` PyQtGraph.

## ai60 - PyQtGraph

Quelle:

- Lokal: `..\_research\downloaded_sources\ai_python\ai60_PyQtGraph.html`
- Original: https://pyqtgraph.com/
- Stand: gelesen am 2026-07-02.

Quellenstatus:

- Die lokale Seite beschreibt PyQtGraph als schnelle Pure-Python-Bibliothek
  fuer 2D-/3D-Plotting, wissenschaftliche Visualisierung und GUI-Entwicklung.
- Der Fokus liegt auf Echtzeitdaten, interaktiven Plots, NumPy-Daten,
  mehreren Plotlinien, Zoom/Pan/ROI, Bilddaten und Exporten.
- PyQtGraph `0.14.0` ist jetzt in der lokalen Aion-Runtime installiert und als
  normale Projektabhaengigkeit in `pyproject.toml` eingetragen.

Gezogene Erkenntnisse:

- Trainingsmetriken sollten nicht nur als Logzeilen existieren, sondern als
  explizite Serien mit X-Werten und Y-Werten.
- Eine plotfaehige Zwischenschicht soll direkt mit PyQtGraph verbunden sein,
  damit Logdaten nicht nur als Text, sondern als interaktive Kurven nutzbar
  sind.
- Fuer Aion sind die wichtigsten ersten Kurven: Train-Loss, Eval-Loss,
  Tokens/s, RAM-Verbrauch und MoE-Auslastung.
- Da diese Werte unterschiedliche Einheiten haben, werden die Kurven fuer die
  gemeinsame Darstellung normalisiert; die echten Zahlen bleiben in der
  Zusammenfassung sichtbar.
- Waehrend Training laeuft, soll der Plot nicht bei jedem Logeintrag neu
  zeichnen, sondern in einem ruhigen Timer-Takt aktualisieren.

Umsetzung:

- Neues Modul `aion.training_plots`.
- `build_training_plot_series(...)` liest `trainer_metrics.jsonl` und baut
  endliche, plotbereite Serien aus `step` plus Metrikwert.
- `normalize_plot_values(...)` skaliert jede Kurve auf 0..1, damit mehrere
  Metriken mit verschiedenen Einheiten gemeinsam sichtbar bleiben.
- `format_training_plot_summary(...)` fasst diese Serien als kurze Vorschau
  fuer die GUI zusammen.
- Der Status-Tab zeigt unter `Trainingsmetriken` ein echtes
  `pyqtgraph.PlotWidget` mit Grid, Legende, farbigen Kurven, Symbolpunkten und
  interaktiver Zoom-/Pan-Bedienung.
- Beim Modellwechsel wird der Plot aktualisiert; ohne Modell oder ohne
  Metriken bleibt die Meldung klar statt leer.
- Waehrend ein Trainingsprozess laeuft, aktualisiert ein `QTimer` den Plot alle
  zwei Sekunden aus der Metrikdatei.
- Ein Export-Button schreibt den aktuellen Plot als PNG oder SVG.
- Neue Tests pruefen Serienaufbau, Normalisierung, fehlende Daten,
  GUI-Zusammenfassung und echte PyQtGraph-Kurven.

Was bewusst nicht umgesetzt wurde:

- Keine 3D- oder Bilddatenplots. Aions aktuelle Trainingsmetriken sind
  Skalar-Zeitreihen; 3D/ImageView waere fuer spaetere Audio/Bild/Video- oder
  Aktivierungsdiagnostik passend.
- Kein PDF-Export. PyQtGraph ist jetzt fuer PNG/SVG verdrahtet; PDF kann spaeter
  ueber einen stabilen Qt-Druck-/Exportpfad ergaenzt werden.

Auswirkung in GUI/Modell:

- Das Modellverhalten bleibt unveraendert.
- `trainer_metrics.jsonl` wird als strukturierte Kurvenquelle sichtbarer.
- Nutzer sehen im Status-Tab sofort echte PyQtGraph-Kurven fuer das
  ausgewaehlte Modell und koennen sie zoomen, verschieben, aktualisieren und
  exportieren.
- Die Textzusammenfassung bleibt darunter, weil sie die echten Zahlenwerte
  zeigt, waehrend der Plot normalisiert zeichnet.

Verifikation:

```text
ruff check src\aion\training_plots.py src\aion\gui.py tests\test_training_plots.py tests\test_gui_activity_log.py: passed
pytest tests\test_training_plots.py tests\test_gui_activity_log.py: 8 passed
pyqtgraph import/version: 0.14.0
Offscreen-GUI-Import: gui import ok
ruff check .: passed
mypy src: passed (30 source files)
pytest: 239 passed
```

Naechste Quelle:

- `se01` Python Tutorial.

## se01 - Python Tutorial

Quelle:

- Lokal: `..\_research\downloaded_sources\software_engineering\se01_Python_Tutorial.html`
- Original: https://docs.python.org/3/tutorial/
- Stand: gelesen am 2026-07-02.

Quellenstatus:

- Die lokale Datei ist die Startseite des Python-Tutorials fuer Python 3.14.5.
- Sie enthaelt Beschreibung, Einordnung und Inhaltsverzeichnis, aber nicht den
  Volltext aller Unterkapitel.
- Belastbar aus der Quelle sind: Python als Sprache mit klarer Syntax,
  effizienten High-Level-Datenstrukturen, Modulen/Packages, Standard Library,
  Input/Output, Exceptions, Klassen, virtuellen Umgebungen und Packages.

Gezogene Erkenntnisse:

- Aion sollte Projektlogik als normale Python-Module kapseln, statt wichtige
  Pfade in mehreren Dateien direkt aus `__file__` herzuleiten.
- Die Python-Standard-Library reicht fuer robuste Projektpfade aus:
  `pathlib.Path` plus ein kleines Runtime-Modul sind klarer als duplizierte
  Pfadformeln.
- Runtime-Pfade sind Querschnittslogik: GUI, Activity-Logs und lokale
  Python-Executable sollten denselben Projektwurzel-Vertrag nutzen.
- Die Quelle selbst ist ein Ueberblick. Deshalb wurde keine Detailregel aus
  nicht lokal gelesenen Unterseiten wie `argparse`, `logging` oder `venv`
  vorweggenommen; diese folgen als eigene Quellen.

Umsetzung:

- `aion.runtime` hat jetzt `project_path(*parts)`.
- `local_python_executable()` nutzt `project_path(...)` statt eine eigene
  `root`-Variable und manuelle Pfadverkettung.
- `aion.activity_log.default_activity_log_dir()` nutzt `project_path("logs")`.
- Die GUI setzt `self.project_root = project_root()` aus `aion.runtime`, statt
  direkt `Path(__file__).resolve().parents[2]` zu wiederholen.
- `tests/test_runtime.py` prueft jetzt, dass `project_path(...)` korrekt unter
  der Aion-Projektwurzel joined.

Was bewusst nicht umgesetzt wurde:

- Keine grossen Python-Stil-Refactors. Die Quelle ist ein Tutorial-Index, kein
  konkreter Styleguide.
- Keine Aenderungen an CLI-Argumenten, Logging-API oder venv-Setup. Diese
  Themen haben eigene Quellen (`se02`, `se03`, `se04`) und werden dort
  gezielt behandelt.
- Keine Aenderung am Modellverhalten.

Auswirkung in GUI/Modell:

- Das Modellverhalten bleibt unveraendert.
- GUI und Activity-Logs verwenden denselben projektlokalen Runtime-Vertrag.
- Spaetere Start-/Runtime-Arbeit kann an `aion.runtime` anschliessen, statt
  neue Pfadduplikate einzufuehren.

Verifikation:

```text
ruff check src\aion\runtime.py src\aion\activity_log.py src\aion\gui.py tests\test_runtime.py tests\test_activity_log.py tests\test_gui_activity_log.py: passed
pytest tests\test_runtime.py tests\test_activity_log.py tests\test_gui_activity_log.py: 12 passed
Offscreen-GUI-Import: gui import ok
ruff check .: passed
mypy src: passed (30 source files)
pytest: 240 passed
```

Naechste Quelle:

- `se02` Python venv.

## se02 - Python venv

Quelle:

- Lokal: `..\_research\downloaded_sources\software_engineering\se02_Python_venv.html`
- Original: https://docs.python.org/3/library/venv.html
- Stand: gelesen am 2026-07-02.

Quellenstatus:

- Die lokale Datei ist die Python-3.14.5-Dokumentation zum Standardmodul
  `venv`.
- Belastbar aus der Quelle sind: virtuelle Umgebungen enthalten einen eigenen
  Python-Interpreter und eigene Packages, sind projektbezogen, wegwerfbar,
  nicht portabel, sollen nicht in Git eingecheckt werden und werden ueber
  `pyvenv.cfg`, absolute Interpreterpfade sowie `sys.prefix` gegen
  `sys.base_prefix` erkannt.

Gezogene Erkenntnisse:

- Fuer Aion ist nicht wichtig, automatisch weitere Environments zu erzeugen,
  sondern die aktive Runtime eindeutig zu diagnostizieren.
- `VIRTUAL_ENV` ist kein verlaesslicher Beweis, weil Aktivierung optional ist.
  Der robuste Vertrag ist `sys.prefix != sys.base_prefix` und die vorhandene
  `pyvenv.cfg`.
- Absolute Interpreterpfade sind normal und erwuenscht: Aion darf seine
  projektlokale Runtime direkt aufrufen, statt sich auf `PATH` oder Aktivierung
  zu verlassen.
- Eine Runtime sollte als reproduzierbar/ersetzbar behandelt werden. Projektcode
  gehoert in `src`, Daten/Modelle/Logs in Projektordner, aber nicht in ein
  Python-Environment.

Umsetzung:

- `aion.runtime.PythonEnvironmentInfo` beschreibt die aktive Python-Umgebung
  strukturiert: Executable, Prefix/Base-Prefix, Exec-Prefix/Base-Exec-Prefix,
  venv ja/nein, projektlokal ja/nein, `pyvenv.cfg` und
  `include-system-site-packages`.
- `python_environment_info()` nutzt den offiziellen `venv`-Erkennungsvertrag
  ueber `sys.prefix`, `sys.base_prefix`, `sys.exec_prefix` und
  `sys.base_exec_prefix`.
- `format_python_environment_summary()` formatiert dieselbe Diagnose fuer
  Menschen in deutscher Sprache.
- `pytorch_runtime_summary(...)` haengt die Python-Environment-Diagnose an den
  bestehenden Doctor-/GUI-Hardwarestatus an.
- Tests pruefen die direkte Runtime-Diagnose und dass der PyTorch-Runtime-Report
  die neue Environment-Sektion enthaelt.

Was bewusst nicht umgesetzt wurde:

- Keine neue zweite `.venv` und keine Migration der bestehenden lokalen Runtime.
  Die Quelle sagt, wie Environments funktionieren; das Projekt hat bereits eine
  eigene Runtime unter `.runtime/python/current`.
- Kein automatisches Loeschen alter Environments. Das waere eine
  Dateisystem-/Migrationsaktion und gehoert nicht in diese wissenschaftliche
  Code-Verfeinerung.
- Keine Dependency-Installation. `se02` behandelt den Runtime-Vertrag, nicht
  Paketverwaltung oder Requirements-Lockfiles.

Auswirkung in GUI/Modell:

- Das Modellverhalten bleibt unveraendert.
- `aion doctor` und der GUI-Hardwarestatus zeigen jetzt sichtbar, ob wirklich
  der projektlokale Python-Interpreter benutzt wird.
- Wenn jemand Aion mit einem fremden Python startet, erscheint ein Hinweis,
  dass die GUI ueber die lokale Runtime gestartet werden soll.

Verifikation:

```text
ruff check src\aion\runtime.py src\aion\hardware.py tests\test_runtime.py tests\test_hardware.py: passed
pytest tests\test_runtime.py tests\test_hardware.py: 26 passed
Offscreen-GUI-Import: gui import ok
ruff check .: passed
mypy src: passed (30 source files)
pytest: 242 passed
```

Naechste Quelle:

- `se03` Python argparse.

## se03 - Python argparse

Quelle:

- Lokal: `..\_research\downloaded_sources\software_engineering\se03_Python_argparse.html`
- Original: https://docs.python.org/3/library/argparse.html
- Stand: gelesen am 2026-07-02.

Quellenstatus:

- Die lokale Datei ist die Python-3.14.5-Standard-Library-Referenz zu
  `argparse`.
- Belastbar aus der Quelle sind: `argparse` ist fuer einfache
  nutzerfreundliche CLIs gedacht, erzeugt Help/Usage automatisch, meldet
  ungueltige Argumente, unterstuetzt Subcommands, `choices`, Typkonvertierung,
  Parser-weite Optionen wie `formatter_class`, `fromfile_prefix_chars`,
  `allow_abbrev`, `suggest_on_error` und `color`.

Gezogene Erkenntnisse:

- Aions CLI hat sehr viele Optionen. Defaults muessen deshalb im Help sichtbar
  sein, sonst muss man in Code oder GUI nachsehen.
- Lange Trainings- oder Evaluation-Kommandos sollen als Argumentdatei
  reproduzierbar sein. `argparse` bietet dafuer `fromfile_prefix_chars`.
- Abkuerzungen langer Optionen sind bei Aion riskant, weil viele Optionen
  aehnliche Praefixe haben. `allow_abbrev=False` verhindert versehentliche
  falsche Interpretation.
- Help- und Fehlermeldungen landen haeufig in GUI-Logs. Deshalb sollte die CLI
  keine ANSI-Farbcodes in diese Ausgaben schreiben.

Umsetzung:

- Neues `AionArgumentParser` in `aion.cli`.
- Parser-weite Defaults:
  - `formatter_class=argparse.ArgumentDefaultsHelpFormatter`
  - `fromfile_prefix_chars="@"`
  - `allow_abbrev=False`
  - `suggest_on_error=True`
  - `color=False`
- `convert_arg_line_to_args(...)` erlaubt einfache Response-Dateien mit einem
  Argument pro Zeile und ignoriert leere Zeilen sowie Kommentarzeilen mit `#`.
- Die Top-Level-CLI hat nun Beschreibung und Epilog mit Hinweis auf
  `@args.txt`.
- Zentrale Trainingsargumente wie `--data`, `--steps`, `--batch-size`,
  `--context-length`, `--checkpoint-dir`, `--resume`, `--save-every`,
  `--log-every`, `--cpu-threads` und `--num-workers` haben Help-Texte, damit
  ihre Defaults in der automatisch erzeugten Help-Ausgabe erscheinen.
- Neue Tests pruefen Default-Anzeige, Argumentdateien und die Ablehnung
  abgekuerzter Langoptionen.

Was bewusst nicht umgesetzt wurde:

- Kein Wechsel auf externe CLI-Frameworks wie Click oder Typer. Die Quelle ist
  die Standard-Library-Referenz und Aion nutzt bereits `argparse`.
- Kein kompletter Umbau aller Subcommands in eigene Dateien. Das kann spaeter
  aus Wartbarkeitsgruenden sinnvoll sein, war aber nicht noetig, um die
  belegten `argparse`-Verbesserungen wirksam zu machen.
- Keine freie Shell-aehnliche Syntax in `@args.txt`. Die Datei bleibt bewusst
  simpel: ein Argument pro Zeile, damit Pfade mit Leerzeichen als ein Wert
  erhalten bleiben.

Auswirkung in GUI/Modell:

- Das Modellverhalten bleibt unveraendert.
- CLI-Help wird informativer und stabiler.
- Lange Kommandos aus der GUI oder aus Experimentnotizen koennen als
  `@args.txt` reproduzierbar wiederholt werden.
- Tippfehler bei `choices` bekommen Python-3.14-Fehlervorschlaege; falsche
  Optionsabkuerzungen werden nicht mehr akzeptiert.

Verifikation:

```text
ruff check src\aion\cli.py tests\test_cli_parser.py: passed
pytest tests\test_cli_parser.py: 3 passed
mypy src\aion\cli.py: passed
Offscreen-GUI-Import: gui import ok
ruff check .: passed
mypy src: passed (30 source files)
pytest: 245 passed
```

Naechste Quelle:

- `se04` Python logging.

## se04 - Python logging

Quelle:

- Lokal: `..\_research\downloaded_sources\software_engineering\se04_Python_logging.html`
- Original: https://docs.python.org/3/library/logging.html
- Stand: gelesen am 2026-07-02.

Quellenstatus:

- Die lokale Datei ist die Python-3.14.5-Standard-Library-Referenz zu
  `logging`.
- Belastbar aus der Quelle sind: Logging-Code soll Modul-Logger ueber
  `logging.getLogger(__name__)` verwenden; Loggers bilden eine Hierarchie und
  propagieren zu Eltern; Handler leiten Records an Ziele weiter; Formatter
  gestalten Records; Level filtern Ereignisse; Handler besitzen Locks fuer
  thread-sichere Ausgabe.

Gezogene Erkenntnisse:

- Aion hat bereits eigene Activity-Logs. Der naechste sinnvolle Schritt ist
  nicht ein zweites Dateiformat, sondern eine Bruecke vom Python-Logging in die
  vorhandenen strukturierten JSONL-Logs.
- Modul-Logger sind wichtig, damit spaetere Unterpakete wie `aion.train`,
  `aion.sources` oder `aion.generate` fein granular loggen koennen, ohne selbst
  Logdateien zu kennen.
- Ein Handler gehoert zentral an die `aion`-Loggerhierarchie und nicht mehrfach
  an jede Unterkomponente, sonst drohen doppelte Records durch Propagation.
- Logging darf Training/Inference nicht abbrechen. Der Handler muss dieselbe
  nicht-blockierende Fehlerhaltung wie `ActivityLogger.record(...)` behalten.

Umsetzung:

- `ActivityLogHandler(logging.Handler)` wandelt Python-`LogRecord`s in
  strukturierte `python_log`-Events um.
- Erfasst werden Loggername, Level, unformatierte Nachricht, formatiertes
  Layout, Modul, Funktion, Zeilennummer und optional Exception-Text.
- `configure_activity_logging(...)` haengt idempotent genau einen
  `ActivityLogHandler` an die angegebene Loggerhierarchie, standardmaessig
  `aion`, und setzt das Level auf `INFO`.
- CLI und GUI rufen `configure_activity_logging(...)` direkt nach
  `ActivityLogger(...)` auf.
- CLI und GUI haben nun Modul-Logger per `logging.getLogger(__name__)` und
  loggen Start-/Command-Ereignisse zusaetzlich als normale Python-Logs.
- Tests pruefen Record-Bruecke und Idempotenz, damit keine doppelten Handler
  entstehen.

Was bewusst nicht umgesetzt wurde:

- Kein globales `logging.basicConfig(...)` fuer den Root-Logger. Aion soll
  fremde Bibliotheken nicht ungefragt umkonfigurieren.
- Keine zweite rotierende Standard-Logdatei neben den Activity-Logs. Die
  bestehende `logs/aion_*.jsonl`-Rotation mit maximal 100 Dateien bleibt der
  eine lokale Audit-Pfad.
- Keine Massenumstellung aller `print(...)`-Ausgaben im Trainingsloop. Diese
  Ausgaben sind aktuell Teil des sichtbaren GUI-/CLI-Protokolls und werden
  bereits ueber `ActivityTextStream` gespiegelt.

Auswirkung in GUI/Modell:

- Das Modellverhalten bleibt unveraendert.
- GUI- und CLI-Starts erfassen zusaetzlich Python-Logging-Events.
- Kuenftige Modul-Logger aus `aion.*` landen automatisch in denselben
  projektlokalen Activity-Logs.
- Die GUI-Loganzeige bleibt unveraendert; die neue Bruecke betrifft die
  maschinenlesbaren JSONL-Logs.

Verifikation:

```text
ruff check src\aion\activity_log.py src\aion\cli.py src\aion\gui.py tests\test_activity_log.py tests\test_gui_activity_log.py: passed
pytest tests\test_activity_log.py tests\test_gui_activity_log.py: 11 passed
mypy src\aion\activity_log.py src\aion\cli.py src\aion\gui.py: passed
Offscreen-GUI-Import: gui import ok
ruff check .: passed
mypy src: passed (30 source files)
pytest: 247 passed
```

Naechste Quelle:

- `se05` Python pathlib.

## se05 - Python pathlib

Quelle:

- Lokal: `..\_research\downloaded_sources\software_engineering\se05_Python_pathlib.html`
- Original: https://docs.python.org/3/library/pathlib.html
- Stand: gelesen am 2026-07-03.

Quellenstatus:

- Die lokale Datei ist die Python-3.14.5-Standard-Library-Referenz zu
  `pathlib`.
- Belastbar aus der Quelle sind: `Path`/`PurePath` kapseln Pfadoperationen
  objektorientiert; `expanduser()` loest `~` auf; `resolve()` loest Symlinks
  und `..`-Anteile; `relative_to()` ist eine lexikalische Operation und sollte
  bei echten Dateisystemvergleichen erst nach `resolve()` benutzt werden;
  `Path.glob()` und `Path.rglob()` liefern `Path`-Objekte und behandeln
  rekursive Suche anders als das alte `glob`-Modul.

Gezogene Erkenntnisse:

- Aion nutzt bereits vielerorts `Path`, aber die genaue Semantik fuer
  "projektrelativ", "unterhalb von" und "eindeutig dieselbe Datei" war auf
  Runtime, GUI und Quellenimport verteilt.
- Fuer Windows-/OneDrive-/Legacy-Pfade ist es wichtig, `~`, `..` und
  Symlinks/Junctions vor Vergleichen einheitlich zu behandeln.
- Quellenimport darf dieselbe Datei nicht mehrfach in einen Korpus schreiben,
  nur weil sie ueber Verzeichnis-Scan und direkten Pfad zugleich gefunden wird.
- GUI-Anzeigen sollen kurze projektrelative Pfade zeigen, aber nur dann, wenn
  der aufgeloeste Pfad wirklich unter der Projektwurzel liegt.

Umsetzung:

- Neues Modul `aion.path_utils` mit:
  - `to_path(...)` fuer `Path`-Konvertierung plus `expanduser()` und optionaler
    Basiswurzel.
  - `resolve_path(...)` fuer harte aufgeloeste Pfadvergleiche.
  - `safe_resolve_path(...)` als defensiver Pfad fuer GUI/Import, wenn das
    Betriebssystem einen Pfad nicht sauber aufloesen kann.
  - `is_relative_to_path(...)` fuer echte "liegt unter"-Pruefungen nach
    `resolve()`.
  - `relative_to_or_self(...)` fuer GUI-geeignete projektrelative Anzeige mit
    sicherem Fallback.
- `aion.runtime` nutzt die zentrale Relativpruefung fuer die Erkennung, ob der
  aktive Python-Interpreter im Projekt liegt.
- `collect_source_files(...)` dedupliziert Quellen jetzt ueber aufgeloeste
  Pfade, nutzt weiter `Path.rglob()` fuer Ordner und ignoriert unlesbare
  Pfade defensiv.
- Die GUI nutzt die zentrale Pfadsemantik fuer Trainingsdatei-Ranking,
  projektrelative Anzeigen und Textfeld-Pfade relativ zur Projektwurzel.
- Tests decken relative Pfade mit `..`, "unterhalb von"-Pruefungen und
  deduplizierte Quellen-Sammlung ab.

Was bewusst nicht umgesetzt wurde:

- Keine pauschale Umstellung aller existierenden `Path(...)`-Aufrufe. Viele
  Stellen sind bereits lokal korrekt und brauchen keine zusaetzliche
  Abstraktion.
- Kein Folgen rekursiver Symlinks bei Quellen-Scans. Die Quelle beschreibt,
  dass `pathlib` rekursive Symlinks nicht automatisch verfolgt; fuer Aion ist
  das RAM-/Duplikat-schonender.
- Keine Nutzung von `Path.walk()`, weil der bestehende `rglob()`-Pfad fuer die
  aktuelle Python-Version und die Tests ausreicht.

Auswirkung in GUI/Modell:

- Das Modellverhalten bleibt unveraendert.
- Die GUI zeigt Trainingsdateien weiterhin kurz und projektbezogen an, nutzt
  dafuer aber robuste aufgeloeste Pfadvergleiche.
- Quellenvorbereitung ist stabiler gegen doppelte Pfade, Legacy-Ordner,
  Windows-Junctions und gemischte relative/absolute Schreibweisen.
- Runtime-Diagnosen zur projektlokalen Python-Umgebung verwenden dieselbe
  Pfadregel wie die GUI.

Verifikation:

```text
ruff check src\aion\path_utils.py src\aion\runtime.py src\aion\sources.py src\aion\gui.py tests\test_path_utils.py tests\test_sources.py: passed
mypy src\aion\path_utils.py src\aion\runtime.py src\aion\sources.py src\aion\gui.py: passed
pytest tests\test_path_utils.py tests\test_sources.py tests\test_runtime.py: 30 passed
Offscreen-GUI-Import: gui import ok
ruff check .: passed
mypy src: passed (31 source files)
pytest: 251 passed
```

Naechste Quelle:

- `se06` Python dataclasses.

## se06 - Python dataclasses

Quelle:

- Lokal: `..\_research\downloaded_sources\software_engineering\se06_Python_dataclasses.html`
- Original: https://docs.python.org/3/library/dataclasses.html
- Stand: gelesen am 2026-07-03.

Quellenstatus:

- Die lokale Datei ist die Python-3.14.5-Standard-Library-Referenz zu
  `dataclasses`.
- Belastbar aus der Quelle sind: `@dataclass` erzeugt Initialisierung, Repr,
  Vergleich und optional Hash/Immutability aus Typannotationen; `frozen=True`
  emuliert read-only Instanzen; `slots=True` erzeugt slots-basierte Klassen;
  `field(default_factory=...)` ist der saubere Weg fuer mutable Defaults;
  `__post_init__()` ist der Hook fuer abgeleitete Initialisierung; und
  `dataclasses.replace(...)` erzeugt eine neue Instanz ueber den normalen
  Init-/Post-Init-Pfad.

Gezogene Erkenntnisse:

- Aion nutzt `slots=True` bereits breit fuer kleine Strukturtypen. Ein
  pauschaler mechanischer Umbau waere wenig wertvoll.
- Der offene Nutzen lag bei Registry-Records: `ModelRecord` beschreibt
  gespeicherten Modellzustand, wurde aber im Code an mehreren Stellen direkt
  mutiert.
- Fuer nachvollziehbare GUI-/Training-Zustaende sind Records besser als
  Wertobjekte: Funktionen geben einen neuen Record zurueck, statt heimlich die
  uebergebene Instanz zu veraendern.
- `replace(...)` passt zur Quelle, weil es bei Dataclasses eine neue Instanz
  mit geaenderten Feldern erzeugt und damit spaetere `__post_init__()`-Logik
  nicht umgehen wuerde.

Umsetzung:

- `ModelRecord` ist jetzt `@dataclass(frozen=True, slots=True)`.
- `update_model_record(...)` erzeugt vor dem Speichern einen Record mit frischem
  `updated_at`, statt das Objekt zu mutieren.
- `rename_model_record(...)`, `archive_model_record(...)`,
  `refresh_record_from_checkpoint(...)`, `mark_training_started(...)` und
  `mark_training_finished(...)` nutzen `dataclasses.replace(...)`.
- `PythonEnvironmentInfo` nutzt nun ebenfalls `slots=True`, passend zu den
  anderen kleinen Diagnose-Dataclasses.
- Tests pruefen, dass `ModelRecord` eingefroren ist, dass Umbenennen die alte
  Instanz nicht veraendert und dass Checkpoint-Refresh einen neuen Zustand
  liefert.

Was bewusst nicht umgesetzt wurde:

- Keine Umstellung aller Dataclasses auf `frozen=True`. Viele Aion-Klassen wie
  Logger, Hardware-Info-Sammler oder Training-State sind absichtlich mutable.
- Keine Entfernung von `asdict(...)` in Checkpoint-/Registry-Serialisierung.
  Die Quelle beschreibt `asdict(...)` als Standardweg fuer Dataclass-Dicts; die
  aktuelle Datenmenge ist klein genug.
- Kein `kw_only=True`-Breitenumbau, weil bestehende Konstruktoren und Tests
  positional initialisieren duerfen.

Auswirkung in GUI/Modell:

- Das Modellverhalten bleibt unveraendert.
- Modell-Registry-Updates sind robuster: alte Record-Objekte bleiben stabil,
  neue Zustandsuebergaenge sind explizite Rueckgabewerte.
- GUI-Anzeigen und Trainings-Lifecycle lesen weiterhin dieselben Felder, aber
  unabsichtliche Seiteneffekte durch direkte Record-Mutation werden verhindert.
- Der Speicher-Footprint der Python-Environment-Diagnose bleibt klein und
  konsistent mit den anderen slots-basierten Dataclasses.

Verifikation:

```text
ruff check src\aion\model_registry.py src\aion\runtime.py tests\test_model_registry.py tests\test_runtime.py: passed
mypy src\aion\model_registry.py src\aion\runtime.py: passed
pytest tests\test_model_registry.py tests\test_runtime.py: 10 passed
Offscreen-GUI-Import: gui import ok
ruff check .: passed
mypy src: passed (31 source files)
pytest: 252 passed
```

Naechste Quelle:

- `se07` Python typing.

## se07 - Python typing

Quelle:

- Lokal: `..\_research\downloaded_sources\software_engineering\se07_Python_typing.html`
- Original: https://docs.python.org/3/library/typing.html
- Stand: gelesen am 2026-07-03.

Quellenstatus:

- Die lokale Datei ist die Python-3.14.5-Standard-Library-Referenz zu
  `typing`.
- Belastbar aus der Quelle sind: `Any` ist eine bewusste Escape Hatch und
  kompatibel mit allem; Typaliases koennen in modernen Python-Versionen mit
  dem `type`-Statement beschrieben werden; `TypedDict` beschreibt geformte
  Dictionaries; `Protocol` beschreibt strukturelle Schnittstellen; `Literal`,
  `overload`, `cast`, `Never` und `assert_never(...)` sind Werkzeuge fuer
  praezisere statische Vertrage.

Gezogene Erkenntnisse:

- Aion hat mehrere echte JSON-Grenzen: Activity-Logs, HTTP-Serving-Requests und
  OpenAI-kompatible Responses.
- Diese Grenzen waren teils als `dict[str, Any]` beschrieben. Das ist fuer
  dynamische Fremdbibliotheken ok, aber fuer eigenes JSON zu breit.
- Eine rekursive JSON-Typbasis passt besser: JSON ist nicht "alles", sondern
  `None`, bool, Zahl, String, Liste oder Objekt.
- Python 3.14 plus Ruff empfiehlt fuer neue Typaliases den modernen
  `type`-Alias-Stil.

Umsetzung:

- Neues Modul `aion.json_types`:
  - `type JsonPrimitive = None | bool | int | float | str`
  - `type JsonValue = JsonPrimitive | list[JsonValue] | dict[str, JsonValue]`
  - `type JsonObject = dict[str, JsonValue]`
- `ActivityLogger` normalisiert Event-Details nun typisiert zu `JsonValue`.
- Activity-Log-Payloads sind intern `JsonObject` statt `dict[str, object]`.
- Der OpenAI-kompatible Server nutzt `JsonObject` fuer Request- und
  Response-Payloads.
- `_request_int(...)` und `_request_float_or_none(...)` validieren JSON-Listen
  und JSON-Objekte explizit als ungueltige Zahlen, bevor `int()`/`float()`
  aufgerufen werden.
- Tests pruefen verschachtelte Activity-Log-Normalisierung und Ablehnung von
  nicht-skalaren numerischen Serving-Optionen.

Was bewusst nicht umgesetzt wurde:

- Keine pauschale Entfernung aller `Any`-Vorkommen. Bei dynamischen Imports
  wie OpenVINO, BitsAndBytes, TensorBoard oder PyTorch-Checkpoint-Payloads ist
  `Any` vorerst die ehrlichere Grenze.
- Kein grosser TypedDict-Umbau aller API-Responses. Die JSON-Aliases liefern
  zuerst einen gemeinsamen statischen Rahmen; detaillierte Response-TypedDicts
  koennen spaeter pro Endpoint folgen.
- Keine Runtime-Schema-Validierungsbibliothek. Die Quelle ist `typing`, also
  statischer Vertrag; Aion behaelt leichte manuelle Validierung.

Auswirkung in GUI/Modell:

- Das Modellverhalten bleibt unveraendert.
- Activity-Logs und Serving-Code sind statisch klarer und weniger
  `Any`-lastig.
- Fehler bei OpenAI-kompatiblen numerischen Optionen bleiben nutzerfreundlich:
  Listen/Objekte melden jetzt klar "muss eine Zahl sein".
- Die GUI profitiert indirekt, weil ihre Activity-Logs weiterhin dieselben
  JSONL-Dateien nutzen, aber der Code dahinter enger typisiert ist.

Verifikation:

```text
ruff check src\aion\json_types.py src\aion\activity_log.py src\aion\serving.py tests\test_activity_log.py tests\test_serving.py: passed
mypy src\aion\json_types.py src\aion\activity_log.py src\aion\serving.py: passed
pytest tests\test_activity_log.py tests\test_serving.py: 14 passed
Offscreen-GUI-Import: gui import ok
ruff check .: passed
mypy src: passed (32 source files)
pytest: 254 passed
```

## se08 - PEP 8

Quelle:

- Lokal: `..\_research\downloaded_sources\software_engineering\se08_PEP_8.html`
- Original: https://peps.python.org/pep-0008/
- Stand: gelesen am 2026-07-03.

Quellenstatus:

- Die lokale Datei ist PEP 8, der Python Style Guide.
- Belastbar aus der Quelle sind: Lesbarkeit ist ein zentrales Ziel;
  Importe gehoeren an den Dateianfang und sollen gruppiert werden;
  Namen sollen konsistent und nutzungsorientiert sein; oeffentliche Module,
  Funktionen, Klassen und Methoden brauchen Docstrings; public/internal
  Interfaces sollen klar getrennt werden.
- Fuer Module mit oeffentlicher API empfiehlt die Quelle, die exportierten
  Namen mit `__all__` explizit zu beschreiben. Ein leerer Wert bedeutet, dass
  das Modul keine oeffentliche API anbietet.

Gezogene Erkenntnisse:

- Aion nutzt bereits Ruff und Mypy. Der groesste Nutzen aus PEP 8 ist deshalb
  nicht ein grosser Formatierungsdurchlauf, sondern eine klarere
  Schnittstellengrenze.
- Kleine Utility-Module wie `json_types`, `path_utils` und `runtime` werden von
  mehreren Stellen importiert. Dort sollte sichtbar sein, welche Namen als
  oeffentliche API gedacht sind.
- Interne Runtime-Helfer mit fuehrendem Unterstrich sollen intern bleiben und
  nicht aus Versehen als stabile API erscheinen.

Umsetzung:

- `aion.json_types` exportiert jetzt explizit:
  - `JsonObject`
  - `JsonPrimitive`
  - `JsonValue`
- `aion.path_utils` exportiert jetzt explizit:
  - `PathInput`
  - `to_path(...)`
  - `resolve_path(...)`
  - `safe_resolve_path(...)`
  - `is_relative_to_path(...)`
  - `relative_to_or_self(...)`
- `aion.runtime` exportiert jetzt explizit:
  - `PythonEnvironmentInfo`
  - `project_root()`
  - `project_path(...)`
  - `local_python_executable()`
  - `python_environment_info()`
  - `format_python_environment_summary(...)`
  - `ensure_existing_base_executable()`
- Neuer Test `tests/test_public_api.py` prueft diese Exportlisten und stellt
  sicher, dass interne Runtime-Helfer nicht ueber `__all__` veroeffentlicht
  werden.

Was bewusst nicht umgesetzt wurde:

- Keine pauschalen Umbenennungen bestehender APIs. PEP 8 selbst betont, dass
  API-Kompatibilitaet wichtiger sein kann als reine Stileinheit.
- Keine breite manuelle Formatierung. Dafuer bleibt Ruff die technische
  Durchsetzung.
- Keine neuen Docstrings in diesem Schritt. Die naechste Quelle ist PEP 257 und
  behandelt Docstrings gezielter.

Auswirkung in GUI/Modell:

- GUI und Modellverhalten bleiben unveraendert.
- Der Code ist fuer spaetere Erweiterungen stabiler, weil Utility-Module nun
  klar zwischen oeffentlicher API und internen Helfern unterscheiden.
- Dokumentation und Tests machen sichtbar, welche Hilfsfunktionen andere
  Aion-Module bedenkenlos importieren sollen.

Verifikation:

```text
ruff check src\aion\json_types.py src\aion\path_utils.py src\aion\runtime.py tests\test_public_api.py: passed
mypy src\aion\json_types.py src\aion\path_utils.py src\aion\runtime.py: passed
pytest tests\test_public_api.py tests\test_path_utils.py tests\test_runtime.py: 11 passed
Offscreen-GUI-Import: gui import ok
ruff check .: passed
mypy src: passed (32 source files)
pytest: 257 passed
```

## se09 - PEP 257 Docstrings

Quelle:

- Lokal: `..\_research\downloaded_sources\software_engineering\se09_PEP_257_Docstrings.html`
- Original: https://peps.python.org/pep-0257/
- Stand: gelesen am 2026-07-03.

Quellenstatus:

- Die lokale Datei ist PEP 257, die Docstring-Konvention fuer Python.
- Belastbar aus der Quelle sind: Ein Docstring ist das erste Statement in
  Modul, Funktion, Klasse oder Methode und wird zu `__doc__`; alle Module
  sowie exportierte Funktionen und Klassen sollen Docstrings haben; Docstrings
  sollen dreifache doppelte Anfuehrungszeichen nutzen; einzeilige Summarys
  beschreiben die Wirkung als Befehl oder Rueckgabe und sollen nicht die
  Signatur wiederholen.
- Mehrzeilige Moduldokumentation soll die exportierten Klassen, Funktionen und
  anderen Objekte kurz einordnen.

Gezogene Erkenntnisse:

- Nach `se08` sind die oeffentlichen Utility-APIs in `__all__` sichtbar. Genau
  diese Grenze kann PEP 257 jetzt sinnvoll absichern.
- Einige oeffentliche Runtime-Objekte waren zwar klein, aber noch nicht
  dokumentiert: `PythonEnvironmentInfo`, `project_root()` und
  `local_python_executable()`.
- Bei Typaliases wie `JsonValue` laesst sich kein eigener Funktions- oder
  Klassendocstring erzwingen; dort ist der Moduldocstring die passende Stelle.

Umsetzung:

- `aion.json_types` hat jetzt einen Moduldocstring, der die rekursiven
  JSON-Typaliases als IO-Grenze beschreibt.
- `aion.path_utils` hat jetzt einen Moduldocstring, der Pfadnormalisierung,
  sichere Aufloesung und Subpath-Pruefungen einordnet.
- `aion.runtime` hat jetzt einen Moduldocstring fuer projektlokale
  Runtime-Diagnostik.
- `PythonEnvironmentInfo` hat jetzt einen Klassendocstring.
- `project_root()` und `local_python_executable()` haben jetzt einzeilige
  Summary-Docstrings.
- `tests/test_public_api.py` prueft jetzt zusaetzlich:
  - oeffentliche Utility-Module haben Summary-Docstrings.
  - exportierte Funktionen und Klassen aus `path_utils` und `runtime` haben
    Summary-Docstrings.
  - die erste Docstring-Zeile endet mit Punkt.

Was bewusst nicht umgesetzt wurde:

- Kein pauschaler Docstring-Bulk-Umbau im ganzen Projekt. Das wuerde viel
  Rauschen erzeugen; dieser Schritt dokumentiert die gerade definierte
  Utility-API.
- Keine erzwungenen Docstrings fuer Type-Alias-Objekte. Die Quelle beschreibt
  Module, Funktionen, Klassen und Methoden als Kernfaelle; fuer Typaliases
  bleibt die Moduldokumentation die saubere Stelle.
- Keine neue externe Docstring-Linter-Abhaengigkeit. Die bestehenden Tests
  sichern die konkrete Aion-API-Grenze.

Auswirkung in GUI/Modell:

- GUI und Modellverhalten bleiben unveraendert.
- Entwickler sehen in `help(aion.runtime)` und in IDEs klarer, welche
  Runtime-Helfer wofuer gedacht sind.
- Die neue Testabdeckung verhindert, dass oeffentliche Utility-Funktionen ohne
  Docstring hinzukommen.

Verifikation:

```text
ruff check src\aion\json_types.py src\aion\path_utils.py src\aion\runtime.py tests\test_public_api.py: passed
mypy src\aion\json_types.py src\aion\path_utils.py src\aion\runtime.py tests\test_public_api.py: passed
pytest tests\test_public_api.py tests\test_path_utils.py tests\test_runtime.py: 13 passed
Offscreen-GUI-Import: gui import ok
ruff check .: passed
mypy src: passed (32 source files)
pytest: 259 passed
```

## se10 - PEP 484 Type Hints

Quelle:

- Lokal: `..\_research\downloaded_sources\software_engineering\se10_PEP_484_Type_Hints.html`
- Original: https://peps.python.org/pep-0484/
- Stand: gelesen am 2026-07-03.

Quellenstatus:

- Die lokale Datei ist PEP 484, die Grundlage fuer Python Type Hints.
- Belastbar aus der Quelle sind: Type Hints sind fuer statische Analyse und
  Dokumentation gedacht; Annotationen sind zwar ueber `__annotations__`
  verfuegbar, fuehren aber selbst keine Runtime-Typpruefung aus.
- Die Quelle beschreibt `Any` als bewusste dynamische Grenze, Typaliases fuer
  komplexere Signaturen, `cast(...)` als statische Zusicherung und `NewType`
  fuer fachlich unterschiedliche Typen mit nahezu keinem Runtime-Overhead.
- Fuer `NewType("Derived", Base)` sehen Type-Checker einen eigenen Typ; zur
  Laufzeit wird nur der Basiswert zurueckgegeben.

Gezogene Erkenntnisse:

- Aion hat viele fachliche Strings: Dateipfade, Modellnamen, Modell-IDs,
  Statuswerte und Hardware-Devices. Nicht jeder String meint dasselbe.
- Modell-IDs sind ein guter erster PEP-484-Schritt: Sie steuern Registry,
  GUI-Auswahl, Checkpoint-Pfade und Trainings-Lifecycle, sollen aber zur
  Laufzeit weiter normal als String funktionieren.
- Ein grosser Runtime-Validator waere hier nicht aus der Quelle abgeleitet.
  PEP 484 trennt statische Typpruefung ausdruecklich von Runtime-Pruefung.

Umsetzung:

- Neues `ModelId = NewType("ModelId", str)` in `aion.model_registry`.
- `ModelRecord.id` ist jetzt `ModelId`.
- `unique_model_id(...)` gibt jetzt `ModelId` zurueck.
- `_record_from_dict(...)` normalisiert geladene Registry-IDs explizit mit
  `ModelId(str(...))`, damit auch bestehende JSON-Registry-Dateien wieder in
  den statischen Vertrag passen.
- `create_model_record(...)` nutzt die typisierte Modell-ID weiter fuer
  Modellverzeichnis, Checkpoint- und Control-Pfade.
- `tests/test_model_registry.py` prueft:
  - `unique_model_id(...)` liefert weiter den erwarteten Stringwert.
  - `ModelId` hat zur Laufzeit keinen Wrapper-Typ, sondern bleibt `str`.
  - `ModelRecord.id` ist per `get_type_hints(...)` statisch als `ModelId`
    annotiert.

Was bewusst nicht umgesetzt wurde:

- Keine harte Runtime-Typpruefung fuer jedes Registry-Feld. PEP 484 ist keine
  Runtime-Validierungsbibliothek.
- Kein kompletter Umbau aller IDs und Statuswerte auf `NewType` oder
  `Literal`. Der kleine Schritt beweist zuerst den Nutzen an Modell-IDs.
- Keine Entfernung aller `Any`-Nutzungen in `model_registry`. JSON-Laden ist
  weiterhin eine dynamische Grenze; gezielte Normalisierung ist hier ehrlicher.

Auswirkung in GUI/Modell:

- GUI, JSON-Dateien, Pfade und Modelltraining verhalten sich unveraendert, weil
  `ModelId` zur Laufzeit ein normaler String bleibt.
- Statische Analyse kann Modell-IDs kuenftig besser von beliebigen Strings
  unterscheiden, besonders in Registry- und Lifecycle-Code.
- Fuer spaetere Refactors ist klarer, wo Modell-IDs entstehen und wo sie nur
  weitergereicht werden.

Verifikation:

```text
ruff check src\aion\model_registry.py tests\test_model_registry.py: passed
mypy src\aion\model_registry.py: passed
pytest tests\test_model_registry.py: 6 passed
Offscreen-GUI-Import: gui import ok
ruff check .: passed
mypy src: passed (32 source files)
pytest: 260 passed
```

## se11 - Python Packaging Guide

Quelle:

- Lokal: `..\_research\downloaded_sources\software_engineering\se11_Python_Packaging_Guide.html`
- Original: https://packaging.python.org/en/latest/
- Stand: gelesen am 2026-07-03.

Quellenstatus:

- Die lokale Datei ist die Startseite des Python Packaging User Guide.
- Sie ist eine Uebersichts- und Routingquelle, kein Detailkapitel zu
  `pyproject.toml`.
- Belastbar aus der Quelle sind: Der Guide sammelt Tutorials und Anleitungen
  zu Installation, Dependency-Management, Build/Publish, Packaging-Metadaten,
  `pyproject.toml`, Paketformaten, `src`-Layout, Distribution-vs-Import-Package
  und Single-Source-Version.
- Detaillierte konkrete Regeln zu `pyproject.toml` folgen in `se12` und `se13`.

Gezogene Erkenntnisse:

- Aion hat bereits ein modernes `pyproject.toml`, ein `src`-Layout und den
  Script-Entry-Point `aion = aion.cli:main`.
- Diese Packaging-Grenze war aber noch nicht sichtbar im Doctor und nicht
  getestet: `pyproject.toml`, `aion.__version__`, Import-Package und
  Distribution-Package konnten auseinanderlaufen, ohne dass Tests es merken.
- Fuer ein lokal kopierbares Projekt ist wichtig zu unterscheiden, ob Aion als
  installierte Distribution laeuft oder direkt aus dem Quellbaum importiert
  wird.

Umsetzung:

- Neues Modul `aion.package_info`:
  - `DISTRIBUTION_NAME = "aion-local-ai"`
  - `PackageRuntimeInfo`
  - `package_runtime_info(...)`
  - `format_package_runtime_summary(...)`
- `package_runtime_info(...)` nutzt `importlib.metadata.distribution(...)`.
  Wenn die Distribution nicht installiert ist, meldet Aion klar einen
  Quellbaum-Import statt einen Fehler zu werfen.
- `aion doctor` gibt jetzt einen Abschnitt `Python Package:` aus:
  Distribution, Import-Version, Installiert ja/nein, optional
  Distribution-Version und Distribution-Pfad.
- `tests/test_package_info.py` prueft:
  - `pyproject.toml`-Projektname passt zu `DISTRIBUTION_NAME`.
  - `pyproject.toml`-Version passt zu `aion.__version__`.
  - `readme`, `requires-python`, Script-Entry-Point und `src`-Layout sind
    wie erwartet.
  - Runtime-Summary funktioniert sowohl ohne installierte Distribution als
    auch mit einer simulierten Distribution.
- `tests/test_public_api.py` nimmt `aion.package_info` in die
  Public-API-Docstring-Pruefung auf.

Was bewusst nicht umgesetzt wurde:

- Keine Detailaenderungen an `pyproject.toml`-Metadaten wie Lizenz, Autoren
  oder URLs. Das gehoert in die naechsten Quellen `se12`/`se13`, die genau
  diese Spezifikation behandeln.
- Kein Build-/Publish-Workflow. Die Quelle ist nur die Packaging-Guide-Startseite
  und Aion ist weiterhin ein lokales Projekt.
- Kein neuer Runtime-Zwang, Aion installiert zu haben. Der lokale Quellbaum-Pfad
  bleibt absichtlich unterstuetzt.

Auswirkung in GUI/Modell:

- Modellverhalten bleibt unveraendert.
- `aion doctor` zeigt jetzt, ob Aion als installierte Distribution oder direkt
  aus dem Quellbaum laeuft. Das hilft bei Laptop-/Runtime-Reparaturen.
- Packaging-Tests verhindern, dass Projektversion, Distribution-Name,
  Entry-Point oder `src`-Layout still auseinanderlaufen.

Verifikation:

```text
ruff check src\aion\package_info.py src\aion\cli.py tests\test_package_info.py: passed
mypy src\aion\package_info.py src\aion\cli.py: passed
pytest tests\test_package_info.py tests\test_cli_parser.py: 6 passed
ruff check src\aion\package_info.py src\aion\cli.py tests\test_package_info.py tests\test_public_api.py: passed
pytest tests\test_package_info.py tests\test_public_api.py tests\test_cli_parser.py: 11 passed
aion.cli doctor: passed, zeigt Python-Package-Abschnitt mit installierter Distribution
Offscreen-GUI-Import: gui import ok
ruff check .: passed
mypy src: passed (33 source files)
pytest: 263 passed
```

## se12 - Writing pyproject.toml

Quelle:

- Lokal: `..\_research\downloaded_sources\software_engineering\se12_Writing_pyproject.toml.html`
- Original: https://packaging.python.org/en/latest/guides/writing-pyproject-toml/
- Stand: gelesen am 2026-07-03.

Quellenstatus:

- Die lokale Datei ist der PyPA-Guide zum Schreiben von `pyproject.toml`.
- Belastbar aus der Quelle sind: `[build-system]` ist stark empfohlen und
  beschreibt den Build-Backend-Vertrag; `[project]` enthaelt die meisten
  Paketmetadaten; statische Metadaten sind der Normalfall, dynamische Felder
  sollen explizit als `dynamic` markiert werden.
- Die Quelle beschreibt `dependencies`, `optional-dependencies`,
  `requires-python`, `authors`/`maintainers`, `license`, `license-files`,
  `keywords`, `classifiers`, `project.urls`, `project.scripts`,
  `project.gui-scripts` und Plugin-Entry-Points.
- Fuer Windows-GUI-Programme nennt die Quelle `project.gui-scripts`, damit kein
  Terminalfenster wie bei normalen Scripts erscheinen muss.
- Beim Feld `requires-python` warnt die Quelle vor kuenstlichen oberen
  Versionsgrenzen.

Gezogene Erkenntnisse:

- Aions `pyproject.toml` war bereits modern: `build-system`, `[project]`,
  Abhaengigkeiten, optionale Extras, `src`-Layout und CLI-Script waren da.
- Zwei direkte Verbesserungen sind ohne Spekulation moeglich:
  - Die obere Grenze `<3.15` blockiert kuenftige Python-Versionen auf
    Packaging-Ebene. Die lokale Runtime bleibt separat ueber Startskripte und
    Tests kontrolliert.
  - Aion hat eine echte Qt-GUI und sollte dafuer neben `aion` auch einen
    GUI-Entry-Point deklarieren.
- Lizenz, Autoren und Projekt-URLs sollten nicht geraten werden. Ohne
  konkrete Lizenzdatei oder Repository-URL waere das schlechtere Metadaten.

Umsetzung:

- `pyproject.toml`:
  - `requires-python = ">=3.14"` statt `>=3.14,<3.15`.
  - `keywords = ["local-ai", "llm", "moe", "pytorch", "openvino"]`.
  - Neuer Abschnitt `[project.gui-scripts]`.
  - `aion-gui = "aion.gui:run_gui"`.
- `tests/test_package_info.py` prueft die neuen Metadaten:
  - exaktes `requires-python`
  - Keywords
  - CLI-Script `aion = "aion.cli:main"`
  - GUI-Script `aion-gui = "aion.gui:run_gui"`
  - `src`-Layout und setuptools-Build-Backend

Was bewusst nicht umgesetzt wurde:

- Keine Lizenzangabe, weil im Projekt keine LICENSE-Datei liegt und keine
  Lizenzentscheidung geraten werden darf.
- Keine Autoren-/Maintainer-Angabe, weil die Quelle Beispiele zeigt, aber das
  Projekt keine belastbaren Metadaten dazu enthaelt.
- Keine Projekt-URLs, weil keine oeffentliche Homepage/Repository-URL im Repo
  belegt ist.
- Keine Umstellung auf dynamische Versionierung. Aion nutzt aktuell bewusst
  statische Version in `pyproject.toml` plus Testabgleich mit `aion.__version__`.

Auswirkung in GUI/Modell:

- Modellverhalten bleibt unveraendert.
- Bei einer Paketinstallation gibt es nun neben `aion` auch `aion-gui` als
  GUI-Startpunkt.
- Die lokale Runtime bleibt weiter ueber `python.bat`, `aion.bat` und
  Startskripte steuerbar; die Paketmetadaten blockieren kuenftige Python-3.x
  Versionen nicht mehr kuenstlich.

Verifikation:

```text
ruff check tests\test_package_info.py: passed
mypy src\aion\package_info.py src\aion\gui.py: passed
pytest tests\test_package_info.py tests\test_public_api.py: 8 passed
aion.cli doctor: passed, Python-Package-Abschnitt bleibt lesbar
Offscreen-GUI-Import: gui import ok
ruff check .: passed
mypy src: passed (33 source files)
pytest: 263 passed
```

## se13 - pyproject.toml Specification

Quelle:

- Lokal: `..\_research\downloaded_sources\software_engineering\se13_pyproject.toml_Specification.html`
- Original: https://packaging.python.org/specifications/declaring-project-metadata/
- Stand: gelesen am 2026-07-03.

Quellenstatus:

- Die lokale Datei ist die PyPA-Spezifikation fuer `pyproject.toml` und
  Projektmetadaten.
- Belastbar aus der Quelle sind: `[build-system]` deklariert Build-Abhaengigkeiten
  und Backend; `[project]` enthaelt statische oder dynamische Metadaten; `name`
  muss statisch definiert sein; `version` muss statisch oder dynamisch
  definiert sein; Build-Backends muessen statische Metadaten respektieren.
- Die Quelle beschreibt `readme`, `requires-python`, Lizenzfelder,
  Autoren/Maintainer, Keywords, Classifiers, URLs, Scripts, GUI-Scripts,
  Entry-Points, Dependencies/Optional-Dependencies, `import-names`,
  `import-namespaces` und `dynamic`.
- Fuer Entry-Points gilt: `project.scripts` entspricht `console_scripts`,
  `project.gui-scripts` entspricht `gui_scripts`; eigene
  `project.entry-points.console_scripts` oder `.gui_scripts` waeren
  mehrdeutig.
- `import-names` soll die exklusiv bereitgestellten kuerzesten Importnamen
  deklarieren. Fuer Aion waere das fachlich `aion`.

Gezogene Erkenntnisse:

- Aion hat einen anderen Distribution-Namen (`aion-local-ai`) als Import-Package
  (`aion`). Die Spezifikation bietet dafuer `import-names`.
- Ein direkter Eintrag `import-names = ["aion"]` waere nach der aktuellen
  Spezifikation sinnvoll, brach aber im realen Setuptools-Dry-Run ab:
  Setuptools meldete `project must not contain {'import-names'} properties`.
- Die wissenschaftlich saubere Entscheidung ist deshalb: Spezifikation
  notieren, Import-Package im Doctor sichtbar machen, aber `pyproject.toml`
  backend-kompatibel halten, bis das Build-Backend das Feld akzeptiert.

Umsetzung:

- `aion.package_info` hat jetzt `IMPORT_PACKAGE_NAME = "aion"`.
- `PackageRuntimeInfo` speichert `import_name`.
- `format_package_runtime_summary(...)` zeigt im Doctor:
  - `Distribution: aion-local-ai`
  - `Import-Package: aion`
  - `Import-Version: ...`
  - Installationsstatus und optionale Distribution-Metadaten.
- `tests/test_package_info.py` prueft:
  - `pyproject.toml` setzt bewusst kein `import-names`, solange Setuptools es
    nicht akzeptiert.
  - Der Doctor-Summary-Text nennt trotzdem `Import-Package: aion`.
- Der Packaging-Dry-Run `pip install -e . --no-deps --dry-run` wurde nach dem
  Entfernen des Feldes erfolgreich ausgefuehrt und validiert die aktuelle
  Metadatenform.

Was bewusst nicht umgesetzt wurde:

- Kein `import-names` in `pyproject.toml`, obwohl die Spezifikation es nennt,
  weil der konkrete Build-Backend-Check damit fehlschlaegt.
- Keine `project.entry-points.console_scripts` oder `.gui_scripts`, weil die
  Spezifikation diese neben `project.scripts`/`project.gui-scripts` als
  mehrdeutig beschreibt.
- Keine Lizenz-/Autor-/URL-Metadaten ohne belastbare Projektangaben.
- Keine dynamischen Metadaten, weil Aion aktuell statische Version und
  statische Packaging-Tests nutzt.

Auswirkung in GUI/Modell:

- Modellverhalten bleibt unveraendert.
- `aion doctor` unterscheidet nun sichtbarer zwischen Distribution-Name und
  Import-Package.
- Der reale Build-Dry-Run schuetzt vor Spezifikationsfeldern, die zwar modern
  sind, aber vom aktuellen Backend noch nicht akzeptiert werden.

Verifikation:

```text
ruff check src\aion\package_info.py tests\test_package_info.py: passed
mypy src\aion\package_info.py: passed
pytest tests\test_package_info.py tests\test_public_api.py: 8 passed
pip install -e . --no-deps --dry-run: passed nach Entfernen von import-names
aion.cli doctor: passed, zeigt Import-Package: aion
Offscreen-GUI-Import: gui import ok
ruff check .: passed
mypy src: passed (33 source files)
pytest: 263 passed
```

Naechste Quelle:

- `se14` pip User Guide.

## se14 - pip User Guide

Quelle:

- Lokal: `..\_research\downloaded_sources\software_engineering\se14_pip_User_Guide.html`
- Original: https://pip.pypa.io/en/stable/user_guide/
- Stand: gelesen am 2026-07-03.

Quellenstatus:

- Die lokale Datei ist der pip User Guide.
- Belastbar aus der Quelle sind: Requirements-Dateien sind Listen von
  `pip install`-Argumenten; sie koennen `pip freeze`-Ergebnisse fuer
  wiederholbare Installationen aufnehmen, aber pip garantiert keine bestimmte
  Installationsreihenfolge.
- pip bestimmt Projekt-Abhaengigkeiten aus den Projektmetadaten, typischerweise
  `pyproject.toml` oder `setup.py`, und nicht durch automatisches Entdecken
  eingebetteter `requirements.txt`-Dateien.
- Constraints-Dateien begrenzen Versionen global, loesen aber keine Installation
  aus; sie duerfen keine editierbaren Requirements und keine Extras enthalten.
- Build-Constraints wirken nur auf isolierte Build-Umgebungen und nicht auf die
  finale Laufzeitumgebung.
- Dependency Groups sind standardisierte Dependency-Listen in `pyproject.toml`.
  Sie duerfen keine pip-spezifische Syntax enthalten und werden mit
  `pip install --group ...` installiert.
- Bei Upgrades ist `only-if-needed` die Standardstrategie fuer indirekte
  Abhaengigkeiten.

Gezogene Erkenntnisse:

- Aion sollte keine neue `requirements.txt` als Projekt-Abhaengigkeitsquelle
  einfuehren, weil das laut pip nicht die Quelle fuer Paketmetadaten ist.
- Fuer lokale Entwicklung ist eine standardisierte `dependency-groups`-Sektion
  sauberer als ein loses, schwer sichtbares Dev-Install-Kommando.
- Doctor/GUI sollen zeigen, welche pip-Kommandos zur aktuellen Projektmetadaten-
  Struktur passen, damit die lokale Runtime reproduzierbarer wird.
- Weil Build-Backends und pip-Versionen praktisch hinter Spezifikationen
  hinterherlaufen koennen, muss die konkrete pyproject-Form mit pip validiert
  werden.

Umsetzung:

- `pyproject.toml`:
  - Neuer Abschnitt `[dependency-groups]`.
  - `dev` enthaelt die synchronisierte Entwicklerwerkzeug-Gruppe mit
    `coverage[toml]`, `pytest`, `ruff` und `mypy`.
  - Der Dev-Group-Inhalt bleibt per Test identisch zu
    `[project.optional-dependencies].dev`.
- `aion.package_info`:
  - `dependency_group_names(...)` liest standardisierte Dependency-Groups aus
    `pyproject.toml`.
  - `format_pip_install_summary(...)` erzeugt eine Doctor-Sektion:
    - `Projekt-Install: ... -m pip install -e .`
    - `Upgrade-Strategie: only-if-needed (pip default)`
    - `Dependency-Groups: dev`
    - `Install-Gruppe dev: ... -m pip install --group dev`
    - Hinweis, dass `requirements.txt` nicht automatisch entdeckt wird.
- `aion.cli doctor` zeigt die neue Pip-Installationssektion.
- Die GUI-Statusansicht zeigt dieselbe Pip-Installationssektion.
- `tests/test_package_info.py` prueft:
  - `dependency-groups.dev` entspricht dem vorhandenen Dev-Extra.
  - Dependency-Gruppen werden sortiert gelesen.
  - Der Pip-Summary-Text enthaelt Projektinstall, `--group dev`,
    `only-if-needed` und den Requirements-Hinweis.

Was bewusst nicht umgesetzt wurde:

- Keine neue `requirements.txt` als vermeintliche Paketquelle. Die Quelle sagt
  ausdruecklich, dass pip Paket-Abhaengigkeiten aus Projektmetadaten bestimmt.
- Keine Constraints-Datei, weil Aion aktuell keine konkrete globale
  Versionsbegrenzung fuer eine fehlerhafte Unterabhaengigkeit benoetigt.
- Keine Build-Constraints-Datei, weil der aktuelle Build nur setuptools nutzt
  und keine separate Build-Abhaengigkeit wie Cython begrenzt werden muss.
- Kein automatisches `pip install --upgrade`, weil die Quelle erklaert, dass
  Upgrade-Verhalten direkte und indirekte Requirements unterschiedlich betrifft.

Auswirkung in GUI/Modell:

- Modellverhalten bleibt unveraendert.
- `aion doctor` und die GUI-Statusansicht zeigen nun, wie die lokale Runtime
  pyproject-basiert installiert und fuer Entwicklung ergaenzt werden kann.
- Die Dev-Tool-Abhaengigkeiten sind nicht mehr nur als Paket-Extra sichtbar,
  sondern auch als standardisierte pip Dependency Group.

Verifikation:

```text
pytest tests\test_package_info.py: 5 passed
ruff check src\aion\package_info.py src\aion\cli.py src\aion\gui.py tests\test_package_info.py: passed
mypy src\aion\package_info.py: passed
aion.cli doctor: passed, zeigt Pip Installation und Dependency-Groups: dev
pip install -e . --no-deps --dry-run: blockiert durch sandboxierten Netzwerkzugriff auf setuptools
pip install -e . --no-deps --dry-run --no-build-isolation: passed, Would install aion-local-ai-0.1.0
pip install --group dev --dry-run --no-deps: passed, pytest/ruff/mypy already satisfied
Offscreen-GUI-Import: gui import ok
ruff check .: passed
mypy src: passed (33 source files)
pytest: 265 passed
```

Naechste Quelle:

- `se15` uv Docs.

## se15 - uv Docs

Quelle:

- Lokal: `..\_research\downloaded_sources\software_engineering\se15_uv_Docs.html`
- Original: https://docs.astral.sh/uv/
- Stand: gelesen am 2026-07-03.

Quellenstatus:

- Die lokale Datei ist die uv-Dokumentationsstartseite.
- Belastbar aus der Quelle sind: uv ist ein schneller Python-Paket- und
  Projektmanager in Rust; er soll mehrere Werkzeuge wie pip, pip-tools, pipx,
  pyenv, twine, virtualenv und poetry teilweise ersetzen.
- uv bietet Projektverwaltung mit Lockfile, `uv lock`, `uv sync`, `uv run`,
  Workspaces, globalem Cache und Python-Version-Management.
- uv kann Tools in eigenen Umgebungen ausfuehren oder installieren.
- uv hat eine pip-kompatible Schnittstelle, z. B. `uv pip sync
  requirements.txt`, erweitert diese aber um eigene Projekt-/Lockfile-Funktionen.

Gezogene Erkenntnisse:

- Aion sollte uv nicht unsichtbar oder halb eingebaut lassen: Wenn uv fuer
  reproduzierbare Projektverwaltung relevant ist, muss `doctor` klar zeigen, ob
  uv vorhanden ist und ob ein `uv.lock` existiert.
- Die bestehende projektlokale Aion-Runtime darf nicht einfach durch uv ersetzt
  werden, weil Aion bewusst eigene Torch/XPU/CUDA/OpenVINO-Runtime-Pfade hat.
- Der naechste sichere Schritt ist deshalb Readiness/Diagnose statt ein
  erzwungener `uv sync`: Sichtbarkeit fuer `uv lock`, `uv sync` und
  `uv run aion doctor`.
- Lockfile-Erstellung wird nicht automatisch angestossen, weil sie ein
  bewusstes Projektmanagement-Ereignis ist und ggf. Netzwerk/Resolver benutzt.

Umsetzung:

- Neues Modul `aion.uv_support`:
  - `UvRuntimeInfo` beschreibt uv-Executable, Version, `uv.lock`-Pfad und
    Lockfile-Status.
  - `uv_runtime_info(...)` sucht `uv` ueber `shutil.which("uv")`, liest
    `uv --version` mit Timeout und prueft `uv.lock`.
  - `format_uv_runtime_summary(...)` formatiert eine Doctor-Sektion:
    - `uv verfuegbar: ja/nein`
    - `Version: ...`, wenn lesbar
    - `Lockfile: vorhanden/nicht vorhanden`
    - bei vorhandenem uv: `uv lock`, `uv sync`, `uv run aion doctor`
    - bei fehlendem uv: Install-Hinweis und Aion-Status.
- `aion.cli doctor` zeigt die uv-Sektion nach der Pip-Installationssektion.
- Die GUI-Statusansicht zeigt dieselbe uv-Sektion.
- `tests/test_uv_support.py` prueft:
  - fehlendes uv
  - Version/Lockfile-Erkennung
  - tolerierten Version-Probe-Timeout
  - Summary fuer fehlendes und vorhandenes uv.

Was bewusst nicht umgesetzt wurde:

- Kein automatisches `uv lock` oder `uv sync`, weil das Projektzustand und
  Lockfile aendern kann und je nach Umgebung Netzwerk/Resolver nutzt.
- Keine neue `.venv`-Runtime durch uv, weil Aion aktuell absichtlich die
  projektlokale `AI/.runtime/python/current/python.exe` nutzt.
- Kein `uv.lock` im Repo, weil der echte Lockfile-Inhalt erst mit uv/Resolver
  erzeugt und danach bewusst reviewt werden sollte.
- Keine Migration weg von pip. Die Quelle beschreibt uv als Ersatzpfad, aber
  Aion braucht wegen Hardware-spezifischer Torch-Builds weiterhin klare
  Runtime-Installationspfade.

Auswirkung in GUI/Modell:

- Modellverhalten bleibt unveraendert.
- `aion doctor` und die GUI-Statusansicht zeigen nun uv-Readiness.
- Auf diesem System meldet Aion aktuell: `uv verfuegbar: nein` und
  `Lockfile: nicht vorhanden`.

Verifikation:

```text
pytest tests\test_uv_support.py tests\test_package_info.py: 10 passed
ruff check src\aion\uv_support.py src\aion\cli.py src\aion\gui.py tests\test_uv_support.py: passed
mypy src\aion\uv_support.py: passed
aion.cli doctor: passed, zeigt uv Projektmanager mit uv verfuegbar: nein
ruff check .: passed
mypy src: passed (34 source files)
pytest: 270 passed
```

Naechste Quelle:

- `se16` pytest Getting Started.

## se16 - pytest Getting Started

Quelle:

- Lokal: `..\_research\downloaded_sources\software_engineering\se16_pytest_Getting_Started.html`
- Original: https://docs.pytest.org/en/stable/getting-started.html
- Stand: gelesen am 2026-07-03.

Quellenstatus:

- Die lokale Datei ist die pytest-Getting-Started-Seite.
- Belastbar aus der Quelle sind: pytest nutzt plain `assert` und zeigt ueber
  Assertion-Introspection Zwischenwerte an; dadurch sind viele
  unittest-/JUnit-Style-Assert-Methoden unnoetig.
- pytest sammelt standardmaessig Dateien der Form `test_*.py` oder
  `*_test.py` in aktuellem Verzeichnis und Unterverzeichnissen.
- pytest findet Testfunktionen mit `test_`-Praefix und Testklassen mit
  `Test`-Praefix; Klassen muessen nicht von einer Basisklasse erben.
- Erwartete Exceptions werden mit `pytest.raises(...)` geprueft.
- Eingebaute Fixtures wie `tmp_path` werden ueber Funktionsargumente angefragt
  und erzeugen eindeutige Ressourcen pro Testaufruf.

Gezogene Erkenntnisse:

- Aion nutzt bereits pytest-Konventionen, aber die Discovery-Regeln waren nur
  implizite pytest-Defaults.
- Fuer ein wachsendes Projekt mit vielen Testdateien ist es besser, die
  akzeptierten Discovery-Muster sichtbar in `pyproject.toml` zu deklarieren.
- So verhindert Aion, dass neue Tests oder Testklassen durch unklare
  Sammelregeln unsichtbar werden.
- Der vorhandene Teststil mit `pytest.raises`, `tmp_path`, `monkeypatch` und
  plain `assert` passt bereits zur Quelle; es braucht hier keine grosse
  Umschreibung.

Umsetzung:

- `pyproject.toml`:
  - `python_files = ["test_*.py", "*_test.py"]`
  - `python_classes = ["Test*"]`
  - `python_functions = ["test_*"]`
- `tests/test_package_info.py`:
  - Neuer Test `test_pytest_configuration_matches_standard_discovery`.
  - Der Test prueft `testpaths = ["tests"]`, `pythonpath = ["src"]` und die
    expliziten Discovery-Regeln.

Was bewusst nicht umgesetzt wurde:

- Keine Migration auf Testklassen, weil die Quelle Testklassen optional zeigt
  und Aion mit freien Testfunktionen gut lesbar bleibt.
- Kein neues `conftest.py`, weil diese Quelle nur den Einstieg behandelt; die
  naechste Quelle `se17` geht gezielt in Fixtures.
- Keine Umstellung von vorhandenen `pytest.raises`-/`tmp_path`-Tests, weil sie
  bereits der Quelle entsprechen.
- Keine zusaetzlichen Marker oder Coverage-Optionen, weil diese nicht aus der
  Getting-Started-Quelle kommen.

Auswirkung in GUI/Modell:

- Modellverhalten bleibt unveraendert.
- GUI-Verhalten bleibt unveraendert.
- Die Test-Sammelregeln sind jetzt explizit und werden per Test abgesichert.

Verifikation:

```text
pytest tests\test_package_info.py: 6 passed
ruff check tests\test_package_info.py: passed
pytest --collect-only -q: 271 tests collected
ruff check .: passed
mypy src: passed (34 source files)
pytest: 271 passed
```

Naechste Quelle:

- `se17` pytest Fixtures.

## se17 - pytest Fixtures

Quelle:

- Lokal: `..\_research\downloaded_sources\software_engineering\se17_pytest_Fixtures.html`
- Original: https://docs.pytest.org/en/stable/how-to/fixtures.html
- Stand: gelesen am 2026-07-03.

Quellenstatus:

- Die lokale Datei ist die pytest-Anleitung zu Fixtures.
- Belastbar aus der Quelle sind: Tests fordern Fixtures ueber Parameter in der
  Funktionssignatur an; pytest sucht gleichnamige Fixtures, fuehrt sie aus und
  uebergibt deren Rueckgabewerte.
- Fixtures koennen selbst andere Fixtures anfordern. Dadurch wird Setup
  modularer und wiederverwendbarer.
- Fixtures sind wiederverwendbar und liefern pro Test einen frischen Wert,
  sofern kein groesserer Scope gewaehlt wurde.
- Fixture-Rueckgabewerte werden innerhalb eines Tests gecacht, wenn dieselbe
  Fixture mehrfach angefordert wird.
- `conftest.py` stellt gemeinsame Fixtures fuer Testmodule bereit.
- Scopes wie `function`, `class`, `module`, `package` und `session` steuern,
  wie lange Fixture-Werte gehalten werden.
- Yield-Fixtures sind fuer Setup mit Teardown empfohlen; fuer reine Lesedaten
  reicht eine Return-Fixture.

Gezogene Erkenntnisse:

- Aion hatte in `test_package_info.py` mehrfach denselben Setup-Schritt:
  `pyproject.toml` finden, lesen und mit `tomllib` parsen.
- Dieses Setup ist unveraenderlich waehrend eines Testlaufs und passt deshalb
  gut in eine `session`-scoped Fixture.
- Die Quelle empfiehlt genau diese Art von modularer Wiederverwendung ueber
  Fixture-Argumente statt manueller Wiederholung in jedem Test.
- Ein `conftest.py` ist hier sinnvoll, weil spaetere Packaging-/Tooling-Tests
  denselben Projektwurzel- und `pyproject.toml`-Kontext wiederverwenden koennen.

Umsetzung:

- Neues `tests/conftest.py`:
  - `project_root_path()` als `session`-scoped Fixture.
  - `pyproject_data(project_root_path)` als `session`-scoped Fixture, die
    `pyproject.toml` einmal liest und parsed.
  - Die zweite Fixture fordert die erste Fixture an; das bildet die in der
    Quelle beschriebene Fixture-Komposition ab.
- `tests/test_package_info.py`:
  - Entfernt direkte Wiederholung von `Path(...)/pyproject.toml` plus
    `tomllib.loads(...)`.
  - `test_pyproject_metadata_matches_import_package(...)` fordert jetzt
    `pyproject_data` an.
  - `test_pytest_configuration_matches_standard_discovery(...)` fordert jetzt
    `pyproject_data` an.

Was bewusst nicht umgesetzt wurde:

- Keine autouse Fixture, weil die Quelle autouse als bequem beschreibt, Aion
  hier aber explizite Abhaengigkeiten in Testsignaturen besser sichtbar haelt.
- Keine Yield-Fixture, weil kein Teardown noetig ist.
- Keine parametrisierten Fixtures, weil `pyproject.toml` ein einzelner
  Projektkontext ist.
- Keine globalen `usefixtures`-Marker, weil die Tests nur die Fixtures anfordern
  sollen, die sie wirklich brauchen.

Auswirkung in GUI/Modell:

- Modellverhalten bleibt unveraendert.
- GUI-Verhalten bleibt unveraendert.
- Tests sind etwas trockener und folgen sichtbarer dem pytest-Fixture-Modell.

Verifikation:

```text
pytest tests\test_package_info.py: 6 passed
pytest --fixtures -q | Select-String project_root_path/pyproject_data: beide Fixtures sichtbar
ruff check tests\conftest.py tests\test_package_info.py: passed
ruff check .: passed
mypy src: passed (34 source files)
pytest: 271 passed
```

Naechste Quelle:

- `se18` coverage.py.

## se18 - coverage.py

Quelle:

- Lokal: `..\_research\downloaded_sources\software_engineering\se18_coverage.py.html`
- Original: https://coverage.readthedocs.io/
- Stand: gelesen am 2026-07-03.

Quellenstatus:

- Die lokale Datei ist die coverage.py-Startseite mit Quickstart,
  Faehigkeiten und Routing zu Detailseiten.
- Belastbar aus der Quelle sind: coverage.py misst ausgefuehrte Python-Codezeilen
  und analysiert danach, welche ausfuehrbaren Codebereiche nicht gelaufen sind.
- Fuer pytest empfiehlt die Quelle direkt `coverage run -m pytest ...`.
- Die Quelle nennt `pytest-cov`, sagt aber auch, dass es fuer die meisten Zwecke
  nicht noetig ist.
- `coverage report -m` zeigt fehlende Zeilen; `coverage html` erzeugt einen
  detaillierten HTML-Bericht.
- Coverage kann neben Statement Coverage auch Branch Coverage messen.
- Mit Source-Auswahl kann die Messung auf interessierende Projektteile gelenkt
  werden und nicht gelaufene Dateien koennen sichtbar werden.

Gezogene Erkenntnisse:

- Aion hatte bereits pytest-Konfiguration, aber noch keinen messbaren
  Coverage-Vertrag im Projekt.
- Fuer den aktuellen Stand reicht der direkte coverage.py-Weg besser als eine
  zusaetzliche pytest-cov-Abhaengigkeit, weil die Quelle diesen Pfad als
  Standard fuer die meisten Faelle beschreibt.
- Branch Coverage ist sinnvoll, weil Aion viele CLI-/GUI-/Hardware- und
  Fehlerpfade hat, bei denen reine Statement Coverage zu optimistisch waere.
- Die Messung soll auf das Import-Package `aion` fokussiert sein, damit
  Trainingsdaten, Test-Artefakte und externe Quellen nicht in die
  Codequalitaetsmetrik hineinlaufen.
- Missing-Line-Reports sollen standardmaessig sichtbar sein, damit Luecken
  nicht in Prozentzahlen versteckt bleiben.

Umsetzung:

- `pyproject.toml`:
  - `coverage[toml]>=7.14` ist jetzt in
    `[project.optional-dependencies].dev`.
  - Dieselbe Dependency ist in `[dependency-groups].dev`, damit pip/uv-nahe
    Dev-Installationswege synchron bleiben.
  - `[tool.coverage.run]` setzt `branch = true`.
  - `[tool.coverage.run]` setzt `source = ["aion"]`.
  - `[tool.coverage.report]` setzt `show_missing = true`.
  - `[tool.coverage.report]` setzt `skip_covered = true`.
- `tests/test_package_info.py`:
  - Neuer Test `test_coverage_configuration_measures_aion_with_branches(...)`.
  - Der Test prueft Dependency, Dev-Group, Branch Coverage, Source-Auswahl und
    Report-Defaults.
- Root-`.gitignore` war bereits passend:
  - `.coverage`, `.coverage.*`, `coverage.xml` und `htmlcov/` sind ignoriert.

Was bewusst nicht umgesetzt wurde:

- Kein `pytest-cov`, weil die Quelle den direkten coverage.py-Pfad fuer die
  meisten Zwecke als ausreichend beschreibt.
- Kein `fail_under`, weil diese Quelle keinen konkreten Projekt-Grenzwert
  liefert und ein willkuerlicher Prozentwert Aions Testqualitaet eher verzerren
  wuerde.
- Keine HTML-Report-Konfiguration, weil `htmlcov/` der coverage.py-Default ist
  und bereits ignoriert wird.
- Keine dynamischen Coverage-Kontexte, weil die Quelle sie nur als Faehigkeit
  nennt; ein spaeterer Einsatz sollte gezielt aus einer Detailquelle kommen.

Auswirkung in GUI/Modell:

- Modellverhalten bleibt unveraendert.
- GUI-Verhalten bleibt unveraendert.
- Entwicklungslaeufe koennen nach Installation der Dev-Abhaengigkeiten mit
  `python -m coverage run -m pytest` und `python -m coverage report` messbar
  gemacht werden.

Verifikation:

```text
python -m coverage --version: nicht installiert in der aktuellen Runtime
pytest tests\test_package_info.py: 7 passed
ruff check tests\test_package_info.py: passed
ruff check .: passed
mypy src: passed (34 source files)
pytest: 272 passed
git diff --check: passed
```

Naechste Quelle:

- `se19` Ruff Docs.

## se19 - Ruff Docs

Quelle:

- Lokal: `..\_research\downloaded_sources\software_engineering\se19_Ruff_Docs.html`
- Original: https://docs.astral.sh/ruff/
- Stand: gelesen am 2026-07-03.

Quellenstatus:

- Die lokale Datei ist die Ruff-Startseite mit Uebersicht und Links zu
  Linter, Formatter, Konfiguration und Regeln.
- Belastbar aus der Quelle sind: Ruff ist ein sehr schneller Python-Linter und
  Code-Formatter in Rust.
- Ruff ist per pip installierbar, unterstuetzt `pyproject.toml`, ist mit
  Python 3.14 kompatibel und hat eingebautes Caching.
- Die Quelle nennt Fix-Support fuer automatische Korrekturen.
- Ruff zielt auf Paritaet mit Flake8, isort und Black und kann viele dieser
  Tools ueber eine gemeinsame Oberflaeche ersetzen.
- Ruff bringt sehr viele eingebaute Regeln mit und ist monorepo-freundlich mit
  hierarchischer/kaskadierender Konfiguration.

Gezogene Erkenntnisse:

- Aion nutzte Ruff bereits als Linter (`ruff check .`), aber nicht als
  verbindlichen Formatter.
- Da Ruff laut Quelle Linter und Formatter ist, sollte Aions
  Qualitaetsvertrag beides pruefen: Lint-Regeln und Formatierung.
- Die bestehende `pyproject.toml`-Konfiguration ist der richtige Ort fuer
  Ruff, weil die Quelle `pyproject.toml`-Support als Kernfeature nennt.
- Der bestehende Rule-Satz `E`, `F`, `I`, `UP`, `B`, `SIM` passt zum
  Quellenversprechen: Pyflakes-/Pycodestyle-nahe Fehler, Import-Sortierung,
  Pyupgrade, Bugbear- und Simplify-Regeln unter einem Werkzeug.
- Weil `ruff format --check .` vor dieser Iteration 26 Dateien als
  unformatiert meldete, war ein einmaliger mechanischer Formatlauf noetig.

Umsetzung:

- `ruff format .` wurde auf den vorhandenen Code angewendet.
- `pyproject.toml`:
  - `[tool.ruff]` bleibt der zentrale Ort fuer `line-length = 100` und
    `target-version = "py314"`.
  - `[tool.ruff.lint]` bleibt bei `select = ["E", "F", "I", "UP", "B",
    "SIM"]`.
  - Neu ist `[tool.ruff.format]` mit:
    - `quote-style = "double"`
    - `indent-style = "space"`
    - `line-ending = "auto"`
- `tests/test_package_info.py`:
  - Neuer Test `test_ruff_configuration_covers_lint_and_format(...)`.
  - Der Test haelt Lint- und Formatter-Konfiguration zusammen.
- `docs/BEFEHLE.md`:
  - Ergaenzt `python -m ruff format --check .`.
  - Ergaenzt `python -m ruff format .`.
- `docs/QUALITAETSREGELN.md`:
  - Der Commit-Check enthaelt jetzt auch `python -m ruff format --check .`.

Was bewusst nicht umgesetzt wurde:

- Keine grossflaechigen inhaltlichen Refactors, weil `se19` zuerst den
  Tool-Vertrag und die mechanische Formatierung betrifft.
- Keine neue Ruff-Regelgruppe wie `D` fuer Docstrings, weil diese Quelle nur
  die Ruff-Startseite ist; scharfere Regelsets sollten spaeter aus den
  Regel-/Konfigurationsdetailquellen kommen.
- Kein automatisches `ruff check --fix` im Codepfad, weil automatische Fixes
  je nach Regel Verhalten veraendern koennen und pro Iteration bewusst
  angewendet werden sollten.

Auswirkung in GUI/Modell:

- Modellverhalten bleibt unveraendert.
- GUI-Verhalten bleibt fachlich unveraendert; GUI-Code wurde nur formatiert.
- Entwicklungsworkflow ist klarer: Ruff ist jetzt Linter und Formatter, nicht
  nur ein optionaler Check.

Verifikation:

```text
ruff format --check .: passed (66 files already formatted)
ruff check tests\test_package_info.py: passed
pytest tests\test_package_info.py: 8 passed
ruff check .: passed
mypy src: passed (34 source files)
pytest: 273 passed
git diff --check: passed
```

Naechste Quelle:

- `se20` Ruff GitHub.

## se20 - Ruff GitHub

Quelle:

- Lokal: `..\_research\downloaded_sources\software_engineering\se20_Ruff_GitHub.html`
- Original: https://github.com/astral-sh/ruff
- Stand: gelesen am 2026-07-03.

Quellenstatus:

- Die lokale Datei ist die GitHub-Repository-Seite mit eingebetteter
  Ruff-README.
- Belastbar aus der Quelle sind: Ruff ist als Paket `ruff` auf PyPI
  verfuegbar und kann per `uvx`, `uv add --dev`, `pip` oder `pipx`
  eingebunden werden.
- Die README zeigt konkrete Nutzung fuer `ruff check` und `ruff format` auf
  ganzen Verzeichnissen, einzelnen Dateien, Globs und Argumentdateien.
- Ruff kann als Pre-Commit-Hook (`ruff-check`, `ruff-format`) und als GitHub
  Action genutzt werden.
- Konfiguration kann ueber `pyproject.toml`, `ruff.toml` oder `.ruff.toml`
  erfolgen; in `pyproject.toml` muessen Sektionen mit `tool.ruff` gepraefixt
  sein.
- Die Quelle nennt Python-3.14-Kompatibilitaet und zeigt aktuelle
  Ruff-0.15.x-Beispiele.
- Ruff unterstuetzt ueber 900 Regeln, reimplementiert viele Regeln
  first-party in Rust und zieht u.a. auf Flake8, Pyflakes, pycodestyle,
  pyupgrade und isort.
- Die Quelle beschreibt Preview-Mode als bewusst instabilen Opt-in-Pfad.

Gezogene Erkenntnisse:

- Aion nutzt `target-version = "py314"` und braucht daher auch eine
  Ruff-Mindestversion, die die Python-3.14-Linie real unterstuetzt.
- Der alte Dev-Lower-Bound `ruff>=0.5` war zu breit fuer den heutigen
  Aion-Vertrag, weil `py314` und die aktuelle Format-/Lint-Konfiguration
  moderner sind.
- Da Ruff isort-Funktionalitaet first-party abdeckt, sollte Aion seine
  First-Party-Importe explizit deklarieren. Das vermeidet spaetere
  Importsortier-Unklarheiten im `src`-Layout.
- Preview-Mode bleibt aus, weil die Quelle ihn als instabil beschreibt.
- Pre-Commit und GitHub Actions bleiben fuer spaetere Quellen offen, weil in
  der Queue eigene Quellen zu pre-commit und GitHub Actions folgen.

Umsetzung:

- `pyproject.toml`:
  - Dev-Extra und `[dependency-groups].dev` nutzen jetzt `ruff>=0.15`.
  - Neuer Abschnitt `[tool.ruff.lint.isort]`.
  - `known-first-party = ["aion"]` markiert das Import-Package fuer Ruff/isort
    explizit.
- `tests/test_package_info.py`:
  - Der Ruff-Konfigurationstest prueft jetzt auch die Ruff-Mindestversion in
    Dev-Extra und Dependency-Group.
  - Der Test prueft `known-first-party = ["aion"]`.
- `QUELLEN_ERKENNTNISSE.md` und `QUELLEN_ARBEITSLISTE.md`:
  - `se20` ist als verarbeitet dokumentiert.
  - Die naechste offene Quelle ist `se21` mypy Docs.

Was bewusst nicht umgesetzt wurde:

- Kein `preview = true`, weil die Quelle Preview als instabilen Opt-in fuer
  neue Regeln, Formatter-Stil und Interface-Aenderungen beschreibt.
- Keine Pre-Commit-Konfiguration, weil `se23` pre-commit Docs spaeter genau
  dieses Thema abdeckt.
- Keine GitHub-Action-Konfiguration, weil `se28` und `se29` GitHub Actions
  spaeter in der Queue stehen.
- Keine pauschale Aktivierung aller Regelgruppen, weil die README selbst den
  Default-Regelsatz als guten Start beschreibt und strengere Regeln gezielt
  aus Detailquellen folgen sollten.

Auswirkung in GUI/Modell:

- Modellverhalten bleibt unveraendert.
- GUI-Verhalten bleibt unveraendert.
- Der Entwicklungsvertrag ist schaerfer: Wer Aion mit Dev-Abhaengigkeiten
  installiert, bekommt eine Ruff-Version passend zur Python-3.14-Konfiguration.

Verifikation:

```text
ruff config lint.isort.known-first-party: Option existiert, default []
ruff check --show-settings tests\test_package_info.py: aion => Known(FirstParty)
pytest tests\test_package_info.py: 8 passed
ruff check tests\test_package_info.py: passed
ruff format --check .: passed (66 files already formatted)
ruff check .: passed
mypy src: passed (34 source files)
pytest: 273 passed
git diff --check: passed
```

Naechste Quelle:

- `se21` mypy Docs.

## se21 - mypy Docs

Quelle:

- Lokal: `..\_research\downloaded_sources\software_engineering\se21_mypy_Docs.html`
- Original: https://mypy.readthedocs.io/en/stable/
- Stand: gelesen am 2026-07-03.

Quellenstatus:

- Die lokale Datei ist die mypy-Startseite fuer `mypy 2.1.0`.
- Belastbar aus der Quelle sind: mypy ist ein statischer Type Checker fuer
  Python, nutzt Type Hints nach PEP 484, findet Fehler ohne Codeausfuehrung
  und stoert die normale Python-Runtime nicht.
- Die Quelle beschreibt mypy als Werkzeug fuer graduelle Typisierung: Code kann
  schrittweise typisiert werden, dynamische Grenzen bleiben moeglich.
- Die Inhaltsstruktur verweist auf Getting Started, Existing Codebase,
  Running mypy and managing imports, Config File, `pyproject.toml`, Strict
  Mode, Missing Imports, Any und "Run mypy consistently and prevent
  regressions".
- Lokal installiert ist ebenfalls `mypy 2.1.0`, also passt die gelesene
  Dokumentation zur tatsaechlichen Runtime.

Gezogene Erkenntnisse:

- Aion sollte mypy nicht nur als gelegentlichen Befehl `mypy src` behandeln,
  sondern den Scope im Projekt selbst festlegen. So bleibt der Check
  reproduzierbar und neue Laeufe pruefen denselben Quellbereich.
- `Any` ist fuer externe Runtime-Grenzen praktisch, darf aber nicht unbemerkt
  aus internen Funktionen mit konkretem Rueckgabetyp herauslaufen.
- `warn_unused_ignores` ist wertvoll, weil alte `# type: ignore`-Kommentare
  sonst dauerhaft verdecken, dass der Code inzwischen sauber typisiert ist.
- `warn_redundant_casts` verhindert, dass wir Casts als pauschale Beruhigung
  einsetzen, obwohl mypy bereits selbst korrekt verengt.
- `ignore_missing_imports` bleibt vorerst global aktiv, weil Aion viele
  Hardware-/ML-Grenzen nutzt (`torch`, OpenVINO, NNCF, bitsandbytes). Das ist
  kein Qualitaetsziel, sondern ein gradueller Zwischenstand, bis die externen
  Stubs pro Modul sauberer bewertet werden.

Umsetzung:

- `pyproject.toml`:
  - Dev-Extra und `[dependency-groups].dev` nutzen jetzt `mypy>=2.1`,
    passend zur gelesenen Quelle und zur lokal installierten Runtime.
  - `[tool.mypy]` nutzt jetzt `files = ["src/aion"]`.
  - Aktiviert wurden `warn_return_any`, `warn_redundant_casts` und
    `warn_unused_ignores`.
  - `warn_unused_configs = true` bleibt aktiv.
- `BEFEHLE.md` und `QUALITAETSREGELN.md`:
  - Der Standardcheck ist jetzt `python -m mypy`; der Scope kommt aus der
    Konfiguration.
- `tests/test_package_info.py`:
  - Ein neuer Packaging-Test sichert mypy-Dev-Dependency, Projekt-Scope und
    die aktivierten Warnoptionen.
- Code:
  - `checkpoint._load_payload(...)` validiert geladene Checkpoints und
    Safetensors-Sidecars als Mapping, bevor zu `dict[str, Any]` gecastet wird.
  - Dynamische Torch/OpenVINO-Rueckgaben werden gezielt zu `torch.Tensor` oder
    `torch.optim.Optimizer` gecastet, wo der Runtime-Vertrag eindeutig ist.
  - Ueberfluessige `type: ignore`-Kommentare in `generate.py`,
    `openvino_backend.py` und `train.py` wurden entfernt.
  - In `train.build_train_config(...)` nutzt Aion mypys Verengung nach
    Choice-Validierung; redundante Casts wurden bewusst nicht behalten.

Was bewusst nicht umgesetzt wurde:

- Kein `strict = true` fuer das ganze Projekt. Die Quelle empfiehlt graduelles
  Vorgehen; Aion hat noch dynamische ML-/Hardware-Grenzen, die erst schrittweise
  typisiert werden sollten.
- Kein Entfernen von `ignore_missing_imports`. Das wuerde externe Bibliotheken
  und optionale Backends vermischen und braucht spaeter eine gezielte
  Modulstrategie.
- Kein mypy-Daemon oder Remote-Cache. Die lokale Codebasis ist noch klein; das
  Thema passt spaeter, falls mypy-Laufzeit merklich wird.

Auswirkung in GUI/Modell:

- Modellverhalten bleibt unveraendert.
- GUI-Verhalten bleibt unveraendert.
- Der Entwicklungsvertrag ist staerker: Aion verhindert jetzt neue
  Any-Rueckgaben, redundante Casts und alte unnoetige Ignore-Kommentare im
  `src/aion`-Code.

Verifikation:

```text
mypy: passed (34 source files)
ruff check targeted files: passed
pytest tests\test_package_info.py: 9 passed
ruff format --check .: passed (66 files already formatted)
ruff check .: passed
pytest: passed
git diff --check: passed
```

Naechste Quelle:

- `se22` Pyright Docs.

## se22 - Pyright Docs

Quelle:

- Lokal: `..\_research\downloaded_sources\software_engineering\se22_Pyright_Docs.html`
- Original: https://microsoft.github.io/pyright/
- Stand: gelesen am 2026-07-03.

Quellenstatus:

- Die lokale Datei ist nicht die eigentliche Pyright-Dokumentation, sondern nur
  eine Docsify-App-Shell.
- Sichtbar sind: `<div id="app"></div>`, `window.$docsify`, `name: 'Pyright'`,
  `nameLink`, `search`, `loadSidebar`, `loadNavbar`, `auto2top`,
  `docsify.min.js`, das Search-Plugin und Prism-Plugins fuer Python, YAML,
  Bash, JSON und TOML.
- Es gibt lokal keine Markdown-Unterseiten, keine Pyright-CLI-Optionen, keine
  `pyrightconfig.json`-Details und keine Diagnose-/Strictness-Regeln.
- In der Aion-Runtime ist `pyright` nicht installiert
  (`python -m pyright --version` meldet `No module named pyright`).

Gezogene Erkenntnisse:

- Aus dieser Quelle duerfen keine fachlichen Pyright-Typchecker-Regeln
  abgeleitet werden. Sie enthaelt nur den JavaScript-Container, der die echten
  Inhalte im Browser nachladen wuerde.
- Fuer Aions Trainingsdaten ist das trotzdem relevant: Solche SPA-/Docsify-
  Huellen sehen wie HTML-Quellen aus, enthalten aber kaum nutzbaren Text und
  wuerden sonst als Rauschen im Korpus landen.
- Die Quellenpipeline sollte solche Container vor dem allgemeinen
  Laengen-/Qualitaetsscore mit einer klaren technischen Begruendung ablehnen.
  Das ist analog zur bereits vorhandenen Redirect-only-Erkennung.

Umsetzung:

- `aion.sources`:
  - Neuer Helfer `html_app_shell_rejection_reason(...)`.
  - Kurze HTML-Dateien mit `<div id="app"></div>`, Docsify-Script und
    Sidebar-/Navbar-Hinweisen werden als
    `HTML-App-Shell statt Inhalt (Docsify; Inhalt wird per JavaScript geladen)`
    verworfen.
  - Die Ablehnung laeuft vor `too_short` und `too_weak`, damit Reports die
    eigentliche Ursache zeigen.
- `tests/test_sources.py`:
  - Neuer Regressionstest mit Pyright-naher Docsify-Huelle.
  - Der Test prueft, dass die Datei nicht akzeptiert wird und die Reason-Zeile
    `HTML-App-Shell statt Inhalt` sowie `Docsify` enthaelt.
- Dokumentation:
  - `QUELLEN_ERKENNTNISSE.md` und `QUELLEN_ARBEITSLISTE.md` markieren `se22`
    als verarbeitet.

Was bewusst nicht umgesetzt wurde:

- Keine Pyright-Projektkonfiguration. Die lokale Quelle enthaelt keine
  belastbaren Pyright-Konfigurationsdetails.
- Keine neue Pyright-Abhaengigkeit. `pyright` ist lokal nicht installiert, und
  diese Quelle rechtfertigt allein keinen Dependency-Zugriff.
- Kein Ersatz fuer mypy. `se21` bleibt der aktuelle, lokal verifizierte
  Type-Checking-Vertrag.

Auswirkung in GUI/Modell:

- Modellverhalten bleibt unveraendert.
- GUI-Verhalten bleibt unveraendert.
- Quellenaufbereitung wird robuster: reine JavaScript-Dokumentationshuellen
  gelangen nicht mehr als vermeintlicher Text in vorbereitete Trainingskorpora.

Verifikation:

```text
pytest tests\test_sources.py: 23 passed
ruff check src\aion\sources.py tests\test_sources.py: passed
mypy: passed (34 source files)
```

Naechste Quelle:

- `se23` pre-commit Docs.

## se23 - pre-commit Docs

Quelle:

- Lokal: `..\_research\downloaded_sources\software_engineering\se23_pre-commit_Docs.html`
- Original: https://pre-commit.com/
- Stand: gelesen am 2026-07-03.

Quellenstatus:

- Die lokale Datei ist die pre-commit-Dokumentation mit Quickstart,
  Konfigurationsreferenz, Hook-Sprachen, lokalen Hooks, CI-Hinweisen und
  Cache-Hinweisen.
- Belastbar aus der Quelle sind: pre-commit ist ein Framework zum Verwalten
  und Pflegen multi-language Git-Hooks; Hooks werden in
  `.pre-commit-config.yaml` beschrieben.
- Quickstart: `pip install pre-commit`, `pre-commit --version`,
  `.pre-commit-config.yaml`, `pre-commit install` und
  `pre-commit run --all-files`.
- Konfigurationsbausteine: `repos`, `hooks`, `id`, `name`, `entry`,
  `language`, `files`, `stages`, `additional_dependencies`,
  `minimum_pre_commit_version`, `default_stages` und `pass_filenames`.
- Die Quelle beschreibt `repo: local` fuer Hooks, wenn offizielle Hook-Repos
  nicht passen oder lokale Projektkommandos genutzt werden sollen.
- Fuer CI-/Cache-Pfade nennt die Quelle `PRE_COMMIT_HOME`, damit der Cache an
  einen kontrollierten Ort gelegt werden kann.

Gezogene Erkenntnisse:

- Aion hatte bereits eine kleine `AI/.pre-commit-config.yaml`, aber sie lag im
  Unterordner und pinnte Ruff auf `v0.8.6`, waehrend Aion inzwischen Ruff
  `0.15.x` nutzt.
- Fuer Git-Hooks gehoert die Konfiguration an den Git-Root, damit ein Commit
  vom Repository-Root nicht versehentlich ohne Config laeuft.
- Da Aion bewusst eine projektlokale Runtime nutzt, sind lokale system-Hooks
  ueber `AI\python.bat` passender als separate Hook-Umgebungen. Ein Versuch mit
  externer `ruff-pre-commit`-Hook-Umgebung war zusaetzlich langsam und fuer
  Aions lokalen Runtime-Vertrag unnoetig.
- `PRE_COMMIT_HOME` passt zu Aions Projektlokalitaet: Der Standardcache unter
  `$HOME\.cache\pre-commit` war in der Sandbox nicht beschreibbar;
  `AI\.tmp\pre-commit-cache` bleibt im Projekt und ist bereits ignoriert.

Umsetzung:

- Neue Root-Datei `.pre-commit-config.yaml`:
  - `minimum_pre_commit_version: "4.6.0"`.
  - `default_stages: [pre-commit]`.
  - Lokaler Hook `aion-ruff-check`:
    `cmd /c AI\\python.bat -m ruff check AI`.
  - Lokaler Hook `aion-ruff-format`:
    `cmd /c AI\\python.bat -m ruff format --check AI`.
  - Lokaler Hook `aion-mypy`:
    `cmd /c AI\\python.bat -m mypy --config-file AI\\pyproject.toml AI\\src\\aion`.
  - Alle Hooks nutzen `pass_filenames: false`, weil sie projektweite
    Konfigurationschecks ausfuehren.
- Entfernt:
  - Alte `AI/.pre-commit-config.yaml` mit Ruff `v0.8.6`.
- `pyproject.toml`:
  - Dev-Extra und `[dependency-groups].dev` enthalten jetzt
    `pre-commit>=4.6`.
- Lokale Runtime:
  - `pre-commit 4.6.0` wurde in die projektlokale Aion-Python-Runtime
    installiert.
- `tests/test_package_info.py`:
  - Neuer Test prueft Dev-Abhaengigkeit, Root-Konfig, entfernte Unterordner-
    Konfig und die drei lokalen Hook-Kommandos.
- `BEFEHLE.md` und `QUALITAETSREGELN.md`:
  - Dokumentieren `AI\python.bat -m pre_commit install` und
    `AI\python.bat -m pre_commit run --all-files`.
  - Setzen vorher `PRE_COMMIT_HOME` auf `AI\.tmp\pre-commit-cache`.

Was bewusst nicht umgesetzt wurde:

- Kein dauerhafter Git-Hook-Install in `.git/hooks`. Das ist ein lokaler
  Arbeitskopie-Zustand; dokumentiert ist der Befehl, damit der Nutzer ihn
  bewusst aktivieren kann.
- Kein externer `ruff-pre-commit`-Hook im Endstand. Fuer Aions lokale Runtime
  sind lokale Hooks schneller, reproduzierbarer und vermeiden zusaetzliche
  Hook-Umgebungen.
- Kein voller pytest-Lauf als pre-commit-Hook. Die Quelle beschreibt Hooks vor
  jedem Commit; die komplette Testsuite bleibt in den manuellen Checks/CI-
  Pfad, damit Commits nicht unnoetig schwerfaellig werden.

Auswirkung in GUI/Modell:

- Modellverhalten bleibt unveraendert.
- GUI-Verhalten bleibt unveraendert.
- Entwicklungsworkflow ist robuster: Ruff-Check, Ruff-Formatcheck und mypy
  koennen jetzt vor jedem Commit einheitlich ueber pre-commit laufen.

Verifikation:

```text
pre-commit 4.6.0: installiert in lokaler Aion-Runtime
pre_commit validate-config: passed mit PRE_COMMIT_HOME=AI\.tmp\pre-commit-cache
pre_commit run --all-files: ruff check AI passed; ruff format AI passed; mypy AI passed
pytest tests\test_package_info.py: 10 passed
ruff check tests\test_package_info.py: passed
```

Naechste Quelle:

- `se24` Black Docs.

## se24 - Black Docs

Quelle:

- Datei: `_research\downloaded_sources\software_engineering\se24_Black_Docs.html`
- Ursprungs-URL: https://black.readthedocs.io/en/stable/
- Gelesen am: 2026-07-03

Status der Quelle:

- Die lokale Datei enthaelt die Black-Startseite mit Inhaltsverzeichnis und
  zentraler Einordnung des Werkzeugs.
- Nicht in der lokalen Datei enthalten sind die vollstaendigen Unterseiten zu
  jeder einzelnen CLI-Option. Deshalb wurden daraus keine Detailbehauptungen zu
  nicht gelesenen Optionen abgeleitet.

Wichtige Erkenntnisse:

- Black versteht sich als kompromissloser Formatter: Formatierungsdetails
  sollen nicht pro Entwickler oder Code-Review ausgehandelt werden.
- Die Quelle begruendet Black mit Geschwindigkeit, Determinismus und weniger
  Formatierungsdiskussionen.
- Black soll Code-Reviews beschleunigen, weil Formatierungsdiffs klein und
  vorhersehbar bleiben.
- Die Quelle bezeichnet Black als stabil und erwartet keine grossen
  Formatstil-Aenderungen mehr.
- Als Sicherheitsmassnahme prueft Black standardmaessig, ob der neu
  formatierte Code einen gueltigen AST erzeugt, der dem Original effektiv
  entspricht.

Code-Verfeinerung aus dieser Quelle:

- Black ist jetzt echte Dev-Abhaengigkeit in `[project.optional-dependencies]`
  und `[dependency-groups]`.
- `[tool.black]` legt Aions Formatter-Vertrag fest:
  `line-length = 100` und `target-version = ["py314"]`.
- `extend-exclude` schliesst lokale Runtime-, Cache-, Daten-, Log- und
  Modellordner aus, damit Black nicht fremde Site-Packages oder erzeugte
  Artefakte prueft.
- Die lokale Root-`.pre-commit-config.yaml` nutzt jetzt
  `AI\python.bat -m black --config AI\pyproject.toml --check AI` als
  Formatter-Gate.
- Ruff bleibt in der pre-commit-Kette fuer Linting und Importregeln aktiv; der
  fruehere Ruff-Formatter-Hook wurde entfernt, damit es einen klaren
  Formatter-Besitzer gibt.
- `tests/test_package_info.py` prueft Black-Abhaengigkeit, Black-Konfiguration
  und die neue pre-commit-Hook-Zusammensetzung.
- `BEFEHLE.md` und `QUALITAETSREGELN.md` nennen jetzt `python -m black --check .`
  beziehungsweise `python -m black .` als Formatierungsweg.

Bewusst nicht umgesetzt:

- Kein Wechsel des eigentlichen Aion-Modells, Trainingspfads oder der GUI:
  Diese Quelle betrifft Codequalitaet, nicht MoE-Architektur.
- Kein `blackd`-Server und keine Notebook-spezifische Formatierung, weil die
  lokale gelesene Seite nur darauf verlinkt, aber diese Unterseiten nicht
  selbst enthaelt.
- Kein automatisches Formatieren im Git-Hook. Der Hook prueft mit `--check`;
  aktive Formatierung bleibt ein bewusster Entwicklerbefehl.

Auswirkung in GUI/Modell:

- Keine GUI-Aenderung.
- Keine Modell-Aenderung.
- Direkte Auswirkung ist die reproduzierbare Codequalitaetskette vor Commits.

Checks:

- `AI\python.bat -m black --version` bestaetigt Black `26.5.1` in der lokalen
  Runtime.
- `AI\python.bat -m black --config AI\pyproject.toml --check AI`
- `AI\python.bat -m ruff format --check .`
- `AI\python.bat -m ruff check .`
- `AI\python.bat -m mypy`
- `AI\python.bat -m pytest`
- `AI\python.bat -m pre_commit run --all-files`

Naechste Quelle:

- `se25` isort Docs.

## se25 - isort Docs

Quelle:

- Datei: `_research\downloaded_sources\software_engineering\se25_isort_Docs.html`
- Ursprungs-URL: https://pycqa.github.io/isort/
- Gelesen am: 2026-07-03

Status der Quelle:

- Die lokale Datei ist keine technische isort-Dokumentation.
- Sie enthaelt nur eine HTML-Meta-Refresh-Weiterleitung:
  `content="0; URL=https://isort.readthedocs.io/en/latest/"`.
- Der sichtbare Text meldet, dass die isort-Dokumentation umgezogen ist und
  auf `https://isort.readthedocs.io/en/latest/` weiterleitet.

Wichtige Erkenntnisse:

- Aus dieser lokalen Datei duerfen keine Detailregeln zu `profile`, Import-
  Sektionen, Black-Kompatibilitaet oder CLI-Flags abgeleitet werden, weil diese
  Inhalte nicht in der heruntergeladenen Quelle stehen.
- Die vorhandene Grundregel gilt hier besonders: Redirects und Metadatenseiten
  sind keine belastbare Trainings- oder Implementierungsquelle.
- Aion sollte solche Dateien beim Quellenaufbereiten nicht als nutzbaren Text
  akzeptieren, auch wenn sie lang genug wirken koennten.

Code-Verfeinerung aus dieser Quelle:

- Es wurde kein eigener isort-Hook und keine isort-Abhaengigkeit eingebaut.
  Der lokale Inhalt rechtfertigt das nicht.
- `tests/test_sources.py` hat jetzt einen gezielten Regressionstest fuer
  `docs have moved`-Meta-Refresh-Huellen wie die lokale isort-Datei.
- Der Test prueft, dass `prepare_training_sources(...)` diese Quelle mit
  `HTML-Redirect statt Inhalt` verwirft und das Redirect-Ziel im Grund nennt.

Bewusst nicht umgesetzt:

- Kein Download neuer Online-Inhalte in diesem Schritt; der Zyklus verarbeitet
  die lokal vorhandenen `_research`-Quellen.
- Keine isort-Konfiguration auf Basis nicht gelesener neuer ReadTheDocs-Inhalte.
- Keine Aenderung an Ruff/Black/pre-commit, weil `se24` bereits den Formatter
  und `se20` Ruff-Importregeln abgesichert hat.

Auswirkung in GUI/Modell:

- Keine GUI-Aenderung.
- Keine Modell-Aenderung.
- Indirekte Wirkung: Trainingsdaten werden sauberer, weil Redirect-Huellen nicht
  als vermeintlicher Dokumentationsinhalt in Korpora gelangen.

Checks:

- `AI\python.bat -m black --config AI\pyproject.toml --check AI`
- `AI\python.bat -m ruff format --check .`
- `AI\python.bat -m ruff check .`
- `AI\python.bat -m mypy`
- `AI\python.bat -m pytest`
- `AI\python.bat -m pre_commit run --all-files`

Naechste Quelle:

- `se26` Git Book.

## se26 - Git Book

Quelle:

- Datei: `_research\downloaded_sources\software_engineering\se26_Git_Book.html`
- Ursprungs-URL: https://git-scm.com/book/en/v2
- Gelesen am: 2026-07-03

Status der Quelle:

- Die lokale Datei ist die Start- und Inhaltsseite des Pro-Git-Buchs, nicht der
  Volltext aller Unterkapitel.
- Sie nennt das Pro-Git-Buch als vollstaendiges Buch von Scott Chacon und Ben
  Straub, unter Creative-Commons-Lizenz.
- Sie verweist darauf, dass die Version mit Korrekturen und Ergaenzungen vieler
  Contributors gepflegt wird und die Quelle auf GitHub liegt.
- Das Inhaltsverzeichnis zeigt als zentrale Kapitel: Getting Started, Git
  Basics, Git Branching, Git on the Server, Distributed Git, GitHub, Git Tools,
  Customizing Git, Git and Other Systems, Git Internals und Appendix C: Git
  Commands.

Wichtige Erkenntnisse:

- Git ist fuer Aion nicht nur ein Speicherort fuer Dateien, sondern die
  nachvollziehbare Projektgeschichte: Repository, aufgezeichnete Aenderungen,
  Commit-Historie, Remotes und Branches sind zentrale Begriffe der Quelle.
- Die lokale Seite zeigt Branching und Distributed Git als eigene Themen, aber
  die detaillierte Branch-Mechanik kommt erst in der naechsten Quelle `se27`.
- Fuer Aion ist in diesem Schritt deshalb eine ehrliche Diagnose sinnvoller als
  ein automatischer Git-Workflow: Der Nutzer soll im Doctor/GUI-Status sehen,
  aus welchem Checkout, Branch und Commit die lokale KI gerade laeuft.

Code-Verfeinerung aus dieser Quelle:

- Neues Modul `aion.git_support`:
  - `GitRepositoryInfo` beschreibt Repository-Root, Branch, Commit, Upstream
    und Arbeitsbaumstatus.
  - `git_repository_info(...)` ruft Git nur lesend und ohne Shell auf:
    `rev-parse --show-toplevel`, `rev-parse --abbrev-ref HEAD`,
    `rev-parse --short HEAD` und `status --porcelain=v1 --branch`.
  - `parse_git_status_porcelain(...)` zaehlt staged, unstaged und untracked
    Dateien.
  - `format_git_repository_summary(...)` formatiert die Diagnose fuer CLI und
    GUI.
- `aion doctor` gibt jetzt eine `Git Repository:`-Sektion aus.
- Der GUI-Status-Tab zeigt dieselbe Git-Diagnose zusammen mit Runtime-,
  Hardware-, OpenVINO-, uv- und pip-Hinweisen.
- Tests sichern Parser, read-only-Kommandoliste, Fehlerfall ohne Repository und
  formatierte Ausgabe.

Bewusst nicht umgesetzt:

- Keine automatischen Git-Aktionen wie `add`, `commit`, `pull`, `push`, `reset`
  oder Branch-Erstellung. Die Quelle begruendet Diagnose und Nachvollziehbarkeit,
  aber diese lokale Startseite beschreibt keinen Aion-spezifischen
  Automationsworkflow.
- Keine detaillierte Branching-Logik. Die naechste Quelle `se27` behandelt
  Branches gezielt.
- Keine Netzwerkabfrage zu Remotes. Die Diagnose nutzt nur lokale Git-Metadaten.

Auswirkung in GUI/Modell:

- GUI: Status-Tab zeigt die neue `Git Repository:`-Sektion.
- CLI: `aion doctor` zeigt die neue `Git Repository:`-Sektion.
- Modell/Training: keine Architektur- oder Trainingsaenderung. Die Wirkung ist
  Reproduzierbarkeit und bessere Nachvollziehbarkeit lokaler Runs.

Checks:

- `AI\python.bat -m black --config AI\pyproject.toml --check AI`
- `AI\python.bat -m ruff format --check .`
- `AI\python.bat -m ruff check .`
- `AI\python.bat -m mypy`
- `AI\python.bat -m pytest`
- `AI\python.bat -m pre_commit run --all-files`

Naechste Quelle:

- `se27` Git Branching.

## se27 - Git Branching

Quelle:

- Datei: `_research\downloaded_sources\software_engineering\se27_Git_Branching.html`
- Ursprungs-URL: https://git-scm.com/book/en/v2/Git-Branching-Branches-in-a-Nutshell
- Gelesen am: 2026-07-03

Status der Quelle:

- Die lokale Datei enthaelt die Pro-Git-Unterseite `3.1 Git Branching -
  Branches in a Nutshell`.
- Sie ist keine reine Inhaltsseite, sondern beschreibt die grundlegende
  Branch-Mechanik mit Beispielen und den Befehlen `git branch`, `git checkout`,
  `git log --oneline --decorate --graph --all` und neueren `git switch`-
  Varianten.

Wichtige Erkenntnisse:

- Branching bedeutet, von der Hauptentwicklungslinie abzuweichen und isoliert
  weiterzuarbeiten.
- Git-Branches sind sehr leichtgewichtig: ein Branch ist ein beweglicher Zeiger
  auf einen Commit.
- Git speichert Commits als Snapshot-Objekte mit Parent-Zeigern, nicht als reine
  Patch-Serie.
- `HEAD` ist in Git ein spezieller Zeiger auf den aktuell ausgecheckten lokalen
  Branch.
- `git branch <name>` erstellt nur einen neuen Branch-Zeiger; es wechselt nicht
  automatisch auf diesen Branch.
- Branchwechsel bewegen `HEAD` und koennen Dateien im Arbeitsbaum aendern. Wenn
  Git nicht sauber wechseln kann, laesst es den Wechsel nicht zu.
- Fuer divergierende Historien nennt die Quelle
  `git log --oneline --decorate --graph --all`, weil normale Log-Ausgaben nicht
  automatisch alle Branches zeigen.
- Ab Git 2.23 kann `git switch` fuer Branchwechsel genutzt werden; das ist aber
  fuer Aion-Diagnose nur Kontext, kein Anlass fuer automatische Branchwechsel.

Code-Verfeinerung aus dieser Quelle:

- `aion.git_support` modelliert Branches jetzt explizit als
  `GitBranchPointer(name, commit, is_head)`.
- `parse_git_branch_pointers(...)` liest die Ausgabe von
  `git branch --format=%(HEAD)|%(refname:short)|%(objectname:short)`.
- `GitRepositoryInfo` enthaelt nun:
  - `detached_head`
  - `local_branches`
  - `head_branch`
- `format_git_repository_summary(...)` zeigt jetzt:
  - `HEAD: <branch> -> <commit>` oder `HEAD: detached -> <commit>`
  - `Detached HEAD: ja/nein`
  - Anzahl lokaler Branches
  - kompakte `Branch-Zeiger`-Liste, zum Beispiel `*master@abc1234`.
- Die Diagnose bleibt read-only und fuehrt keine Branchwechsel, Commits oder
  Reset-/Checkout-Operationen aus.

Bewusst nicht umgesetzt:

- Kein automatisches `git switch`, `git checkout`, `git branch`, `merge` oder
  `rebase`, weil die Quelle Branching erklaert, aber Aion nicht eigenmaechtig
  den Arbeitsbaum veraendern soll.
- Kein grafischer Commit-Graph in der GUI. Die Quelle empfiehlt den Graphen als
  Kommandozeilenansicht; fuer Aion reicht in diesem Schritt die kompakte
  Diagnose.
- Keine Remote-Branch-Analyse. Diese wird in spaeteren Git-/CI-Quellen besser
  behandelt.

Auswirkung in GUI/Modell:

- GUI: Die bestehende `Git Repository:`-Sektion im Status-Tab zeigt jetzt auch
  HEAD, Detached-HEAD und lokale Branch-Zeiger.
- CLI: `aion doctor` zeigt dieselben Branch-Details.
- Modell/Training: keine Architektur- oder Trainingsaenderung; die Verbesserung
  dient Reproduzierbarkeit und sicherer Projektzustandsdiagnose.

Checks:

- `AI\python.bat -m black --config AI\pyproject.toml --check AI`
- `AI\python.bat -m ruff format --check .`
- `AI\python.bat -m ruff check .`
- `AI\python.bat -m mypy`
- `AI\python.bat -m pytest`
- `AI\python.bat -m pre_commit run --all-files`
- `AI\python.bat -m aion.cli doctor` zeigt HEAD/Branch-Zeiger.

Naechste Quelle:

- `se28` GitHub Actions Python.

## se28 - GitHub Actions Python

Quelle:

- Datei: `_research\downloaded_sources\software_engineering\se28_GitHub_Actions_Python.html`
- Ursprungs-URL: https://docs.github.com/en/actions/how-tos/use-cases-and-examples/building-and-testing/building-and-testing-python
- Gelesen am: 2026-07-03

Status der Quelle:

- Die lokale Datei enthaelt die GitHub-Docs-Unterseite `Building and testing
  Python`.
- Die Quelle ist eine praxisnahe CI-Anleitung fuer Python-Projekte, nicht eine
  Modell-, MoE- oder Trainingsarchitekturquelle.

Wichtige Erkenntnisse:

- Python-CI-Workflows liegen in `.github/workflows` und koennen fuer Pushes und
  Pull Requests laufen.
- GitHub-hosted Runner bringen eine Tool-Cache-Umgebung mit, aber die Quelle
  empfiehlt trotzdem `actions/setup-python`, damit die Python-Version explizit
  und reproduzierbar ist.
- `actions/setup-python` kann konkrete Python-Versionen oder Matrix-Werte
  setzen; die Quelle zeigt auch mehrere Python-Versionen als Matrix.
- Nach dem Checkout sollen Dependencies per pip installiert werden. Die Quelle
  nennt ein Upgrade von `pip`, `setuptools` und `wheel` sowie Installation aus
  Projektdateien als typische Schritte.
- Dependency-Caching ist ein offizieller Beschleunigungspfad fuer Workflows.
- Tests sollen dieselben Kommandos nutzen, die lokal verwendet werden.
- Fuer pytest empfiehlt die Quelle JUnit-Ausgabe, damit Testergebnisse als
  maschinenlesbare Artefakte erhalten bleiben.
- `actions/upload-artifact` kann Testdaten wie JUnit-Ergebnisse sichern; mit
  `if: always()` laeuft der Upload auch nach Testfehlschlaegen.
- Die Quelle zeigt Ruff als Lint-/Format-Werkzeug im CI-Kontext.
- Publishing nach PyPI ist ein eigener, release-bezogener Workflow und gehoert
  nicht in Aions aktuellen Push-/PR-Testworkflow.

Code-Verfeinerung aus dieser Quelle:

- Root-Workflow `.github/workflows/python.yml` wurde auf einen expliziteren
  Python-CI-Vertrag gehoben:
  - `permissions: contents: read` fuer minimal noetige Repository-Leserechte.
  - Jobname mit Matrix-Werten fuer Python-Version und Runner.
  - Matrix-Struktur mit `os: [windows-latest]` und `python-version: ["3.14"]`.
  - `actions/checkout@v6` passend zur lokalen GitHub-Docs-Quelle.
  - `actions/setup-python@v5` mit `python-version: ${{ matrix.python-version }}`.
  - pip-Cache ueber `cache: pip` und `cache-dependency-path: AI/pyproject.toml`.
  - Python-Versionsausgabe als schneller Runner-/Setup-Nachweis.
  - Dependency-Installation mit `pip`, `setuptools`, `wheel` und editable
    Projektinstallation inklusive Dev-Abhaengigkeiten.
  - CI-Gates fuer `black --check`, `ruff format --check`, `ruff check`,
    `mypy` und `pytest`.
  - pytest schreibt JUnit-Ergebnisse nach `AI/junit`.
  - `actions/upload-artifact@v4` archiviert die JUnit-Datei mit
    `if: ${{ always() }}`, damit auch fehlschlagende Testlaeufe auswertbar
    bleiben.

Bewusst nicht umgesetzt:

- Keine Ubuntu-/macOS-Matrix, obwohl die Quelle Matrix-Varianten zeigt. Aion ist
  aktuell stark auf die lokale Windows/XPU-Entwicklungsumgebung ausgerichtet;
  die Matrix-Struktur ist vorbereitet, aber der erste harte CI-Vertrag bleibt
  beim bestehenden Windows-Runner.
- Keine PyPI-Publishing-Action. Die Quelle beschreibt Publishing separat fuer
  Releases; Aion ist lokal noch kein freizugebendes Python-Paket.
- Keine Installation echter Hardware-/GPU-Runtimes im CI. Der Workflow prueft
  Codequalitaet und CPU-kompatible Tests, nicht lokale Intel-XPU/OpenVINO-
  Hardware.

Auswirkung in GUI/Modell:

- GUI: keine direkte UI-Aenderung.
- CLI/CI: Pull Requests und Pushes laufen durch denselben strengen
  Qualitaetspfad wie lokal: Format, Lint, Typpruefung und Tests.
- Modell/Training: keine Architektur- oder Trainingsaenderung. Der Nutzen ist
  reproduzierbare Projektqualitaet, bevor weitere MoE-, Tokenizer- oder
  Langkontext-Aenderungen wachsen.

Checks:

- `AI\python.bat -m black --config AI\pyproject.toml --check AI`
- `AI\python.bat -m ruff format --check .`
- `AI\python.bat -m ruff check .`
- `AI\python.bat -m mypy`
- `AI\python.bat -m pytest`
- `AI\python.bat -m pre_commit run --all-files`
- `AI\python.bat -m aion.cli doctor`

Naechste Quelle:

- `se29` GitHub Actions Workflow Syntax.

## se29 - GitHub Actions Workflow Syntax

Quelle:

- Datei: `_research\downloaded_sources\software_engineering\se29_GitHub_Actions_Workflow_Syntax.html`
- Ursprungs-URL: https://docs.github.com/en/actions/writing-workflows/workflow-syntax-for-github-actions
- Gelesen am: 2026-07-03

Status der Quelle:

- Die lokale Datei enthaelt die GitHub-Docs-Referenz `Workflow syntax for
  GitHub Actions`.
- Die Quelle ist eine Syntax- und Referenzquelle fuer Workflow-YAML, nicht eine
  Python-, MoE- oder Modellarchitekturquelle.

Wichtige Erkenntnisse:

- Workflow-Dateien muessen YAML-Dateien mit `.yml` oder `.yaml` unter
  `.github/workflows` sein.
- `name` benennt den Workflow; `run-name` benennt einzelne Workflow-Runs und
  kann Ausdruecke aus dem `github`- und `inputs`-Kontext enthalten.
- `on` definiert Trigger. Mehrere Events werden getrennt konfiguriert, wenn
  einzelne Events Filter oder Typen haben.
- `workflow_dispatch` erlaubt manuelle Starts eines Workflows.
- `push` und `pull_request` koennen ueber `paths` oder `paths-ignore` nach
  geaenderten Dateien gefiltert werden. Die Reihenfolge von negativen und
  positiven Patterns ist relevant.
- Werden Branch- und Pfadfilter kombiniert, muessen beide Filter erfuellt sein.
- `permissions` begrenzt die Rechte des `GITHUB_TOKEN`; fuer Aions CI reicht
  Repository-Lesezugriff.
- `concurrency` stellt sicher, dass nur ein Workflow oder Job derselben Gruppe
  gleichzeitig laeuft; mit `cancel-in-progress: true` werden laufende aeltere
  Runs derselben Gruppe abgebrochen.
- `defaults.run` kann Standard-Shell und Arbeitsverzeichnis fuer alle `run`-
  Schritte setzen; spezifischere Defaults ueberschreiben allgemeinere.
- `jobs.<job_id>.timeout-minutes` begrenzt die Laufzeit eines Jobs; der
  Standard liegt laut Quelle bei 360 Minuten.
- `strategy.matrix` erzeugt Jobvarianten und macht Matrixwerte ueber den
  `matrix`-Kontext verfuegbar.

Code-Verfeinerung aus dieser Quelle:

- `.github/workflows/python.yml` wurde syntaxbewusst verfeinert:
  - `run-name: Python CI for ${{ github.ref_name }} by @${{ github.actor }}`.
  - `workflow_dispatch` fuer manuelle CI-Laeufe.
  - `paths`-Filter fuer `push` und `pull_request`, beschraenkt auf:
    `.github/workflows/python.yml`, `.pre-commit-config.yaml` und `AI/**`.
  - Workflow-weite `concurrency` mit Gruppe
    `${{ github.workflow }}-${{ github.ref }}` und
    `cancel-in-progress: true`.
  - Workflow-weite `defaults.run` mit `shell: pwsh` und
    `working-directory: AI`.
  - `jobs.test.timeout-minutes: 30`, damit haengende CI-Laeufe nicht bis zum
    GitHub-Default weiterlaufen.
  - Der vorherige job-lokale `working-directory`-Default wurde entfernt, weil
    der Workflow-weite Default denselben Vertrag zentraler ausdrueckt.
- `tests/test_package_info.py` enthaelt jetzt
  `test_github_actions_python_workflow_matches_ci_contract(...)`, damit
  Run-Name, manuelle Trigger, Pfadfilter, Minimalrechte, Concurrency, Run-
  Defaults, Timeout, Matrix, pip-Cache und JUnit-Artefakt erhalten bleiben.

Bewusst nicht umgesetzt:

- Keine Services, Container oder Reusable-Workflow-Jobs. Die Quelle beschreibt
  diese Syntax, aber Aions aktueller CI-Vertrag braucht nur Python-Qualitaets-
  gates.
- Keine Branch-Filter. In diesem lokalen Projekt ist der wichtige Filter die
  Dateiebene; Branch-Namen sollen vorerst nicht versehentlich CI-Laeufe
  verhindern.
- Keine negativen `paths`-Patterns. Die Quelle warnt, dass Reihenfolge und
  `!`-Patterns wichtig sind; fuer Aion ist eine einfache positive Include-Liste
  transparenter.
- Keine hoehere Matrixbreite. Die Matrix-Struktur bleibt vorbereitet, aber
  weitere Runner/Python-Versionen werden erst sinnvoll, wenn externe
  Hardware-/Dependency-Pfade dafuer tragfaehig sind.

Auswirkung in GUI/Modell:

- GUI: keine direkte UI-Aenderung.
- CLI/CI: Workflow-Runs sind besser benannt, manuell startbar, auf relevante
  Pfade beschraenkt, brechen veraltete parallele Runs ab, nutzen ein zentrales
  Arbeitsverzeichnis und haben ein klares Timeout.
- Modell/Training: keine Architektur- oder Trainingsaenderung. Die Verbesserung
  macht die Entwicklungs- und Review-Schleife stabiler.

Checks:

- `AI\python.bat -m black --config AI\pyproject.toml --check AI`
- `AI\python.bat -m ruff format --check .`
- `AI\python.bat -m ruff check .`
- `AI\python.bat -m mypy`
- `AI\python.bat -m pytest`
- `AI\python.bat -m pre_commit run --all-files`
- `AI\python.bat -m aion.cli doctor`

Naechste Quelle:

- `se30` GitHub gitignore Python.

## se30 - GitHub gitignore Python

Quelle:

- Datei: `_research\downloaded_sources\software_engineering\se30_GitHub_gitignore_Python.html`
- Ursprungs-URL: https://github.com/github/gitignore/blob/main/Python.gitignore
- Gelesen am: 2026-07-03

Status der Quelle:

- Die lokale Datei enthaelt die GitHub-Seite fuer `github/gitignore` und darin
  die eingebetteten `rawLines` der Datei `Python.gitignore`.
- Die Quelle ist eine Ignorierregel-Vorlage fuer Python-Projekte, keine
  Modell-, Trainings- oder GUI-Quelle.

Wichtige Erkenntnisse:

- Python-Projekte sollen Bytecode- und Optimierungsartefakte ignorieren:
  `__pycache__/`, `*.py[codz]` und `*$py.class`.
- Native C-Extension-Ausgaben wie `*.so` gehoeren nicht in Git.
- Distribution-/Packaging-Ausgaben wie `.eggs/`, `build/`, `dist/`, `wheels/`,
  `share/python-wheels/`, `*.egg-info/`, `.installed.cfg`, `*.egg` und
  `MANIFEST` sind erzeugte Artefakte.
- PyInstaller kann `*.manifest` und `*.spec` erzeugen.
- Test- und Coverage-Ausgaben umfassen unter anderem `.tox/`, `.nox/`,
  `.coverage*`, `.cache`, `nosetests.xml`, `coverage.xml`, `*.cover`,
  `*.py.cover`, `*.lcov`, `.hypothesis/`, `.pytest_cache/` und `cover/`.
- Notebook-/REPL-State wie `.ipynb_checkpoints/`, `profile_default/` und
  `ipython_config.py` ist lokaler Zustand.
- Moderne Python-Toolchains haben eigene lokale Artefakte:
  `.pdm-python`, `.pdm-build/`, `.pixi/*` mit Ausnahme
  `!.pixi/config.toml`, und `__pypackages__/`.
- Die Quelle kommentiert Lockfiles wie `Pipfile.lock`, `uv.lock`,
  `poetry.lock`, `pdm.lock` und `pixi.lock` bewusst aus, weil sie fuer
  Anwendungen und binaere Pakete oft reproduzierbar eingecheckt werden sollen.
- Typechecker-/Analyse-Tools erzeugen Caches oder State-Dateien:
  `.mypy_cache/`, `.dmypy.json`, `dmypy.json`, `.pyre/`, `.pytype/` und
  `cython_debug/`.
- Lokale Umgebungen und Secret-Dateien wie `.env`, `.envrc`, `.venv`, `env/`,
  `venv/`, `ENV/`, `env.bak/` und `venv.bak/` gehoeren nicht ins Repository.

Code-/Datei-Verfeinerung aus dieser Quelle:

- Der Root-`.gitignore` wurde um fehlende Python-Standardmuster erweitert:
  - Bytecode/C-Extension: `*.py[codz]`, `*$py.class`, `*.so`.
  - Packaging: `.Python`, `.eggs/`, `.installed.cfg`, `*.egg`, `MANIFEST`,
    `develop-eggs/`, `downloads/`, `eggs/`, `lib/`, `lib64/`, `parts/`,
    `sdist/`, `var/`, `wheels/`, `share/python-wheels/`.
  - PyInstaller/Installer: `*.manifest`, `*.spec`, `pip-log.txt`,
    `pip-delete-this-directory.txt`.
  - Test/Coverage: `.tox/`, `.nox/`, `.hypothesis/`, `.cache/`, `cover/`,
    `nosetests.xml`, `*.cover`, `*.py.cover`, `*.lcov`.
  - Notebook/IPython: `.ipynb_checkpoints/`, `profile_default/`,
    `ipython_config.py`.
  - Tooling: `__pypackages__/`, `.pdm-python`, `.pdm-build/`, `.pixi/*`,
    `!.pixi/config.toml`, `.dmypy.json`, `dmypy.json`, `.pyre/`, `.pytype/`,
    `cython_debug/`.
  - Umgebungen: `ENV/`, `env.bak/`, `venv.bak/`, `.envrc`.
  - Service-/Framework-State aus der Vorlage: `instance/`,
    `.webassets-cache/`, `.scrapy/`, `docs/_build/`, Celery-/Redis-/
    RabbitMQ-State und `.abstra/`.
- Aion-spezifisch wurde `junit/` ergaenzt, damit die durch `se28`/`se29`
  eingefuehrten lokalen JUnit-Testresultate liegen bleiben koennen, ohne im Git
  aufzutauchen.
- `tests/test_package_info.py` enthaelt jetzt
  `test_root_gitignore_matches_python_and_aion_artifact_contract(...)`, das die
  wichtigsten Python- und Aion-Ignorierregeln sowie die Ausnahme
  `!AI/data/sample.txt` absichert.

Bewusst nicht umgesetzt:

- Keine Lockfiles wie `uv.lock`, `poetry.lock`, `pdm.lock` oder `pixi.lock`
  wurden ignoriert. Die Quelle empfiehlt hier gerade keinen pauschalen Ignore,
  weil Lockfiles fuer reproduzierbare Anwendungen wichtig sein koennen.
- Keine Loeschaktion fuer bestehende Test-, Smoke-, Modell- oder Datenartefakte.
  Die Regel ist weiterhin: Artefakte liegen lassen, aber sauber ignorieren.
- Kein Unterordner-`AI/.gitignore`, weil der Root-`.gitignore` bereits die
  projektweiten Aion-Pfade kontrolliert und Git dadurch einheitlich bleibt.

Auswirkung in GUI/Modell:

- GUI: keine direkte UI-Aenderung.
- CLI/Git: `git status` bleibt sauberer, wenn lokale Tests, JUnit-Ausgaben,
  Notebook-State, Tool-Caches, Smoke-Runs, Modelle oder Trainingsdaten
  entstehen.
- Modell/Training: keine Architektur- oder Trainingsaenderung. Die Verbesserung
  schuetzt Repository-Hygiene und verhindert, dass grosse oder lokale
  Artefakte versehentlich committed werden.

Checks:

- `AI\python.bat -m black --config AI\pyproject.toml --check AI`
- `AI\python.bat -m ruff format --check .`
- `AI\python.bat -m ruff check .`
- `AI\python.bat -m mypy`
- `AI\python.bat -m pytest`
- `AI\python.bat -m pre_commit run --all-files`
- `AI\python.bat -m aion.cli doctor`
- `git check-ignore -v` fuer JUnit-, `.tmp`-Smoke- und Modellartefakte.

Naechste Quelle:

- `se31` Conventional Commits.

## se31 - Conventional Commits

Quelle:

- Lokal: `..\_research\downloaded_sources\software_engineering\se31_Conventional_Commits.html`
- Original: `https://www.conventionalcommits.org/en/v1.0.0/`

Kurzreview der Quelle:

Die Quelle ist die Spezifikation Conventional Commits 1.0.0. Sie beschreibt eine
leichtgewichtige Konvention auf Git-Commit-Messages, die sowohl fuer Menschen als
auch fuer Tools lesbar ist. Das Pflichtformat ist
`<type>[optional scope][!]: <description>`. Danach koennen Body und Footer folgen,
jeweils nach einer Leerzeile.

Wichtige Erkenntnisse:

- `fix:` beschreibt einen Bugfix und korreliert mit einem SemVer-Patch.
- `feat:` beschreibt eine neue Funktion und korreliert mit einem SemVer-Minor.
- Breaking Changes werden entweder mit `!` direkt vor `:` oder mit einem Footer
  `BREAKING CHANGE:` markiert und korrelieren mit SemVer-Major.
- `BREAKING-CHANGE` ist als Footer-Token synonym zu `BREAKING CHANGE`.
- Andere Typen wie `build`, `chore`, `ci`, `docs`, `style`, `refactor`, `perf`
  und `test` sind erlaubt, haben aber ohne Breaking-Marker keinen impliziten
  SemVer-Impakt.
- Ein Scope kann in Klammern nach dem Typ stehen, z.B. `feat(parser):`.
- Die Beschreibung muss direkt nach Doppelpunkt und Leerzeichen folgen.
- Body und Footer duerfen erst nach einer Leerzeile beginnen.
- Implementierungen sollen die Conventional-Commit-Bausteine nicht
  case-sensitiv behandeln, mit Ausnahme des gross geschriebenen
  `BREAKING CHANGE`.
- Der Nutzen liegt in maschinenlesbarer Historie, automatisierbaren Changelogs,
  SemVer-Bump-Ermittlung, besserer Teamkommunikation und leichterer
  Beitragspflege.

Code-/Datei-Verfeinerung aus dieser Quelle:

- Neues Modul `src/aion/conventional_commits.py`:
  - parst Header mit Typ, optionalem Scope, optionalem Breaking-`!` und
    Beschreibung.
  - normalisiert Typen case-insensitiv auf Kleinschreibung.
  - toleriert ein fuehrendes UTF-8-BOM in Commit-Message-Dateien, wie es
    PowerShell-Testdateien erzeugen koennen.
  - erkennt `BREAKING CHANGE:` und `BREAKING-CHANGE:` als Breaking Footer.
  - berechnet SemVer-Impact als `major`, `minor`, `patch` oder `none`.
  - formatiert eine kurze deutschsprachige Pruefzusammenfassung fuer CLI/Hooks.
- Neuer CLI-Befehl:
  - `aion check-commit-message <message_file>`
  - liest die von Git uebergebene Commit-Message-Datei.
  - beendet gueltige Messages mit Exitcode 0 und ungueltige mit Exitcode 2.
  - gibt bei Fehlern das geforderte Format und Beispiele aus.
- Root-`.pre-commit-config.yaml`:
  - neuer lokaler Hook `aion-conventional-commit`.
  - Hook-Stage `commit-msg`, damit die Regel beim Commit greift und nicht nur
    bei Datei-Pre-Commit-Checks.
- Tests:
  - `tests/test_conventional_commits.py` deckt `feat`, `fix`, Breaking-`!`,
    Breaking-Footer, Footer-Parsing, case-insensitive Typen, ungueltige Messages
    und die CLI-Zusammenfassung ab.
  - `tests/test_cli_parser.py` prueft den neuen CLI-Unterbefehl.
  - `tests/test_package_info.py` prueft, dass die pre-commit-Konfiguration den
    Commit-Message-Hook enthaelt.

Bewusst nicht umgesetzt:

- Kein automatisches Commit-Rewriting. Aion prueft Messages, veraendert sie aber
  nicht still.
- Kein eigener Release-/Changelog-Generator aus dieser Quelle. Die Quelle
  motiviert das, aber die passende direkte Folgequelle ist `se32` Semantic
  Versioning und danach `se33` Keep a Changelog.
- Keine Einschraenkung auf nur `feat` und `fix`: die Spezifikation erlaubt
  weitere Typen ausdruecklich.
- Keine harte Ablehnung von `Feat(...)`: die Spezifikation verlangt
  case-insensitive Behandlung der Bausteine; Aion normalisiert intern.

Auswirkung in GUI/Modell:

- GUI: keine direkte UI-Aenderung.
- CLI/Git: Commit-Messages werden lokal maschinenlesbar validiert. Dadurch kann
  die Historie spaeter fuer Changelog, Release-Notes und SemVer-Automation
  genutzt werden.
- Modell/Training: keine Architektur- oder Trainingsaenderung. Die Verbesserung
  betrifft die wissenschaftlich nachvollziehbare Entwicklungshygiene.

Checks:

- `AI\python.bat -m black --config AI\pyproject.toml --check AI`
- `AI\python.bat -m ruff format --check .`
- `AI\python.bat -m ruff check .`
- `AI\python.bat -m mypy`
- `AI\python.bat -m pytest`
- `AI\python.bat -m pre_commit run --all-files`
- `AI\python.bat -m pre_commit run aion-conventional-commit --hook-stage commit-msg --commit-msg-filename AI\.tmp\se31\commit-msg.txt`
- `AI\python.bat -m aion.cli doctor`
- `git diff --check`

Naechste Quelle:

- `se32` Semantic Versioning.

## se32 - Semantic Versioning

Quelle:

- Lokal: `..\_research\downloaded_sources\software_engineering\se32_Semantic_Versioning.html`
- Original: `https://semver.org/`

Kurzreview der Quelle:

Die Quelle ist die Spezifikation Semantic Versioning 2.0.0. Sie definiert, wie
Versionsnummern Bedeutung ueber die oeffentliche API transportieren: inkompatible
API-Aenderungen, rueckwaerts-kompatible neue Funktionalitaet und
rueckwaerts-kompatible Bugfixes sollen jeweils unterschiedlich sichtbar werden.

Wichtige Erkenntnisse:

- Ein SemVer-Kern hat die Form `MAJOR.MINOR.PATCH`.
- `MAJOR`, `MINOR` und `PATCH` sind nicht-negative Integer ohne fuehrende
  Nullen.
- Bereits veroeffentlichte Versionen duerfen nicht nachtraeglich veraendert
  werden; Aenderungen muessen als neue Version erscheinen.
- Major `0.y.z` steht fuer initiale Entwicklung; die oeffentliche API gilt in
  dieser Phase nicht als stabil.
- Patch wird fuer rueckwaerts-kompatible Bugfixes erhoeht.
- Minor wird fuer rueckwaerts-kompatible Funktionalitaet oder Deprecations
  erhoeht; Patch wird dabei auf `0` gesetzt.
- Major wird fuer inkompatible API-Aenderungen erhoeht; Minor und Patch werden
  dabei auf `0` gesetzt.
- Prerelease-Versionen werden mit `-` und punktgetrennten Identifikatoren
  angehaengt, z.B. `1.0.0-alpha.1`. Sie haben niedrigere Precedence als die
  zugehoerige normale Version.
- Build-Metadata wird mit `+` angehaengt, z.B. `1.0.0+20130313144700`, und wird
  bei Precedence-Vergleichen ignoriert.
- Precedence vergleicht zuerst Major, Minor, Patch numerisch, dann
  Prerelease-Identifikatoren von links nach rechts. Numerische
  Prerelease-Identifikatoren haben niedrigere Precedence als nicht-numerische.

Code-/Datei-Verfeinerung aus dieser Quelle:

- Neues Modul `src/aion/semver.py`:
  - `parse_semantic_version(...)` validiert SemVer 2.0.0 inklusive
    Prerelease-/Build-Identifikatoren und fuehrender-Nullen-Regel.
  - `compare_semantic_versions(...)` implementiert Precedence, ignoriert dabei
    Build-Metadata und behandelt Prerelease-Versionen niedriger als normale
    Versionen.
  - `bump_semantic_version(...)` bildet `major`, `minor`, `patch` und `none` auf
    die naechste normale Version ab und setzt nach Major/Minor-Bumps die
    niedrigeren Felder gemaess Spezifikation zurueck.
  - `format_semantic_version_summary(...)` formatiert eine kompakte Diagnose mit
    Major/Minor/Patch, Prerelease, Build und `initial-development`.
- `src/aion/conventional_commits.py` nutzt jetzt denselben `SemVerImpact`-Typ
  aus `aion.semver`. Dadurch sind `se31` Commit-Impacts direkt mit SemVer-Bumps
  verknuepfbar.
- `src/aion/package_info.py` erweitert den Doctor-Block:
  - `Import-SemVer: ...`
  - `Distribution-SemVer: ...`
  - Aions aktuelle `0.1.0` wird sichtbar als SemVer-konform und als
    `initial-development=ja` markiert.
- Tests:
  - `tests/test_semver.py` deckt gueltige Versionen, ungueltige Versionen,
    fuehrende Nullen, Prerelease-/Build-Regeln, Precedence-Reihenfolge,
    ignorierte Build-Metadata, Bumps und Conventional-Commit-Impacts ab.
  - `tests/test_package_info.py` prueft, dass `pyproject.toml`/`__version__`
    SemVer-konform sind und der Doctor die SemVer-Diagnose ausgibt.

Bewusst nicht umgesetzt:

- Keine automatische Release-Erstellung und kein Changelog-Generator. Das folgt
  sinnvoll erst nach `se33` Keep a Changelog.
- Keine automatische Aenderung von `__version__`. Versionen sollen nicht still
  erhoeht werden, sondern aus einem bewussten Release-Schritt entstehen.
- Keine PEP-440-Konvertierung. Die Quelle beschreibt SemVer 2.0.0; Python-
  Packaging-Kompatibilitaet wird bei Bedarf separat gegen Packaging-Quellen
  behandelt.
- Keine Annahme, dass `0.y.z` stabil ist. Die Doctor-Ausgabe markiert diese
  Phase ausdruecklich als initiale Entwicklung.

Auswirkung in GUI/Modell:

- GUI: keine direkte UI-Aenderung.
- CLI/Doctor: `aion doctor` zeigt jetzt, ob Import- und Distribution-Version
  SemVer-konform sind und ob Aion noch in der initialen 0.y.z-Phase liegt.
- Git/Release-Prozess: Die in `se31` eingefuehrten Conventional-Commit-Impacts
  koennen jetzt mit einer echten SemVer-Bump-Funktion verbunden werden.
- Modell/Training: keine Architektur- oder Trainingsaenderung. Die Verbesserung
  betrifft Release-Nachvollziehbarkeit und API-Kommunikation.

Checks:

- `AI\python.bat -m pytest tests\test_semver.py tests\test_conventional_commits.py tests\test_package_info.py`
- `AI\python.bat -m black --config AI\pyproject.toml --check AI`
- `AI\python.bat -m ruff format --check .`
- `AI\python.bat -m ruff check .`
- `AI\python.bat -m mypy`
- `AI\python.bat -m pytest`
- `AI\python.bat -m pre_commit run --all-files`
- `AI\python.bat -m aion.cli doctor`
- `git diff --check`

Naechste Quelle:

- `se33` Keep a Changelog.

## se33 - Keep a Changelog

Quelle:

- Lokal: `..\_research\downloaded_sources\software_engineering\se33_Keep_a_Changelog.html`
- Original: `https://keepachangelog.com/en/1.1.0/`

Kurzreview der Quelle:

Die Quelle beschreibt Changelogs als Datei fuer Menschen, nicht fuer Maschinen.
Ein guter Changelog ist keine rohe Commit-Historie, sondern eine kuratierte,
chronologisch geordnete Liste bemerkenswerter Aenderungen pro Version.

Wichtige Erkenntnisse:

- Die empfohlene Datei heisst `CHANGELOG.md`, weil Nutzer sie schnell finden.
- Changelogs sind fuer Menschen; Git-Log-Diffs sind zu verrauscht.
- Es soll einen Eintrag fuer jede Version geben.
- Gleiche Aenderungsarten sollen gruppiert werden.
- Versionen und Abschnitte sollen linkbar sein.
- Die neueste Version steht zuerst.
- Das Release-Datum jeder Version soll sichtbar sein.
- Datumsformat soll ISO-artig sein, z.B. `2017-07-17`.
- Das Projekt soll sagen, ob es Semantic Versioning folgt.
- Ein `Unreleased`-Abschnitt oben reduziert Pflegeaufwand und sammelt kommende
  Aenderungen bis zum Release.
- Empfohlene Abschnittstypen sind `Added`, `Changed`, `Deprecated`, `Removed`,
  `Fixed` und `Security`.
- Deprecations, Removals und Breaking Changes sollen besonders klar aufgefuehrt
  werden, damit Upgrades planbar bleiben.
- Yanked Releases sollen sichtbar markiert werden, z.B.
  `## [0.0.5] - 2014-12-13 [YANKED]`.
- Automatisches Parsen beliebiger Changelogs ist schwierig, weil Projekte viele
  verschiedene Formate und Dateinamen nutzen.

Code-/Datei-Verfeinerung aus dieser Quelle:

- Neue Datei `CHANGELOG.md` im Aion-Projekt:
  - `# Changelog`-Titel.
  - Keep-a-Changelog- und SemVer-Hinweis.
  - `## [Unreleased]` oben.
  - Gruppierte `### Added`-Eintraege fuer aktuelle, noch nicht releaste
    Prozessverbesserungen.
  - `## [0.1.0] - 2026-07-03` als initialer Versionsabschnitt.
- Neues Modul `src/aion/changelog.py`:
  - `inspect_changelog(...)` prueft Aions Changelog-Konvention.
  - erkennt `Unreleased`, versionierte Releases, ISO-Datum, `[YANKED]`,
    bekannte Abschnittstypen und Abschnittsreihenfolge.
  - validiert versionierte Release-Ueberschriften gegen `aion.semver`.
  - prueft absteigende Release-Reihenfolge per SemVer-Precedence.
  - meldet Probleme als deutschsprachige Hinweise statt stiller Annahmen.
  - `format_changelog_summary(...)` erzeugt eine kompakte Doctor-Ausgabe.
- CLI/Doctor:
  - `aion doctor` zeigt jetzt einen `Changelog`-Block mit Pfad, Vorhandensein,
    Keep-a-Changelog-Status, `Unreleased`, SemVer-Hinweis, Release-Anzahl und
    letzter Version.
- Tests:
  - `tests/test_changelog.py` prueft die echte `CHANGELOG.md`, Abschnittstypen,
    Doctor-Zusammenfassung, fehlende Datei, schlechte Ueberschriften,
    unbekannte/unsortierte Abschnitte und Problemformatierung.
  - `tests/test_public_api.py` nimmt `aion.changelog` in die
    Docstring-Pruefung auf.

Bewusst nicht umgesetzt:

- Kein Auto-Generator aus Git-Logs. Die Quelle warnt ausdruecklich davor,
  Git-Log-Diffs als Changelog zu verwenden.
- Kein Versuch, beliebige Fremd-Changelogs vollstaendig zu parsen. Der Code
  prueft Aions eigene Keep-a-Changelog-Konvention, weil die Quelle automatische
  Parser als schwierig einordnet.
- Keine GitHub-Releases-Automation. GitHub Releases koennen nuetzlich sein, sind
  aber nicht so portabel und auffindbar wie `CHANGELOG.md`.
- Keine automatische Versionserhoehung. Das bleibt bewusst an den SemVer- und
  Release-Schritt gebunden.

Auswirkung in GUI/Modell:

- GUI: keine direkte UI-Aenderung.
- CLI/Doctor: neuer Changelog-Statusblock macht Release-Notizen lokal sichtbar
  und pruefbar.
- Release-Prozess: `se31` Conventional Commits, `se32` SemVer und `se33`
  Keep a Changelog bilden jetzt zusammen eine nachvollziehbare Kette:
  Commit-Intent -> Versions-Impact -> menschenlesbare Release-Notiz.
- Modell/Training: keine Architektur- oder Trainingsaenderung.

Checks:

- `AI\python.bat -m pytest tests\test_changelog.py tests\test_public_api.py`
- `AI\python.bat -m black --config AI\pyproject.toml --check AI`
- `AI\python.bat -m ruff format --check .`
- `AI\python.bat -m ruff check .`
- `AI\python.bat -m mypy`
- `AI\python.bat -m pytest`
- `AI\python.bat -m pre_commit run --all-files`
- `AI\python.bat -m aion.cli doctor`
- `git diff --check`

Naechste Quelle:

- `se34` The Twelve-Factor App.

## se34 - The Twelve-Factor App

Quelle:

- Lokal: `..\_research\downloaded_sources\software_engineering\se34_The_Twelve-Factor_App.html`
- Original: `https://12factor.net/`

Kurzreview der Quelle:

Die Quelle formuliert eine Methodik fuer moderne Services, die wartbar,
portabel und reproduzierbar bleiben sollen. Sie ist sprach- und
Backend-unabhaengig und betont besonders saubere Vertrage zwischen Code,
Dependencies, Konfiguration, Prozessen, Ports und Logs.

Wichtige Erkenntnisse:

- Eine Anwendung soll eine Codebase haben, die viele Deploys bedienen kann.
- Dependencies sollen explizit deklariert und isoliert werden.
- Konfiguration gehoert in die Environment, nicht fest in Code oder Repo.
- Backing Services sollen wie angehaengte Ressourcen behandelt werden.
- Build, Release und Run sollen klar getrennte Phasen sein.
- Prozesse sollen stateless laufen; persistente Daten gehoeren in
  angebundene Services oder explizite Artefakte.
- Services sollen ihren Port binden und dadurch klar exportiert werden.
- Concurrency wird ueber Prozesse skaliert, nicht ueber versteckte globale
  Runtime-Zustaende.
- Disposability verlangt schnelle Starts und kontrolliertes Beenden.
- Dev, Staging und Prod sollen moeglichst aehnlich bleiben.
- Logs sind Event Streams; sie sollen nicht als versteckte lokale
  Nebenwirkung im Code verschwinden.
- Admin-/Management-Aufgaben laufen als Einmalprozesse gegen denselben
  Release-Kontext.

Code-/Datei-Verfeinerung aus dieser Quelle:

- Neues Modul `src/aion/twelve_factor.py`:
  - definiert die unterstuetzten Aion-Environment-Variablen.
  - implementiert `env_text(...)`, `env_optional_text(...)`,
    `env_int(...)` und `env_choice(...)` mit Prioritaet
    CLI-Wert > Environment > Default.
  - validiert Integer- und Choice-Werte frueh und meldet klare
    `EnvironmentConfigError`-Fehler.
  - formatiert mit `format_twelve_factor_config_summary(...)` eine kompakte
    Doctor-Diagnose und redacted `HF_TOKEN`.
- CLI/Serving:
  - `serve-openai` laesst Laufzeitdefaults jetzt aus der Environment kommen.
  - Unterstuetzte Variablen sind `AION_OPENAI_CHECKPOINT`,
    `AION_OPENAI_MODEL_NAME`, `AION_OPENAI_HOST`, `AION_OPENAI_PORT`,
    `AION_OPENAI_DEVICE`, `AION_OPENAI_CPU_OFFLOAD_LAYERS`,
    `AION_OPENAI_BACKEND`, `AION_OPENAI_OPENVINO_DEVICE` und
    `AION_OPENAI_OPENVINO_MODEL`.
  - CLI-Argumente bleiben hoeher priorisiert als Env-Werte, damit einzelne
    lokale Starts gezielt ueberschreiben koennen.
  - `aion doctor` zeigt den Twelve-Factor-Config-Block.
- Activity-Logs:
  - `AION_ACTIVITY_LOG_DIR` kann den Zielordner fuer strukturierte JSONL-Logs
    setzen.
  - Ohne Env-Wert bleibt der bisherige projektlokale Default `AI\logs`.
- Tests:
  - `tests/test_twelve_factor.py` prueft Env-Prioritaet, Integer-Parsing,
    Range-Fehler, Choice-Validierung, Canonicalisierung und Token-Redaction.
  - `tests/test_activity_log.py` prueft den Env-Override fuer Log-Ordner.
  - `tests/test_cli_parser.py` prueft, dass `serve-openai` Runtime-Defaults
    nicht mehr im Parser hart setzt.
  - `tests/test_public_api.py` nimmt `aion.twelve_factor` in die
    Docstring-Pruefung auf.

Bewusst nicht umgesetzt:

- Kein Cloud- oder Container-Deployment aus dieser Quelle. Twelve-Factor
  beschreibt Prinzipien; konkrete Container folgen spaeter bei Docker-Quellen.
- Kein Entfernen lokaler Checkpoints, Trainingsartefakte oder Logs. Aion ist
  bewusst eine lokale Forschungs-/Trainings-App; solche Artefakte bleiben
  explizite Dateien.
- Kein Umbau des Trainingsprozesses auf stateless-only. Training braucht
  Checkpoints, Kontrolledateien und Reports, damit lokale Laeufe fortsetzbar
  bleiben.
- Kein neues Backing-Service-System. Diese Quelle begruendet nur die
  Konfigurationsschnittstelle; spaetere Quellen koennen externe Stores oder
  Service-Anbindungen konkretisieren.

Auswirkung in GUI/Modell:

- GUI: keine neue Ansicht, aber die Doctor-Ausgabe in der GUI-Hardwarediagnose
  erbt den neuen Twelve-Factor-Config-Block.
- CLI/Server: `serve-openai` ist jetzt besser deploybar, weil Host/Port,
  Checkpoint, Backend und Device ohne Codeaenderung ueber Env gesetzt werden
  koennen.
- Logs: der strukturierte Log-Zielordner ist ueber Environment steuerbar,
  bleibt aber auf maximal 100 Aion-Logdateien begrenzt.
- Modell/Training: keine Architektur- oder Trainingsaenderung.

Checks:

- `AI\python.bat -m pytest tests\test_twelve_factor.py tests\test_activity_log.py tests\test_cli_parser.py tests\test_public_api.py`
- `AI\python.bat -m black --config pyproject.toml --check .`
- `AI\python.bat -m ruff format --check .`
- `AI\python.bat -m ruff check .`
- `AI\python.bat -m mypy`
- `AI\python.bat -m pytest`
- `AI\python.bat -m pre_commit run --all-files`
- `AI\python.bat -m aion.cli doctor`
- `git diff --check`

Naechste Quelle:

- `se35` OWASP Top 10.

## se35 - OWASP Top 10

Quelle:

- Lokal: `..\_research\downloaded_sources\software_engineering\se35_OWASP_Top_10.html`
- Original-Projektseite: `https://owasp.org/www-project-top-ten/`
- Offizielle aktuelle Liste, aus der Projektseite verlinkt:
  `https://owasp.org/Top10/2025/`

Kurzreview der Quelle:

Die lokale Projektseite beschreibt OWASP Top 10 als Standard-Awareness-Dokument
fuer Entwickler und Web-App-Security. Sie sagt, dass die Top 10 einen breiten
Konsens zu den kritischsten Web-Anwendungsrisiken darstellen und dass die
aktuelle veroeffentlichte Version OWASP Top 10:2025 ist. Die 2025-Liste nennt
unter anderem Security Misconfiguration, Authentication Failures, Security
Logging & Alerting Failures und Mishandling of Exceptional Conditions.

Wichtige Erkenntnisse:

- OWASP Top 10 ist keine einzelne Codebibliothek, sondern ein
  Sicherheitskultur- und Review-Raster fuer Webanwendungen.
- Aion hat mit `serve-openai` eine HTTP/API-Oberflaeche; dort ist OWASP direkt
  relevant.
- Security Misconfiguration umfasst fehlende Security-Header, unnoetig offene
  Ports/Features, unsichere Defaults und zu detailreiche Fehlermeldungen.
- Logging & Alerting Failures betont auditierbare Fehler- und
  Validierungsereignisse, maschinenlesbare Logs und keine sensitiven Daten in
  Logdateien.
- Mishandling of Exceptional Conditions verlangt lokale Fehlerbehandlung,
  fail-closed-Verhalten, Ressourcengrenzen, Inputvalidierung und zentrale
  Fehlerantworten ohne sensible Details.
- Fuer lokale Forschungssoftware darf Loopback-Serving ohne API-Key bequem
  bleiben; sobald auf nicht-lokale Hosts gebunden wird, muss Aion fail-closed
  gehen.

Code-/Datei-Verfeinerung aus dieser Quelle:

- `src/aion/serving.py`:
  - Neue Security-Konstanten und Helfer: `DEFAULT_MAX_REQUEST_BYTES`,
    `SECURITY_HEADERS`, `ServingHTTPError`, `is_loopback_host(...)`,
    `validate_openai_serving_security(...)`,
    `authorization_is_valid(...)`, `validate_content_length(...)` und
    `build_error_response(...)`.
  - JSON- und SSE-Antworten senden jetzt Security-Header:
    `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`,
    `X-Frame-Options: DENY`, eine restriktive `Content-Security-Policy` und
    `Cache-Control`.
  - `OpenAIServingConfig` enthaelt `api_key` und `max_request_bytes`.
  - Nicht-lokale Bind-Adressen wie `0.0.0.0` brauchen jetzt einen API-Key,
    sonst bricht der Serverstart vor dem Binden ab.
  - `/v1/models`, `/v1/completions` und `/v1/chat/completions` pruefen
    optionalen `Authorization: Bearer ...`; `/health` bleibt absichtlich offen.
  - `Content-Length` wird vor dem Lesen validiert; zu grosse Bodies werden mit
    HTTP 413 abgelehnt.
  - Ungueltiges JSON, Payload-Fehler und interne Inferenzfehler bekommen
    getrennte, sanitisierte Fehlerantworten.
  - Abgelehnte Requests und interne Fehler werden ueber den Modul-Logger
    erfasst, ohne Bearer-Token mitzuschreiben.
- `src/aion/twelve_factor.py`:
  - Neue Env-Werte `AION_OPENAI_API_KEY` und
    `AION_OPENAI_MAX_REQUEST_BYTES`.
  - `AION_OPENAI_API_KEY` wird im Doctor redacted.
- CLI:
  - `serve-openai` kennt `--api-key` und `--max-request-bytes`.
  - Env-Prioritaet bleibt aus `se34`: CLI-Wert > Environment > Default.
- Tests:
  - `tests/test_serving.py` prueft Security-Header, Bearer-Auth,
    Content-Length-Limits, Remote-Bind-Fail-Closed, Loopback-Erkennung und
    sanitisierte Fehlerantworten.
  - `tests/test_cli_parser.py` prueft neue Runtime-Defaults.
  - `tests/test_twelve_factor.py` prueft Redaction fuer `AION_OPENAI_API_KEY`.

Bewusst nicht umgesetzt:

- Kein vollstaendiges OWASP-ASVS-Programm und kein externer WAF. Diese Quelle
  begruendet eine erste API-Haertung; tiefere Security-Programme folgen mit
  passenden Detailquellen.
- Keine Pflicht-Auth fuer Loopback-Serving. Lokale Entwicklung und GUI-Nutzung
  bleiben dadurch ergonomisch; Remote-Bind ist dagegen fail-closed.
- Keine TLS-Terminierung im Python-Dev-Server. Fuer echte Netzexposition muss
  spaeter ein Reverse Proxy oder Deployment-Setup aus den Docker-/Ops-Quellen
  kommen.
- Keine automatische Alerting-Infrastruktur. Aion schreibt auditierbare Logs;
  SOC-/Alerting-Pipelines sind ein spaeterer Integrationsschritt.

Auswirkung in GUI/Modell:

- GUI: keine neue Ansicht, aber die Doctor-/CLI-Diagnosen zeigen die neuen
  Env-Werte. Falls die GUI spaeter `serve-openai` startet, erbt sie die
  fail-closed-Validierung.
- CLI/Server: Remote-Serving ist deutlich sicherer. Wer auf `0.0.0.0` bindet,
  muss einen API-Key setzen; grosse oder kaputte Requests werden frueh und
  kontrolliert abgelehnt.
- Logs: HTTP-Security-relevante Ablehnungen und interne Serving-Fehler werden
  zentral geloggt, Token selbst aber nicht.
- Modell/Training: keine Architektur- oder Trainingsaenderung.

Checks:

- `AI\python.bat -m pytest tests\test_serving.py tests\test_twelve_factor.py tests\test_cli_parser.py`
- `AI\python.bat -m black --config pyproject.toml --check .`
- `AI\python.bat -m ruff format --check .`
- `AI\python.bat -m ruff check .`
- `AI\python.bat -m mypy`
- `AI\python.bat -m pytest`
- `AI\python.bat -m pre_commit run --all-files`
- `AI\python.bat -m aion.cli doctor`
- `git diff --check`

Naechste Quelle:

- `se36` pip-audit.

## se36 - pip-audit

Quelle:

- Lokal: `..\_research\downloaded_sources\software_engineering\se36_pip-audit.html`
- Projektseite: `https://github.com/pypa/pip-audit`

Kurzreview der Quelle:

Die lokale GitHub-README beschreibt `pip-audit` als Werkzeug, das Python-
Umgebungen, Requirements-Dateien und Dependency-Trees gegen bekannte
Schwachstellen auditiert und optional Fixes versucht. Die CLI kann die aktive
Umgebung ohne Eingabeargumente pruefen, Requirements per `--requirement`, lokale
Projekte per Projektpfad und Lockfiles per `--locked`. Als Ausgabeformate nennt
die Quelle `columns`, `json`, `cyclonedx-json`, `cyclonedx-xml` und `markdown`;
`--output` schreibt Reports in Dateien. Exitcode `0` bedeutet keine bekannten
Schwachstellen, Exitcode `1` bedeutet mindestens eine bekannte Schwachstelle.

Wichtige Erkenntnisse:

- `pip-audit` ist eine Dependency-SCA-Schicht fuer bekannte Python-Paket-
  Schwachstellen, kein statischer Codeanalysator.
- Lokale Projektpfade sind ein passender Aion-Standard, weil Aion ein
  `pyproject.toml` hat und die Quelle Projektpfad-Audits genau dafuer beschreibt.
- JSON-Ausgabe ist fuer spaetere CI-/GUI-Auswertung wichtig; sie ist
  maschinenlesbar und kann in `.tmp` abgelegt werden.
- `--fix --dry-run` ist der sichere erste Fix-Pfad: Aion kann zeigen, welche
  Updates versucht wuerden, ohne automatisch Abhaengigkeiten zu aendern.
- Automatische pre-commit-Ausfuehrung waere hier zu aggressiv: Die Quelle weist
  darauf hin, dass `pip-audit` je nach Modus selbst Dependency-Resolution
  ausfuehren muss und das ungefaehr so lange dauern kann wie ein `pip install`.
- Requirements-Audits sind nicht grundsaetzlich sicherer als Installationen.
  Die Quelle formuliert als Sicherheitsmodell: Nur auditen, was man auch
  installieren wuerde.
- `pip-audit` kann nicht gegen boesartige unbekannte Pakete schuetzen und deckt
  keine beliebigen transitive Nicht-Python-Schwachstellen ab.

Code-/Datei-Verfeinerung aus dieser Quelle:

- `pyproject.toml`:
  - `pip-audit>=2.10` ist jetzt in `[project.optional-dependencies].dev` und
    `[dependency-groups].dev` deklariert.
- `src/aion/pip_audit_support.py`:
  - Neues oeffentliches Modul mit `PipAuditRuntimeInfo`.
  - Erkennt per `importlib.metadata`, ob `pip-audit` in der aktiven Runtime
    installiert ist.
  - Prueft zusaetzlich, ob das Stdlib-Modul `venv` vorhanden ist. Das ist in
    Aions aktueller embeddable Runtime wichtig, weil ein verifizierter
    `python -m pip_audit --version`-Start ohne `venv` mit
    `ModuleNotFoundError: No module named 'venv'` scheitert.
  - Liest `pyproject.toml` defensiv und prueft, ob `pip-audit` in beiden Dev-
    Dependency-Listen steht.
  - Formatiert konkrete Befehle fuer:
    - aktive Runtime: `python -m pip_audit --local`
    - lokales Projekt: `python -m pip_audit <projektpfad>`
    - JSON-Report: `python -m pip_audit --format json --output .tmp\pip-audit-report.json <projektpfad>`
    - Fix-Trockenlauf: `python -m pip_audit --fix --dry-run <projektpfad>`
    - optionales `requirements.txt`, falls vorhanden.
  - Der Statusblock dokumentiert Installationsstatus, Ausfuehrbarkeit,
    Stdlib-`venv`, Exitcodes und die Grenzen der Quelle.
- CLI:
  - `aion doctor` zeigt jetzt eine `Pip Audit:`-Sektion nach der Pip-
    Installationssektion. Nach lokaler Installation von `pip-audit` meldet der
    Block in der aktuellen Runtime `Installiert: ja`, aber `Ausfuehrbar: nein`,
    solange `venv` fehlt.
- GUI:
  - Der Status-/Hardware-Tab zeigt dieselbe `Pip Audit:`-Sektion.
- Tests:
  - `tests/test_pip_audit_support.py` prueft installierte/fehlende Distribution,
    Dev-Deklaration, Requirements-Befehl und Zusammenfassung.
  - `tests/test_package_info.py` sichert die Dev-Abhaengigkeit.
  - `tests/test_public_api.py` sichert Docstrings und explizite Public API.

Bewusst nicht umgesetzt:

- Kein automatischer Audit in pre-commit. Das wuerde jeden Commit von
  Netzwerk/Dependency-Resolution abhaengig machen und widerspricht der
  Quellenwarnung zur Laufzeit.
- Kein automatisches `--fix`. Aion zeigt nur den Dry-Run-Befehl, damit
  Dependency-Upgrades bewusst und pruefbar bleiben.
- Kein Security-Versprechen ausserhalb bekannter Python-Paket-Schwachstellen.
  Die Quelle grenzt `pip-audit` ausdruecklich von statischer Codeanalyse,
  Malware-Erkennung und Nicht-Python-Library-Problemen ab.
- Kein Requirements-Zwang. Aion arbeitet pyproject-basiert; Requirements werden
  nur angezeigt, wenn `requirements.txt` wirklich existiert.

Auswirkung in GUI/Modell:

- GUI: Der Status-Tab zeigt jetzt, ob `pip-audit` installiert und deklariert
  ist, ob es wegen fehlendem `venv` wirklich startbar ist, plus die sicheren
  Audit-/Report-/Dry-Run-Kommandos.
- CLI: `aion doctor` macht Dependency-Security als expliziten Wartungspunkt
  sichtbar.
- Modell/Training: keine Architektur- oder Trainingsaenderung.
- Sicherheit: Aion bekommt einen reproduzierbaren Dependency-Audit-Pfad, ohne
  automatische Netzwerk- oder Upgrade-Aktionen zu verstecken.

Checks:

- `AI\python.bat -m pytest tests\test_pip_audit_support.py tests\test_package_info.py tests\test_public_api.py`
- Noch ausstehend vor Commit:
  - `AI\python.bat -m black --config pyproject.toml --check .`
  - `AI\python.bat -m ruff format --check .`
  - `AI\python.bat -m ruff check .`
  - `AI\python.bat -m mypy`
  - `AI\python.bat -m pytest`
  - `AI\python.bat -m pre_commit run --all-files`
  - `AI\python.bat -m aion.cli doctor`
  - `git diff --check`

Naechste Quelle:

- `se37` Python Secrets.

## se37 - Python Secrets

Quelle:

- Lokale Datei:
  `..\_research\downloaded_sources\software_engineering\se37_Python_Secrets.html`
- Original:
  `https://docs.python.org/3/library/secrets.html`

Kernaussagen der Quelle:

- Das Python-Modul `secrets` ist fuer kryptographisch starke Zufallszahlen
  gedacht, insbesondere fuer Passwoerter, Account-Authentifizierung,
  Security-Tokens und verwandte Secrets.
- Das normale `random`-Modul ist fuer Modellierung und Simulation gedacht und
  laut Quelle nicht fuer Security- oder Kryptographie-Zwecke geeignet.
- `secrets` nutzt die staerkste vom Betriebssystem bereitgestellte
  Zufallsquelle.
- `token_urlsafe(nbytes)` erzeugt einen URL-sicheren Texttoken aus explizit
  gesetzten Zufallsbytes.
- Die Quelle nennt 32 Bytes, also 256 bit, als derzeit typischen
  Sicherheitswert fuer die meisten Anwendungsfaelle.
- Der implizite Default fuer Tokenlaenge darf sich laut Quelle jederzeit
  aendern; sicherheitsrelevanter Code soll `nbytes` deshalb explizit setzen.
- `compare_digest(a, b)` ist fuer den Vergleich von Secrets gedacht, um das
  Risiko von Timing-Angriffen zu reduzieren.

Entscheidung fuer Aion:

- Aion erzeugt API-Keys nicht mit `random`, sondern ausschliesslich ueber
  `secrets.token_urlsafe(...)`.
- Aion setzt 32 Zufallsbytes als Mindest- und Standardwert. Kleinere Werte
  werden nicht akzeptiert, weil das Projekt fuer den OpenAI-kompatiblen Server
  keine schwachen Demo-Keys foerdern soll.
- Bearer-Token-Vergleiche bleiben timing-resistenter Codepfad und werden in
  einem eigenen Modul gekapselt.
- Der neue API-Key-Befehl darf den generierten Wert nicht in Aions
  Activity-Logs spiegeln. Das ist wichtig, weil die CLI stdout/stderr
  normalerweise in strukturierte Logdateien mitschreibt.

Code-/Datei-Verfeinerung aus dieser Quelle:

- `src/aion/secrets_support.py`:
  - Neues oeffentliches Modul fuer kryptographische Aion-Secrets.
  - `DEFAULT_SECRET_BYTES = 32` als expliziter 256-bit-Entropiestandard.
  - `GeneratedSecret` dokumentiert Wert, Zufallsbytes und geschaetzte
    Entropie.
  - `generate_urlsafe_secret(...)` ruft `secrets.token_urlsafe(random_bytes)`
    mit explizitem `nbytes` auf und blockiert Werte unter 32 Bytes.
  - `secrets_are_equal(...)` kapselt `secrets.compare_digest(...)`.
  - `format_generated_secret(...)` erzeugt Terminal-Anweisungen fuer
    `AION_OPENAI_API_KEY`, inklusive PowerShell-Zeile.
- `src/aion/serving.py`:
  - Der direkte `secrets.compare_digest(...)`-Aufruf wurde durch
    `secrets_are_equal(...)` ersetzt.
  - Das Verhalten von `authorization_is_valid(...)` bleibt gleich:
    fehlender API-Key erlaubt Loopback/konfigurierte offene Nutzung, gesetzter
    API-Key verlangt `Bearer <token>`.
- `src/aion/cli.py`:
  - Neuer Befehl `aion generate-api-key`.
  - Option `--bytes` erlaubt groessere Entropie, erzwingt aber mindestens 32.
  - Der generierte Key wird auf den originalen stdout geschrieben, bevor Aion
    diesen Stream durch den Activity-Log-Spiegel ersetzt hat.
  - In die Activity-Logs kommen nur Metadaten:
    Zufallsbytes, geschaetzte Bits und Name der Environment-Variable.
- Tests:
  - `tests/test_secrets_support.py` prueft explizites `token_urlsafe(nbytes)`,
    256-bit-Untergrenze, `compare_digest` und Ausgabeformat.
  - `tests/test_serving.py` prueft, dass Bearer-Token ueber den neuen
    Secrets-Helfer verglichen werden.
  - `tests/test_cli_parser.py` prueft den neuen Parserbefehl, groessere
    Entropiewerte und dass der generierte Key nicht im Activity-Log landet.
  - `tests/test_public_api.py` nimmt `aion.secrets_support` in die
    Docstring-/`__all__`-Kontrolle auf.

Bewusst nicht umgesetzt:

- Kein GUI-Button, der API-Keys sichtbar in Eingabefelder oder GUI-Logs
  schreibt. Fuer Secrets ist ein expliziter Terminal-Befehl besser, weil der
  generierte Wert dann nicht ueber die GUI-Aktivitaetsprotokolle wandert.
- Keine automatische Speicherung des API-Keys in `.env`, Configdateien oder
  Git. Die Quelle behandelt solche Werte als Secrets; Aion gibt nur eine
  direkte Environment-Anweisung aus.
- Kein Fallback auf `random` oder schwache Demo-Token.

Auswirkung in GUI/Modell:

- CLI: `aion generate-api-key` erzeugt einen starken, URL-sicheren
  `AION_OPENAI_API_KEY` fuer `aion serve-openai`.
- GUI: Keine neue sichtbare Secret-Erzeugung, damit keine Keys in
  Widget-Aktivitaetslogs landen.
- Serving: Authentifizierung bleibt fail-closed fuer Remote-Binds aus `se35`
  und nutzt jetzt den zentralen `secrets_support`-Vergleich.
- Modell/Training: keine Architektur-, MoE- oder Trainingsaenderung.
- Sicherheit: Aion hat jetzt einen dokumentierten, reproduzierbaren Pfad fuer
  sichere API-Key-Erzeugung ohne Secret-Logging.

Checks:

- `AI\python.bat -m pytest tests\test_secrets_support.py tests\test_serving.py tests\test_cli_parser.py tests\test_public_api.py`
- `AI\python.bat -m black --config pyproject.toml --check .`
- `AI\python.bat -m ruff format --check .`
- `AI\python.bat -m ruff check .`
- `AI\python.bat -m mypy`
- `AI\python.bat -m pytest`
- `AI\python.bat -m pre_commit run --all-files`
- `AI\python.bat -m aion.cli doctor`
- `git diff --check`

Naechste Quelle:

- `se38` Sphinx Docs.

## se38 - Sphinx Docs

Quelle:

- Lokale Datei:
  `..\_research\downloaded_sources\software_engineering\se38_Sphinx_Docs.html`
- Original:
  `https://www.sphinx-doc.org/en/master/`

Kernaussagen der Quelle:

- Sphinx ist ein Dokumentationssystem fuer strukturierte Projekt- und
  API-Dokumentation.
- Die Startseite verweist auf Installation, Quickstart, Projekt-Tutorial,
  Nutzung, Konfiguration, Extensions, reStructuredText, Builder und
  Kommandozeilenwerkzeuge.
- Dokumentstruktur laeuft ueber Toctrees.
- Sphinx kann viele Ausgabeformate bauen, darunter HTML, LaTeX/PDF, ePub und
  Texinfo.
- Cross-References und Intersphinx verbinden Dokumentation innerhalb eines
  Projekts und ueber Projektgrenzen hinweg.
- Autodoc kann Dokumentation automatisch aus Python-Docstrings erzeugen.
- Themes erlauben austauschbare HTML-Darstellung.

Entscheidung fuer Aion:

- Aion bekommt einen echten Sphinx-Quellbaum unter `AI/docs/sphinx`, statt
  Sphinx nur als spaetere Idee zu dokumentieren.
- Der Sphinx-Build bleibt getrennt von den langen Markdown-Quellen-Logs:
  `AI/docs/sphinx` ist die baubare Referenzdoku, waehrend
  `ITERATIVER_ARBEITSZYKLUS.md` und `QUELLEN_ERKENNTNISSE.md` die
  Forschungs-/Arbeitschronik bleiben.
- Aion deklariert Sphinx in einer eigenen `docs`-Dependency-Gruppe, damit
  Dokumentation gezielt installiert werden kann.
- Doctor und GUI sollen die Buildfaehigkeit anzeigen, wie bereits bei
  pip-audit und uv.
- Autodoc startet bewusst mit leichten Support-Modulen, damit der
  Dokumentations-Build keine schweren Trainings-, GPU- oder Netzwerkpfade
  importiert.

Code-/Datei-Verfeinerung aus dieser Quelle:

- `pyproject.toml`:
  - Neue `[project.optional-dependencies].docs` mit `sphinx>=9.1`.
  - Neue `[dependency-groups].docs` mit `sphinx>=9.1`.
- `.gitignore`:
  - `AI/docs/_build/` ist explizit ignoriert, damit HTML-/Linkcheck-Artefakte
    nicht versehentlich in Git landen.
- `docs/sphinx/conf.py`:
  - Sphinx-Konfiguration mit `sphinx.ext.autodoc`,
    `sphinx.ext.autosectionlabel` und `sphinx.ext.intersphinx`.
  - `html_theme = "alabaster"` nutzt ein eingebautes Theme und vermeidet eine
    zusaetzliche Theme-Abhaengigkeit.
  - `autodoc_typehints = "description"` und `autodoc_member_order =
    "bysource"` machen API-Seiten lesbarer.
  - `autosectionlabel_prefix_document = True` reduziert Cross-Reference-
    Konflikte zwischen Seiten.
- `docs/sphinx/index.rst`:
  - Neuer Toctree mit `operations` und `api`.
  - Dokumentiert die strikten Build-Kommandos:
    `python -m sphinx -b html -W --keep-going docs\sphinx docs\_build\html`
    und Linkcheck.
- `docs/sphinx/operations.rst`:
  - Beschreibt Quell-/Build-Verzeichnis, strikten Build, Doctor/GUI-Status und
    die Regel, schwere Module nicht unbedacht per Autodoc zu importieren.
- `docs/sphinx/api.rst`:
  - Autodoc fuer leichte Module:
    `aion.package_info`, `aion.sphinx_support`, `aion.secrets_support` und
    `aion.twelve_factor`.
- `src/aion/sphinx_support.py`:
  - Neues oeffentliches Modul mit `SphinxDocsInfo`.
  - Erkennt installierte Sphinx-Version per `importlib.metadata`.
  - Prueft Docs-Dependency-Deklaration in optionalen Dependencies und
    Dependency-Groups.
  - Prueft `docs/sphinx/conf.py`, `index.rst` und `api.rst`.
  - Formatiert HTML- und Linkcheck-Kommandos fuer Doctor/GUI.
- CLI:
  - `aion doctor` zeigt jetzt eine `Sphinx Docs:`-Sektion.
- GUI:
  - Der Status-/Hardware-Tab zeigt dieselbe `Sphinx Docs:`-Sektion.
- Tests:
  - `tests/test_sphinx_support.py` prueft Runtime-Erkennung, fehlende Runtime,
    Build-Kommandos, Toctree, Autodoc und Intersphinx.
  - `tests/test_package_info.py` prueft `sphinx>=9.1` in beiden Docs-
    Dependency-Listen und `AI/docs/_build/` in `.gitignore`.
  - `tests/test_public_api.py` nimmt `aion.sphinx_support` in die
    Docstring-/`__all__`-Kontrolle auf.

Bewusst nicht umgesetzt:

- Kein Autodoc fuer schwere Module wie Training, Modell, GUI oder Inferenz.
  Diese Module importieren teilweise Torch, PySide, OpenVINO oder
  Hardwarepfade; fuer den ersten Sphinx-Build sollen API-Seiten schnell und
  nebenwirkungsarm bleiben.
- Kein externes Theme wie Furo oder PyData. Die Quelle zeigt Themes als
  Moeglichkeit, aber ein eingebautes Theme reicht fuer den ersten stabilen
  Build ohne zusaetzliche Abhaengigkeiten.
- Kein Markdown-Import in Sphinx. Dafuer waere `myst-parser` noetig; diese
  Quelle war Sphinx selbst, nicht MyST.
- Der lokale Sphinx-Build wurde noch nicht ausgefuehrt, weil zwei
  Installationsversuche mit `AI\python.bat -m pip install --group docs` nach
  120 und 300 Sekunden ohne Abschluss in ein Timeout liefen. Der dabei
  haengengebliebene Aion-Python/Pip-Prozess wurde gezielt beendet.

Auswirkung in GUI/Modell:

- GUI: Der Status-Tab zeigt Sphinx-Installationsstatus, Docs-Dependency,
  Quell-/Config-/Index-/API-Dateien sowie HTML-/Linkcheck-Kommandos.
- CLI: `aion doctor` zeigt dieselbe Dokumentationsdiagnose.
- Modell/Training: keine Architektur-, MoE- oder Trainingsaenderung.
- Dokumentation: Aion hat jetzt einen baubaren Sphinx-Startbaum und eine
  klare Grenze zwischen Forschungsprotokoll und API-/Betriebsdokumentation.

Checks:

- `AI\python.bat -m pytest tests\test_sphinx_support.py tests\test_package_info.py tests\test_public_api.py tests\test_cli_parser.py`
- Installation versucht:
  - `AI\python.bat -m pip install --group docs` mit 120 Sekunden Timeout:
    Timeout, Sphinx nicht installiert.
  - `AI\python.bat -m pip install --group docs` mit 300 Sekunden Timeout:
    Timeout, Sphinx nicht installiert.
- `AI\python.bat -m black --config pyproject.toml --check .`
- `AI\python.bat -m ruff format --check .`
- `AI\python.bat -m ruff check .`
- `AI\python.bat -m mypy`
- `AI\python.bat -m pytest`
- `AI\python.bat -m pre_commit run --all-files`
- `AI\python.bat -m aion.cli doctor`
- Noch offen bis direkt vor dem Commit:
  - `git diff --check`

Naechste Quelle:

- `se39` MkDocs.

## se39 - MkDocs

Quelle:

- Lokale Datei:
  `..\_research\downloaded_sources\software_engineering\se39_MkDocs.html`
- Original:
  `https://www.mkdocs.org/`

Kernaussagen der Quelle:

- MkDocs ist ein schnelles und einfaches statisches Site-System fuer
  Projektdokumentation.
- Die Dokumentationsquellen sind Markdown-Dateien.
- Die Projektseite betont eine einzelne YAML-Konfiguration fuer die Site.
- MkDocs bietet Themes; die Quelle nennt die eingebauten Themes `mkdocs` und
  `readthedocs` sowie weitere externe Themes.
- Plugins und Markdown-Extensions erweitern Verhalten und Markdown-Ausgabe.
- MkDocs baut komplett statische HTML-Sites, die einfach gehostet werden
  koennen.
- Die lokale Seite wurde selbst mit MkDocs gebaut und nennt MkDocs-Version
  `1.5.3`.

Entscheidung fuer Aion:

- MkDocs wird nicht als Ersatz fuer Sphinx eingefuehrt, sondern als
  komplementaerer Markdown-Site-Pfad.
- Sphinx bleibt fuer API-/Autodoc-Dokumentation aus `docs/sphinx` zustaendig.
- MkDocs sammelt die bestehenden Markdown-Handbuecher unter `AI/docs` in einer
  navigierbaren statischen Site.
- Der Build soll streng laufen, damit fehlende Seiten, fehlerhafte Links oder
  nicht navigierte Markdown-Dateien nicht lange unbemerkt bleiben.
- Alle aktuellen Markdown-Dateien unter `AI/docs` stehen bewusst in der
  Navigation, damit ein spaeterer strikter Build nicht an ausgelassenen
  Dokumenten scheitert.

Code-/Datei-Verfeinerung aus dieser Quelle:

- `pyproject.toml`:
  - Die `docs`-Dependency-Gruppe enthaelt jetzt zusaetzlich
    `mkdocs>=1.5.3`.
- `mkdocs.yml`:
  - Neue MkDocs-Konfiguration im Aion-Projektordner.
  - `docs_dir: docs` nutzt die vorhandenen Markdown-Handbuecher.
  - `site_dir: docs/_build/mkdocs-site` legt Build-Artefakte unter dem bereits
    ignorierten Docs-Build-Verzeichnis ab.
  - `strict: true` macht Warnungen buildrelevant.
  - Built-in-Theme `mkdocs`, Search-Plugin und Markdown-Extensions
    `admonition`, `tables` und `toc` mit Permalinks.
  - Vollstaendige Navigation ueber die vorhandenen Markdown-Dateien:
    Projekt, Bedienung, Modell/Training, Quellen, Betrieb und Hardware.
- `docs/index.md`:
  - Neue MkDocs-Startseite mit Projektzusammenfassung, Links zu zentralen
    Handbuechern und Build-/Preview-Kommandos.
- `src/aion/mkdocs_support.py`:
  - Neues oeffentliches Modul mit `MkDocsSiteInfo`.
  - Erkennt installierte MkDocs-Version per `importlib.metadata`.
  - Prueft Docs-Dependency-Deklaration in optionalen Dependencies und
    Dependency-Groups.
  - Prueft `mkdocs.yml`, `docs/` und `docs/index.md`.
  - Formatiert Build- und Preview-Kommandos:
    `python -m mkdocs build --strict --config-file mkdocs.yml`
    und
    `python -m mkdocs serve --config-file mkdocs.yml --dev-addr 127.0.0.1:8001`.
- CLI:
  - `aion doctor` zeigt jetzt eine `MkDocs Site:`-Sektion nach dem
    Sphinx-Block.
- GUI:
  - Der Status-/Hardware-Tab zeigt dieselbe `MkDocs Site:`-Sektion.
- Tests:
  - `tests/test_mkdocs_support.py` prueft Runtime-Erkennung, fehlende Runtime,
    Build-/Preview-Kommandos, `mkdocs.yml`, Startseite und Nav-Abdeckung aller
    Markdown-Dateien.
  - `tests/test_package_info.py` prueft die gemeinsame `docs`-Dependency mit
    Sphinx und MkDocs.
  - `tests/test_public_api.py` nimmt `aion.mkdocs_support` in die
    Docstring-/`__all__`-Kontrolle auf.

Bewusst nicht umgesetzt:

- Kein Material-for-MkDocs-Theme in dieser Quelle. Das ist die naechste
  separate Quelle `se40`; hier bleibt Aion beim eingebauten `mkdocs`-Theme.
- Kein automatischer Build in pre-commit. Der Docs-Build kann durch viele
  Markdown-Links und spaetere externe Checks schwerer werden; Aion zeigt
  stattdessen klare Build-Kommandos in Doctor/GUI.
- Kein MkDocs-Installationsversuch in diesem Schritt. Nach `se38` liefen zwei
  `pip install --group docs`-Versuche in Timeouts; deshalb wurde hier nur
  `AI\python.bat -m mkdocs --version` geprueft. Ergebnis:
  `No module named mkdocs`.

Auswirkung in GUI/Modell:

- GUI: Der Status-Tab zeigt MkDocs-Installationsstatus, Config/Startseite,
  Ausgabeordner sowie Build-/Preview-Kommandos.
- CLI: `aion doctor` zeigt dieselbe Markdown-Site-Diagnose.
- Modell/Training: keine Architektur-, MoE- oder Trainingsaenderung.
- Dokumentation: Aion hat jetzt zwei klare Doku-Pfade:
  - MkDocs fuer vorhandene Markdown-Handbuecher.
  - Sphinx fuer API-/Autodoc-Dokumentation.

Checks:

- `AI\python.bat -m pytest tests\test_mkdocs_support.py tests\test_package_info.py tests\test_public_api.py tests\test_cli_parser.py`
- `AI\python.bat -m mkdocs --version`: fehlgeschlagen, MkDocs nicht installiert.
- `AI\python.bat -m black --config pyproject.toml --check .`
- `AI\python.bat -m ruff format --check .`
- `AI\python.bat -m ruff check .`
- `AI\python.bat -m mypy`
- `AI\python.bat -m pytest`
- `AI\python.bat -m pre_commit run --all-files`
- `AI\python.bat -m aion.cli doctor`
- Noch offen bis direkt vor dem Commit:
  - `git diff --check`

Naechste Quelle:

- `se40` Material for MkDocs.

## se40 - Material for MkDocs

Quelle:

- Lokale Datei:
  `..\_research\downloaded_sources\software_engineering\se40_Material_for_MkDocs.html`
- Original:
  `https://squidfunk.github.io/mkdocs-material/`

Kernaussagen der Quelle:

- Material for MkDocs ist ein Theme- und UX-Layer fuer MkDocs-Sites.
- Die lokale Quelle zeigt eine Material-Konfiguration mit mehreren
  Feature-Schaltern, darunter:
  - `navigation.tabs`, `navigation.sections`, `navigation.indexes`,
    `navigation.top` und `navigation.footer`.
  - `search.highlight` und `search.suggest`.
  - `toc.follow`.
  - `content.code.copy` und `content.code.select`.
- Die Referenznavigation der Quelle listet Inhaltsbausteine wie Annotations,
  Code blocks, Content tabs, Data tables, Diagrams, Footnotes, Images, Lists,
  Math und Tooltips.
- Fuer Aion ist daraus wichtig: Die Markdown-Doku soll nicht nur statisch
  gebaut werden, sondern im Alltag gut scanbar, durchsuchbar und fuer
  Code-Beispiele bequem nutzbar sein.

Entscheidung fuer Aion:

- Das eingebaute MkDocs-Theme aus `se39` wird durch Material for MkDocs als
  festen Standard ersetzt.
- Material wird nicht optional-fallbackartig behandelt: Die Docs-Gruppe
  deklariert `mkdocs-material`, und Doctor/GUI melden explizit, ob diese
  Runtime fehlt.
- Externe Webfonts werden fuer lokale/offline-nahe Nutzung deaktiviert
  (`font: false`).
- Die Site bekommt Material-Features fuer Navigation, Suche, TOC-Follow und
  Code-Aktionen, weil genau diese Features in der Quelle als zentrale
  Material-Konfiguration sichtbar sind.

Code-/Datei-Verfeinerung aus dieser Quelle:

- `pyproject.toml`:
  - `docs` enthaelt jetzt zusaetzlich `mkdocs-material>=9.6` in
    `[project.optional-dependencies]` und `[dependency-groups]`.
- `mkdocs.yml`:
  - `theme.name` ist jetzt `material`.
  - `language: de` passt die Doku-UI an das Projekt an.
  - `font: false` verhindert externe Font-Abhaengigkeit im lokalen Betrieb.
  - Aktivierte Material-Features:
    `navigation.tabs`, `navigation.sections`, `navigation.indexes`,
    `navigation.top`, `navigation.footer`, `toc.follow`, `search.highlight`,
    `search.suggest`, `content.code.copy`, `content.code.select`.
  - Helle und dunkle Palette mit `indigo`/`teal`.
  - Markdown-Extensions fuer Material-nahe Inhaltsbausteine:
    `pymdownx.details`, `pymdownx.highlight`, `pymdownx.inlinehilite`,
    `pymdownx.superfences` und `pymdownx.tabbed`.
- `docs/index.md`:
  - Die Startseite nennt Material for MkDocs als Standard-Theme und fasst die
    neuen UX-Funktionen knapp zusammen.
- `src/aion/mkdocs_support.py`:
  - Erkennt jetzt zwei Distributionen: `mkdocs` und `mkdocs-material`.
  - Prueft beide Docs-Dependency-Deklarationen in optionalen Dependencies und
    Dependency-Groups.
  - Prueft `theme.name: material`, Palette und die konfigurierte
    Material-Feature-Abdeckung.
  - Doctor/GUI-Ausgabe nennt Material-Distribution, Version, Theme-Status,
    Feature-Zahl und Palette.
- Tests:
  - `tests/test_mkdocs_support.py` prueft Material-Installationserkennung,
    Dependency-Deklaration, Theme-Aktivierung, Palette, Features und
    Startseitenhinweis.
  - `tests/test_package_info.py` prueft die erweiterte Docs-Dependency-Gruppe.

Bewusst nicht umgesetzt:

- Kein automatischer Docs-Build in pre-commit. Die Quelle verbessert die
  Site-Ergonomie, aber ein Material-Build bleibt durch die Docs-Gruppe ein
  expliziter Lauf.
- Kein Live-Build, solange `mkdocs`/`mkdocs-material` in der lokalen Runtime
  nicht installiert sind. Doctor/GUI zeigen stattdessen die fehlende Runtime
  und die exakten Build-/Preview-Kommandos.

Auswirkung in GUI/Modell:

- GUI: Der Status-Tab zeigt im MkDocs-Block jetzt auch Material-Installation,
  Material-Dependency, aktives Theme, Feature-Abdeckung und Palette.
- CLI: `aion doctor` zeigt dieselbe Material-Diagnose.
- Modell/Training: keine Architektur-, MoE- oder Trainingsaenderung.
- Dokumentation: Die Markdown-Handbuecher haben jetzt einen klaren modernen
  Site-Standard mit Navigation, Suche, Code-Aktionen und Material-nahen
  Markdown-Komponenten.

Checks:

- `AI\python.bat -m pytest tests\test_mkdocs_support.py tests\test_package_info.py`
- `AI\python.bat -m mkdocs --version`: fehlgeschlagen, MkDocs nicht installiert.
- `AI\python.bat -m pip show mkdocs-material`: fehlgeschlagen, Material for
  MkDocs nicht installiert.
- `AI\python.bat -m black --config pyproject.toml --check .`
- `AI\python.bat -m ruff format --check .`
- `AI\python.bat -m ruff check .`
- `AI\python.bat -m mypy`
- `AI\python.bat -m pytest`
- `AI\python.bat -m aion.cli doctor`
- `AI\python.bat -m pre_commit run --all-files`
- Noch offen bis direkt vor dem Commit:
  - `git diff --check`

Naechste Quelle:

- `se41` Pydantic Docs.

## se41 - Pydantic Docs

Quelle:

- Lokale Datei:
  `..\_research\downloaded_sources\software_engineering\se41_Pydantic_Docs.html`
- Original:
  `https://docs.pydantic.dev/latest/`

Kernaussagen der Quelle:

- Pydantic validiert Daten anhand von Python-Type-Hints.
- `BaseModel` ist der zentrale Modelltyp fuer strukturierte Validierung.
- `Field` beschreibt Feldgrenzen, Defaults und Schema-Metadaten.
- `ValidationError` fasst Validierungsfehler strukturiert zusammen.
- `TypeAdapter` erlaubt Validierung auch ausserhalb direkter
  `BaseModel(...)`-Initialisierung.
- Pydantic unterscheidet Strict und Lax Mode: Strict Mode vermeidet stille
  Typkonvertierung.
- Pydantic kann JSON Schema aus den Typen und Feldregeln erzeugen.

Entscheidung fuer Aion:

- Pydantic wird als echte Runtime-Abhaengigkeit aufgenommen, nicht als
  optionaler Nebenpfad.
- Der erste Einsatzpunkt ist `ModelConfig`, weil dort MoE-, LoRA-, RoPE-,
  MTP- und Architekturparameter zusammenkommen.
- Die bestehende Dataclass bleibt als interne Laufzeitform erhalten, aber
  Validierung an den Grenzen laeuft ueber Pydantic v2.
- Checkpoint-`model_config` wird beim Laden ueber denselben Pydantic-Pfad
  validiert, damit defekte oder falsch typisierte Checkpoints frueh und klar
  scheitern.
- Strict Mode ist bewusst aktiv: Ein String wie `"256"` soll nicht heimlich zu
  einem Integer fuer `embed_dim` werden.

Code-/Datei-Verfeinerung aus dieser Quelle:

- `pyproject.toml`:
  - Neue Runtime-Abhaengigkeit `pydantic>=2.12`.
- Lokale Runtime:
  - Vorher war Pydantic nicht installiert.
  - Der erste Sandbox-Installationsversuch scheiterte an blockiertem Socket.
  - Nach Freigabe wurde Pydantic lokal installiert.
  - `AI\python.bat -m pip show pydantic` meldet Version `2.13.4`.
- `src/aion/config.py`:
  - Neues `ModelConfigSchema(BaseModel)` mit
    `ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)`.
  - Feldgrenzen ueber `Field`, z.B. Mindestwerte fuer `vocab_size`,
    `context_length`, `num_heads`, `num_experts`, `experts_per_token`,
    nichtnegative Loss-Gewichte und `lora_dropout < 1`.
  - `field_validator` normalisiert `lora_target_modules` aus String,
    Liste oder Tuple, lehnt aber Nicht-Strings im Strict-Kontext ab.
  - `model_validator` prueft Cross-Field-Regeln:
    `embed_dim % num_heads == 0`, gerade RoPE-`head_dim` und
    `experts_per_token <= num_experts`.
  - `MODEL_CONFIG_ADAPTER = TypeAdapter(ModelConfigSchema)` validiert rohe
    Mappings.
  - `validate_model_config_data(...)` gibt eine normalisierte `ModelConfig`
    zurueck.
  - `model_config_json_schema()` exportiert JSON Schema fuer die
    Modellkonfiguration.
  - `format_model_config_schema_summary()` erzeugt eine Doctor-/GUI-Sektion.
  - `ModelConfig.validate()` delegiert an Pydantic und schreibt normalisierte
    Werte zurueck in die Dataclass.
- `src/aion/checkpoint.py`:
  - Checkpoint-`model_config` wird nach Legacy-Default-Ergaenzung ueber
    `validate_model_config_data(...)` validiert.
- CLI:
  - `aion doctor` zeigt jetzt `Pydantic Config Schema` mit Distribution,
    Version, Strict-/Extra-Vertrag, JSON-Schema und Cross-Field-Regeln.
- GUI:
  - Der Status-/Hardware-Tab zeigt denselben Pydantic-Config-Block.
- Tests:
  - `tests/test_config.py` prueft Strict-Type-Fehler, unbekannte Felder,
    LoRA-Target-Normalisierung, Ablehnung von Nicht-String-Targets,
    JSON-Schema-Inhalte und die Summary.
  - `tests/test_checkpoint.py` laeuft gegen den neuen Validierungspfad und
    sichert Legacy-Checkpoint-Kompatibilitaet.
  - `tests/test_package_info.py` prueft `pydantic>=2.12` als Runtime-
    Dependency.

Bewusst nicht umgesetzt:

- Kein kompletter Ersatz aller Dataclasses durch Pydantic-Modelle. Fuer den
  Trainingsloop bleiben einfache mutable Dataclasses praktisch; Pydantic sitzt
  an den Validierungsgrenzen.
- Kein `pydantic-settings`, weil die gelesene Quelle als lokale Startquelle
  diese Settings-Schicht nicht als konkret gelesenen Schwerpunkt geliefert hat.
  Environment-Konfiguration bleibt in `aion.twelve_factor`.

Auswirkung in GUI/Modell:

- GUI: Der Status-Tab zeigt, welche Pydantic-Version aktiv ist und dass
  `ModelConfig` strict und ohne unbekannte Extra-Felder validiert wird.
- CLI: `aion doctor` zeigt denselben Pydantic-Block.
- Modell: MoE-/LoRA-/RoPE-Konfigurationen werden strenger validiert, bevor ein
  Modell aus Config oder Checkpoint gebaut wird.
- Training: Falsch typisierte oder unzulaessige Architekturwerte fallen frueher
  mit einer strukturierten Fehlermeldung auf.

Checks:

- `AI\python.bat -m pip show pydantic`: zuerst nicht installiert.
- `AI\python.bat -m pip install "pydantic>=2.12"`: zuerst durch
  Sandbox-Netzwerkblockade fehlgeschlagen, danach mit Freigabe erfolgreich.
- `AI\python.bat -m pip show pydantic`: Version `2.13.4`.
- `AI\python.bat -m pytest tests\test_config.py tests\test_checkpoint.py tests\test_package_info.py tests\test_cli_parser.py`
- `AI\python.bat -m mypy`
- `AI\python.bat -m black --config pyproject.toml --check .`
- `AI\python.bat -m ruff format --check .`
- `AI\python.bat -m ruff check .`
- `AI\python.bat -m pytest`
- `AI\python.bat -m aion.cli doctor`
- `AI\python.bat -m pre_commit run --all-files`
- Noch offen bis direkt vor dem Commit:
  - `git diff --check`

Naechste Quelle:

- `se42` Typer Docs.

## se42 - Typer Docs

Quelle:

- Lokale Datei:
  `..\_research\downloaded_sources\software_engineering\se42_Typer_Docs.html`
- Original:
  `https://typer.tiangolo.com/`

Kernaussagen der Quelle:

- Typer baut CLIs aus Python-Type-Hints.
- Typer basiert auf Click.
- Typer unterstuetzt Options, Arguments und Subcommands.
- Typer bietet automatische Help-Ausgabe und Shell-Completion.
- Die lokale Quelle nennt Rich als Abhaengigkeit fuer schoenere Fehler- und
  Terminalausgaben.
- Fuer Aion passt Typer besonders fuer neue, klar typisierte Hilfs-CLIs, nicht
  als riskanter Komplettumbau des bereits breiten `argparse`-Trainingspfads.

Entscheidung fuer Aion:

- Der bestehende `aion`-CLI-Befehl bleibt bei `argparse`, weil er viele
  Trainings-, Daten- und Serving-Kommandos bereits stabil abdeckt und in `se03`
  gezielt verbessert wurde.
- Typer wird als kleiner typed Neben-Entry-Point eingefuehrt:
  `aion-typer`.
- Der neue Entry-Point wiederverwendet bestehende Diagnose- und Schema-
  Funktionen, statt Logik zu duplizieren.
- Der erste praktische Typer-Nutzen ist ein typed Schema-/Diagnosepfad:
  JSON-Version, Doctor-Delegation und ModelConfig-JSON-Schema aus `se41`.

Code-/Datei-Verfeinerung aus dieser Quelle:

- `pyproject.toml`:
  - Neuer Console-Script-Entry-Point:
    `aion-typer = "aion.typer_cli:main"`.
  - `typer>=0.12` war bereits Runtime-Abhaengigkeit; lokal installiert ist
    Typer `0.25.1` mit Click `8.4.0` und Rich `15.0.0`.
- `src/aion/typer_cli.py`:
  - Neue Typer-App mit `no_args_is_help=True`, Completion und Rich-Markup.
  - `version --json` gibt die Aion-Version maschinenlesbar aus.
  - `doctor` delegiert an den bestehenden Doctor-Report.
  - `typer-status` zeigt Typer-/Click-/Rich-Readiness.
  - `schema model-config` druckt oder schreibt das Pydantic-JSON-Schema der
    Modellkonfiguration.
  - Direkter Modulstart via `python -m aion.typer_cli`.
- `src/aion/typer_support.py`:
  - Neues Diagnostikmodul fuer Typer, Click, Rich, Completion und typed
    Commands.
  - `format_typer_runtime_summary()` wird von CLI und GUI genutzt.
- CLI:
  - `aion doctor` zeigt jetzt eine `Typer CLI:`-Sektion.
- GUI:
  - Der Status-/Hardware-Tab zeigt dieselbe Typer-Readiness.
- Tests:
  - `tests/test_typer_cli.py` prueft Runtime-Summary, `version --json`,
    Schema-JSON, Schema-Dateiausgabe und Doctor-Delegation.
  - `tests/test_package_info.py` prueft den neuen Console-Script.
  - `tests/test_public_api.py` nimmt `aion.typer_support` in die
    Public-API-/Docstring-Kontrolle auf.

Bewusst nicht umgesetzt:

- Kein Vollwechsel von `argparse` auf Typer. Das waere ein grosser
  Oberflaechenbruch ohne unmittelbaren Nutzen fuer Training/Serving.
- Keine doppelte Implementierung aller bestehenden `aion`-Subcommands.
  Typer dient zuerst als typed Erweiterungsflaeche fuer neue, kleine Befehle.

Auswirkung in GUI/Modell:

- GUI: Der Status-Tab zeigt Typer, Click, Rich, Completion und die typed
  Befehle.
- CLI: `aion doctor` zeigt dieselbe Typer-Readiness.
- Neue CLI-Flaeche: `aion-typer` beziehungsweise
  `python -m aion.typer_cli`.
- Modell/Training: keine Architektur- oder Trainingsaenderung. Indirekt hilft
  `schema model-config`, weil die Modellkonfiguration aus `se41` als JSON
  Schema fuer Tools/Docs exportierbar ist.

Checks:

- `AI\python.bat -m pip show typer click rich`: Typer `0.25.1`, Click `8.4.0`,
  Rich `15.0.0`.
- `AI\python.bat -m pytest tests\test_typer_cli.py tests\test_package_info.py tests\test_public_api.py tests\test_cli_parser.py`
- `AI\python.bat -m mypy`
- `AI\python.bat -m ruff check src\aion\typer_cli.py src\aion\typer_support.py tests\test_typer_cli.py tests\test_public_api.py tests\test_package_info.py`
- `AI\python.bat -m aion.typer_cli version --json`
- `AI\python.bat -m aion.typer_cli schema model-config --compact`
- `AI\python.bat -m black --config pyproject.toml --check .`
- `AI\python.bat -m ruff format --check .`
- `AI\python.bat -m ruff check .`
- `AI\python.bat -m pytest`
- `AI\python.bat -m aion.cli doctor`
- `AI\python.bat -m pre_commit run --all-files`
- Noch offen bis direkt vor dem Commit:
  - `git diff --check`

Naechste Quelle:

- `se43` Rich Docs.

## se43 - Rich Docs

Quelle:

- Lokale Datei:
  `..\_research\downloaded_sources\software_engineering\se43_Rich_Docs.html`
- Original:
  `https://rich.readthedocs.io/en/stable/`

Kernaussagen der Quelle:

- Die lokale Datei ist die Rich-Dokumentationsstartseite und ein Inhaltsindex.
- Sichtbar sind die fuer Aion relevanten Terminalbausteine: Console API,
  Pretty Printing, Logging Handler, Traceback, Markdown, Panel, Progress
  Display, Syntax und Tables.
- Rich passt besonders dort, wo Diagnose- oder CLI-Ausgaben strukturiert,
  tabellarisch und spaeter farb-/terminalfaehig sein sollen.
- Fuer Aion ist daraus zuerst eine kleine, pruefbare Diagnoseflaeche sinnvoll:
  Rich-Version, Komponentenvertrag und ein gerenderter Tabellenpfad.

Entscheidung fuer Aion:

- Rich bleibt normale Runtime-Abhaengigkeit, weil Typer und Terminalausgaben
  es bereits sinnvoll nutzen.
- Aion bekommt ein eigenes kleines `rich_support`-Modul statt Rich-Aufrufe in
  CLI, GUI und Tests zu verstreuen.
- Der Haupt-Doctor und der GUI-Status bleiben plain-text-freundlich, damit Logs
  kopierbar bleiben.
- Die Typer-Neben-CLI bekommt mit `rich-status` den bewusst Rich-gerenderten
  Tabellenpfad.

Code-/Datei-Verfeinerung aus dieser Quelle:

- `src/aion/rich_support.py`:
  - Neues Diagnostikmodul fuer Rich-Version, Console-Recording und die
    genutzten Bausteine Console, Table, Panel, Progress, Traceback, Logging,
    Markdown, Syntax und Pretty.
  - `format_rich_runtime_summary()` liefert eine stabile Plain-Text-Sektion
    fuer Doctor und GUI.
  - `render_rich_runtime_table()` rendert dieselbe Readiness als Rich-Panel mit
    Tabelle und gibt den Text fuer Tests/CLI aus.
- `src/aion/cli.py`:
  - `aion doctor` zeigt jetzt eine `Rich Terminal:`-Sektion.
- `src/aion/gui.py`:
  - Der Hardware-/Status-Tab zeigt dieselbe Rich-Readiness.
- `src/aion/typer_cli.py`:
  - Neuer Befehl `rich-status`, der die Rich-Tabelle ausgibt.
- `src/aion/typer_support.py`:
  - Die typed Commandliste enthaelt jetzt `rich-status`.
- `docs/sphinx/api.rst`:
  - `aion.rich_support` ist in der leichten API-Referenz enthalten.
- Tests:
  - `tests/test_rich_support.py` prueft Summary, fehlende Rich-Distribution
    und Tabellenrendering.
  - `tests/test_typer_cli.py` prueft den neuen `rich-status`-Befehl.
  - `tests/test_public_api.py` nimmt `aion.rich_support` in die
    Public-API-/Docstring-Kontrolle auf.

Bewusst nicht umgesetzt:

- Kein globales Installieren eines Rich-Traceback-Hooks beim Import. Das waere
  eine Seiteneffekt-Entscheidung fuer alle CLI-/Testprozesse.
- Kein Umbau aller `print(...)`-Ausgaben auf Rich. Der bestehende grosse
  `argparse`-Trainingspfad bleibt fuer Logs und Tests bewusst schlicht.
- Kein falsches Versprechen von Live-Progress fuer lange Trainingsjobs. Solche
  Progress-UIs brauchen spaeter eine eigene, prozesssichere Integration.

Auswirkung in GUI/Modell:

- GUI: Der Status-Tab zeigt Rich-Version, Console-Recording und die
  vorgesehenen Terminalbausteine.
- CLI: `aion doctor` zeigt dieselbe Rich-Sektion.
- Typer-CLI: `aion-typer rich-status` beziehungsweise
  `python -m aion.typer_cli rich-status` rendert eine Rich-Tabelle.
- Modell/Training: keine Architektur- oder Trainingsaenderung. Die Aenderung
  verbessert Diagnostik und Bedienbarkeit, nicht die Modellgewichte.

Checks:

- `AI\python.bat -m pytest tests\test_rich_support.py tests\test_typer_cli.py tests\test_public_api.py`
- `AI\python.bat -m ruff check src\aion\rich_support.py src\aion\typer_cli.py src\aion\typer_support.py src\aion\cli.py src\aion\gui.py tests\test_rich_support.py tests\test_typer_cli.py tests\test_public_api.py`
- `AI\python.bat -m ruff format --check src\aion\rich_support.py src\aion\typer_cli.py src\aion\typer_support.py src\aion\cli.py src\aion\gui.py tests\test_rich_support.py tests\test_typer_cli.py tests\test_public_api.py`
- `AI\python.bat -m aion.typer_cli rich-status`
- `AI\python.bat -m mypy`
- `AI\python.bat -m black --config pyproject.toml --check .`
- `AI\python.bat -m ruff format --check .`
- `AI\python.bat -m ruff check .`
- `AI\python.bat -m pytest` (385 Tests)
- `AI\python.bat -m aion.cli doctor`
- `AI\python.bat -m pre_commit run --all-files`
- `git diff --check`

Naechste Quelle:

- `se44` Hydra Docs.

## se44 - Hydra Docs

Quelle:

- Lokale Datei:
  `..\_research\downloaded_sources\software_engineering\se44_Hydra_Docs.html`
- Original:
  `https://hydra.cc/docs/intro/`

Kernaussagen der Quelle:

- Hydra ist ein Python-Framework fuer Forschungs- und andere komplexe
  Anwendungen.
- Der Kern ist dynamische hierarchische Konfiguration durch Composition.
- Konfigurationen koennen aus Dateien kommen und per Kommandozeile
  ueberschrieben werden.
- Die Quelle nennt Config Groups fuer austauschbare Konfigurationsbaeume.
- `--multirun` startet mehrere Jobs mit unterschiedlichen Argumenten.
- Die lokale Seite zeigt OmegaConf als darunterliegendes Config-Objekt, aber
  OmegaConf selbst ist die naechste Quelle (`se45`).
- Die lokale Versionsuebersicht nennt fuer Hydra 1.3 Python bis 3.11; Aion
  laeuft aktuell mit Python 3.14. Deshalb wird hier zuerst der stabile
  Config-Vertrag umgesetzt, ohne `hydra-core` als harte Runtime-Abhaengigkeit
  zu erzwingen.

Entscheidung fuer Aion:

- Aion uebernimmt den praktischen Hydra-Kern fuer Modellvarianten:
  Dotlist-/`key=value`-Overrides, validierte Composition und einfache
  Multirun-Sweeps.
- Die Composition wird auf `ModelConfig` begrenzt, weil diese seit `se41`
  bereits strikt ueber Pydantic validiert wird.
- Kein automatischer Trainings-Multirun. Aion gibt zuerst JSON-Konfigurationen
  aus, damit Experimente vor dem Lauf nachvollziehbar und pruefbar bleiben.
- Kein YAML-/OmegaConf-Format in dieser Runde. Das gehoert in `se45`.

Code-/Datei-Verfeinerung aus dieser Quelle:

- `src/aion/hydra_support.py`:
  - Neues Modul fuer Hydra-artige Konfigurationskomposition.
  - `parse_hydra_override(...)` liest `key=value`-Overrides mit Dotlist-Pfaden.
  - `apply_model_config_overrides(...)` setzt `model.<feld>=wert` auf eine
    Basiskonfiguration und validiert anschliessend mit der strikten Pydantic-
    `ModelConfig`.
  - `expand_hydra_multirun_overrides(...)` erweitert einfache Komma-Sweeps zu
    kartesischen Override-Kombinationen.
  - `format_hydra_config_summary()` meldet Doctor/GUI-Readiness und den
    Compose-Befehl.
- `src/aion/cli.py`:
  - Neuer Befehl `compose-model-config`.
  - `--override` ist mehrfach nutzbar, z.B. `model.embed_dim=384`.
  - `--multirun` expandiert Komma-Sweeps und gibt eine JSON-Liste aus.
  - `--output` schreibt die JSON-Ausgabe in eine Datei.
  - `aion doctor` zeigt jetzt `Hydra Config Composition`.
- `src/aion/gui.py`:
  - Der Status-/Hardware-Tab zeigt dieselbe Hydra-Composition-Readiness.
- `docs/sphinx/api.rst`:
  - `aion.hydra_support` ist in der leichten API-Referenz enthalten.
- `docs/BEFEHLE.md`:
  - Neuer Abschnitt fuer `compose-model-config` mit Einzel- und Multirun-
    Beispiel.
- Tests:
  - `tests/test_hydra_support.py` prueft Override-Parsing, Pydantic-
    Validierung, unbekannte Felder, Multirun-Expansion und Summary.
  - `tests/test_cli_parser.py` prueft Parser und echten JSON-Output.
  - `tests/test_public_api.py` nimmt `aion.hydra_support` in die
    Public-API-/Docstring-Kontrolle auf.

Bewusst nicht umgesetzt:

- Kein harter `hydra-core`-Dependency-Eintrag, weil die lokale Hydra-Seite fuer
  stabile Versionen Python-Versionen bis 3.11 nennt, waehrend Aion lokal mit
  Python 3.14 laeuft.
- Keine YAML-/OmegaConf-Configdateien in dieser Runde; `se45` ist genau dafuer
  die naechste Quelle.
- Kein automatischer Sweep-Trainer. Aion erzeugt zunaechst validierte
  Konfigurationen, damit Multirun-Experimente nicht unkontrolliert Jobs starten.

Auswirkung in GUI/Modell:

- GUI: Der Status-Tab zeigt die Hydra-artige Config-Composition-Faehigkeit und
  den Beispielbefehl.
- CLI: `aion compose-model-config` erzeugt validierte JSON-ModelConfigs.
- Modell: Keine Gewichte oder Architekturpfade wurden direkt veraendert.
  Indirekt verbessert die Aenderung reproduzierbare MoE-/LoRA-/RoPE-Varianten,
  weil fehlerhafte Overrides vor dem Training abbrechen.

Checks:

- `AI\python.bat -m pytest tests\test_hydra_support.py tests\test_cli_parser.py tests\test_public_api.py`
- `AI\python.bat -m ruff check src\aion\hydra_support.py src\aion\cli.py src\aion\gui.py tests\test_hydra_support.py tests\test_cli_parser.py tests\test_public_api.py`
- `AI\python.bat -m ruff format --check src\aion\hydra_support.py src\aion\cli.py src\aion\gui.py tests\test_hydra_support.py tests\test_cli_parser.py tests\test_public_api.py`
- `AI\python.bat -m mypy src\aion\hydra_support.py`
- `AI\python.bat -m aion.cli compose-model-config --override model.embed_dim=128 --override model.num_heads=4`
- `AI\python.bat -m aion.cli compose-model-config --override model.embed_dim=128,256 --override model.num_heads=4 --multirun`
- `AI\python.bat -m mypy`
- `AI\python.bat -m black --config pyproject.toml --check .`
- `AI\python.bat -m ruff format --check .`
- `AI\python.bat -m ruff check .`
- `AI\python.bat -m pytest` (392 Tests)
- `AI\python.bat -m aion.cli doctor`
- `AI\python.bat -m pre_commit run --all-files`
- `git diff --check`

Naechste Quelle:

- `se45` OmegaConf Docs.

## se45 - OmegaConf Docs

Quelle:

- Lokale Datei:
  `..\_research\downloaded_sources\software_engineering\se45_OmegaConf_Docs.html`
- Original:
  `https://omegaconf.readthedocs.io/en/latest/`

Kernaussagen der Quelle:

- OmegaConf ist ein YAML-basiertes hierarchisches Konfigurationssystem.
- Die lokale Quelle nennt das Zusammenfuehren mehrerer Konfigurationsquellen:
  Dateien, CLI-Argumente und Environment-Variablen.
- OmegaConf bietet eine einheitliche API unabhaengig davon, wie die
  Konfiguration erzeugt wurde.
- Die Inhaltsstruktur nennt Variable Interpolation, Merging, Resolver,
  Missing-Mandatory-Werte und Structured Configs.
- Fuer Aion ist besonders relevant: Modellvarianten sollen aus versionierbarer
  YAML plus Dotlist-Overrides entstehen, bevor ein Trainingslauf startet.

Entscheidung fuer Aion:

- `aion compose-model-config` nutzt OmegaConf jetzt als Standard-Composition-
  Schicht fuer YAML, Dotlists, Merge und Interpolation.
- Aions strikte Pydantic-`ModelConfig` bleibt die finale Validierungsgrenze,
  weil sie bereits MoE-/RoPE-/LoRA-Cross-Field-Regeln enthaelt.
- OmegaConfs `structured(...)` wird nicht direkt auf `ModelConfig` angewendet:
  Die lokale Runtime akzeptiert Aions `Literal[...]`-Felder dort nicht. Darum
  ist die robuste Umsetzung OmegaConf fuer Composition und Pydantic fuer
  Typ-/Fachvalidierung.
- `???`-Pflichtwerte werden vor dem Merge hart abgelehnt, damit Defaults solche
  fehlenden Werte nicht verdecken.

Code-/Datei-Verfeinerung aus dieser Quelle:

- `pyproject.toml`:
  - `omegaconf>=2.3` ist Runtime-Abhaengigkeit.
- `src/aion/omegaconf_support.py`:
  - Neues Modul fuer OmegaConf-basierte `ModelConfig`-Composition.
  - `compose_model_config_with_omegaconf(...)` laedt optionale YAML-Dateien,
    akzeptiert `model:`-Abschnitt oder flache `ModelConfig`-YAML, normalisiert
    unprefixed Dotlists wie `embed_dim=160` zu `model.embed_dim=160`, merged
    alles mit OmegaConf und loest Interpolationen auf.
  - Missing-Mandatory-Werte wie `???` werden vor dem Merge als Fehler gemeldet.
  - Das Ergebnis wird ueber `validate_model_config_data(...)` strikt gegen
    Pydantic validiert.
  - `format_omegaconf_config_summary()` meldet Doctor-/GUI-Readiness.
- `src/aion/cli.py`:
  - `compose-model-config` hat jetzt `--config`.
  - Einzel- und Multirun-Ausgabe laufen ueber OmegaConf + Pydantic.
  - `aion doctor` zeigt `OmegaConf ModelConfig Composition`.
- `src/aion/gui.py`:
  - Der Status-/Hardware-Tab zeigt dieselbe OmegaConf-Sektion.
- `docs/BEFEHLE.md`:
  - Der Compose-Abschnitt dokumentiert YAML, Dotlist, Interpolation,
    Pflichtwerte und Pydantic-Validierung.
- `docs/sphinx/api.rst`:
  - `aion.omegaconf_support` ist in der leichten API-Referenz enthalten.
- Tests:
  - `tests/test_omegaconf_support.py` prueft YAML mit `model:`, flache YAML,
    Interpolation, `???`, unprefixed Dotlists und Summary.
  - `tests/test_cli_parser.py` prueft Parser und echte CLI-Ausgabe mit
    `--config`.
  - `tests/test_package_info.py` sichert die Runtime-Abhaengigkeit.
  - `tests/test_public_api.py` nimmt das Modul in die Public-API-/Docstring-
    Kontrolle auf.

Bewusst nicht umgesetzt:

- Keine automatische Environment-Resolver-Policy fuer Modellparameter. Das
  Projekt hat seit `se34` einen eigenen Environment-Vertrag; direkte Env-
  Einbindung in Modellarchitektur bleibt spaeteren, streng dokumentierten
  Experiment-Configs vorbehalten.
- Keine direkte OmegaConf-Structured-Config-Dataclass fuer `ModelConfig`, weil
  die lokale OmegaConf-Version Aions `Literal[...]`-Felder dort nicht akzeptiert.
- Kein automatisches Training aus YAML. Der Befehl erzeugt zunaechst pruefbares
  JSON, damit Experimente nachvollziehbar bleiben.

Auswirkung in GUI/Modell:

- GUI: Der Status-Tab zeigt OmegaConf-Version, Features und Compose-Beispiel.
- CLI: `aion compose-model-config --config configs/model.yaml --override ...`
  erzeugt validierte JSON-ModelConfigs.
- Modell: Keine Gewichte oder Architekturpfade wurden direkt veraendert. Die
  Aenderung macht MoE-/LoRA-/RoPE-Konfigurationen reproduzierbarer und
  verhindert fehlerhafte Trainingsstarts.

Checks:

- `AI\python.bat -m pytest tests\test_omegaconf_support.py tests\test_hydra_support.py tests\test_cli_parser.py tests\test_package_info.py tests\test_public_api.py`
- `AI\python.bat -m ruff check src\aion\omegaconf_support.py src\aion\cli.py src\aion\gui.py tests\test_omegaconf_support.py tests\test_cli_parser.py tests\test_package_info.py tests\test_public_api.py`
- `AI\python.bat -m ruff format --check src\aion\omegaconf_support.py src\aion\cli.py src\aion\gui.py tests\test_omegaconf_support.py tests\test_cli_parser.py tests\test_package_info.py tests\test_public_api.py`
- `AI\python.bat -m mypy src\aion\omegaconf_support.py`
- `AI\python.bat -m aion.cli compose-model-config --override embed_dim=128 --override num_heads=4`
- `AI\python.bat -m mypy`
- `AI\python.bat -m black --config pyproject.toml --check .`
- `AI\python.bat -m ruff format --check .`
- `AI\python.bat -m ruff check .`
- `AI\python.bat -m pytest`
- `AI\python.bat -m aion.cli doctor`
- `AI\python.bat -m pre_commit run --all-files`
- `git diff --check`

Naechste Quelle:

- `se46` MLflow Docs.

## se46 - MLflow Docs

Quelle:

- Lokale Datei:
  `..\_research\downloaded_sources\software_engineering\se46_MLflow_Docs.html`
- Original:
  `https://mlflow.org/docs/latest/index.html`

Kernaussagen der Quelle:

- Die lokale Datei ist eine Docusaurus-Startseite, kein tiefes API-Kapitel.
- Die Seite beschreibt MLflow als AI-Plattform mit zwei Hauptbereichen:
  `LLMs & Agents` und `Machine Learning`.
- Fuer LLMs/Agents nennt die Quelle Observability, Prompt Management,
  Foundation-Model-Deployment und Evaluation Frameworks.
- Fuer klassische ML-Workflows nennt die Quelle Experiment Tracking, Model
  Packaging, Registry Management, Deployment und Hyperparameter Tuning.
- Die Meta-Beschreibung nennt ausserdem LLM Tracing, Agent Evaluation, Prompt
  Management, AI Governance, Experiment Tracking und Model Registry.

Entscheidung fuer Aion:

- Aion uebernimmt in dieser Runde den robusten MLflow-Kern, der direkt zu
  vorhandenen Trainingsartefakten passt: Run-zentrierte Parameter, Metriken,
  Metrik-Historie und Artefakte.
- Kein falscher MLflow-Server, keine Registry und kein Deployment werden
  behauptet. Die lokale Quelle ist dafuer zu allgemein und `mlflow` ist in der
  aktuellen Runtime nicht installiert.
- Stattdessen schreibt Aion einen MLflow-nahen lokalen Run-Export, der spaeter
  eindeutig auf `mlflow.log_params`, `mlflow.log_metrics`,
  `mlflow.log_metric(..., step=...)` und `mlflow.log_artifacts` abgebildet
  werden kann.
- `mlflow>=3.0` wird als `tracking`-Extra deklariert, damit echte MLflow-
  Nutzung bewusst installierbar ist, ohne die normale lokale Trainingsruntime
  schwerer zu machen.

Code-/Datei-Verfeinerung aus dieser Quelle:

- `pyproject.toml`:
  - Neues Optional-Extra `tracking = ["mlflow>=3.0"]`.
- `src/aion/mlflow_support.py`:
  - Neues Modul fuer MLflow-nahe Run-Exports.
  - `build_mlflow_run_export(...)` liest `training_recipe.json`,
    `trainer_metrics.jsonl`, `train_results.json`, `all_results.json`,
    `evaluation_report.json` und lokale Artefakte.
  - Parameter werden aus der Recipe-/Evaluation-Struktur flach als
    MLflow-`params` exportiert.
  - Finale numerische Metriken und letzte History-Werte werden als `metrics`
    exportiert.
  - Alle finiten schrittweisen Metrikwerte werden als `metric_history` mit
    optionalem Step exportiert.
  - Lokale Dateien im Checkpoint-Ordner werden als `artifacts` gelistet.
  - `render_mlflow_run_markdown(...)` erzeugt eine lesbare Markdown-
    Zusammenfassung.
  - `format_mlflow_runtime_summary()` meldet Doctor-/GUI-Readiness und den
    Installationshinweis fuer das Tracking-Extra.
- `src/aion/train.py`:
  - Trainingsende schreibt jetzt automatisch `mlflow_run.json` und
    `mlflow_run.md` in den Checkpoint-Ordner.
- `src/aion/cli.py`:
  - Neuer Befehl `mlflow-export`.
  - Bestehende Checkpoint-Ordner koennen nachtraeglich exportiert werden.
  - `aion doctor` zeigt `MLflow Tracking`.
- `src/aion/gui.py`:
  - Der Status-/Hardware-Tab zeigt dieselbe MLflow-Tracking-Sektion.
- `docs/BEFEHLE.md`:
  - Neuer Abschnitt fuer `mlflow-export` und Beschreibung der automatisch
    geschriebenen Exportdateien.
- `docs/sphinx/api.rst`:
  - `aion.mlflow_support` ist in der leichten API-Referenz enthalten.
- Tests:
  - `tests/test_mlflow_support.py` prueft Param-Extraktion, Metriken,
    Metrik-History, Artefakte, JSON-/Markdown-Ausgabe und Runtime-Summary.
  - `tests/test_cli_parser.py` prueft den echten `mlflow-export`-CLI-Pfad.
  - `tests/test_package_info.py` sichert das `tracking`-Extra.
  - `tests/test_public_api.py` nimmt `aion.mlflow_support` in die
    Public-API-/Docstring-Kontrolle auf.

Bewusst nicht umgesetzt:

- Kein Start eines MLflow-Tracking-Servers.
- Keine Model Registry und kein Deployment-Pfad, weil die lokale Quelle diese
  nur als Themen nennt, aber keinen konkreten, lokalen API-Vertrag liefert.
- Kein automatisches Hochladen grosser Checkpoints. Aion listet Artefakte
  reproduzierbar im Export; echtes `mlflow.log_artifacts` bleibt dem
  installierten Tracking-Extra vorbehalten.
- Kein LLM-Tracing fuer Inferenz in dieser Runde. Die Quelle nennt es, aber der
  vorhandene Codepfad hat zuerst den Trainings-/Experiment-Tracking-Bedarf.

Auswirkung in GUI/Modell:

- GUI: Der Status-Tab zeigt MLflow-Installationsstatus, Features,
  Exportbefehl und Tracking-Extra-Hinweis.
- CLI: `aion mlflow-export --checkpoint-dir ...` erzeugt `mlflow_run.json` und
  `mlflow_run.md`.
- Training: Jeder neue Lauf schreibt die MLflow-nahe Run-Beschreibung am Ende
  automatisch.
- Modell: Keine Architektur- oder Gewichtslogik wurde veraendert. Die
  Verbesserung betrifft Reproduzierbarkeit, Vergleichbarkeit und Experiment-
  Nachvollziehbarkeit.

Checks:

- `AI\python.bat -m pytest tests\test_mlflow_support.py tests\test_cli_parser.py tests\test_package_info.py tests\test_public_api.py tests\test_train_resources.py`
- `AI\python.bat -m ruff check src\aion\mlflow_support.py src\aion\cli.py src\aion\gui.py src\aion\train.py tests\test_mlflow_support.py tests\test_cli_parser.py tests\test_package_info.py tests\test_public_api.py`
- `AI\python.bat -m ruff format --check src\aion\mlflow_support.py src\aion\cli.py src\aion\gui.py src\aion\train.py tests\test_mlflow_support.py tests\test_cli_parser.py tests\test_package_info.py tests\test_public_api.py`
- `AI\python.bat -m mypy src\aion\mlflow_support.py`
- `AI\python.bat -m aion.cli mlflow-export --checkpoint-dir <tmp-checkpoint>`
- `AI\python.bat -m mypy`
- `AI\python.bat -m black --config pyproject.toml --check .`
- `AI\python.bat -m ruff format --check .`
- `AI\python.bat -m ruff check .`
- `AI\python.bat -m pytest`
- `AI\python.bat -m aion.cli doctor`
- `AI\python.bat -m pre_commit run --all-files`
- `git diff --check`

## se47 - DVC Docs

Status: komplett gelesen und umgesetzt.

Gepruefte lokale Quelle:

- `..\_research\downloaded_sources\software_engineering\se47_DVC_Docs.html`
- Original: https://dvc.org/doc

Quellen-Eindruecke:

- Die lokale DVC-Startseite beschreibt DVC als Versionskontrolle fuer
  Data-Science- und Machine-Learning-Projekte mit Git-aehnlicher lokaler
  Arbeitsweise.
- Die Seite selbst ist eine Gatsby-Startseite; technische Detailtexte stehen
  nur begrenzt im Body. Belastbar sichtbar sind aber die zentralen Doku-
  Bereiche: `Data Pipelines`, `Metrics, Parameters, and Plots`,
  `Experimenting Using Pipelines`, `Versioning Data and Models`, Pipeline-
  Definition/-Ausfuehrung, Experimente, Plot-Visualisierung und Sharing.
- Fuer Aion ist daraus die robuste naechste Stufe: ein Checkpoint-Ordner soll
  nicht nur als Tracking-Run, sondern auch als Pipeline-Stage beschreibbar
  werden: Daten rein, Modell-/Tokenizer-Artefakte raus, Metriken/Plots/Params
  explizit getrennt.

Entscheidung:

- Kein falscher DVC-Runner, kein automatisches `dvc init`, kein erfundenes
  `dvc.lock` und keine Remote-Konfiguration. Das wuerde ohne echte DVC-
  Installation/Projektinitialisierung Genauigkeit vortaeuschen.
- Stattdessen schreibt Aion einen DVC-nahen lokalen Export, der spaeter direkt
  in eine echte `dvc.yaml`-Stage uebernommen oder mit `dvc repro` verbunden
  werden kann.
- DVC wird als optionales Extra deklariert, weil das Paket schwerer ist als
  der normale lokale Aion-Startpfad.

Code-Umsetzung:

- `src/aion/dvc_support.py`:
  - Neues leichtes Modul fuer DVC-nahe Stage-Exports.
  - `build_dvc_stage_export(...)` liest `training_recipe.json`,
    `trainer_metrics.jsonl`, `train_results.json`, `all_results.json`,
    `evaluation_report.json` und lokale Checkpoint-Artefakte.
  - Der Export trennt:
    - `deps`: Trainingsdatenpfad, wenn bekannt.
    - `outs`: Checkpoint-/Tokenizer-Artefakte wie `.pt`, `.safetensors`,
      `tokenizer.json`, `latest.json`, `best.json`.
    - `metrics`: Ergebnis- und Evaluationsdateien.
    - `plots`: `trainer_metrics.jsonl`.
    - `params`: `training_recipe.json`.
  - `metric_values` sammelt numerische Werte aus Ergebnisdateien,
    Evaluation-Report und letzter Metrikhistorie.
  - `to_dict()` enthaelt eine explizite `dvc_mapping`-Sektion zu
    `dvc.yaml stages.<name>.*` und markiert, dass `dvc.lock` erst nach einem
    echten DVC-Lauf entsteht.
  - `write_dvc_stage_export(...)` schreibt `dvc_run.json` und `dvc_run.md`.
  - `format_dvc_runtime_summary()` meldet DVC-Installation, Features,
    Exportkommando und das Installations-Extra.

- `src/aion/train.py`:
  - Nach Evaluation- und MLflow-Export schreibt jeder Trainingslauf nun
    automatisch `dvc_run.json` und `dvc_run.md`.
  - Der Trainingsdatenpfad aus `TrainConfig.data` wird als DVC-Dependency
    uebergeben.

- `src/aion/cli.py`:
  - Neuer Befehl `aion dvc-export --checkpoint-dir ... --data ...`.
  - Optionen: `--stage-name`, `--cmd`, `--output`, `--markdown-output`.
  - `aion doctor` zeigt die neue `DVC Data Versioning`-Sektion.

- `src/aion/gui.py`:
  - Der Status-/Hardware-Tab zeigt dieselbe DVC-Readiness-Sektion wie
    `aion doctor`.

- `pyproject.toml`:
  - Neues Extra `[project.optional-dependencies].data-versioning` mit
    `dvc>=3.0`.

- `docs/sphinx/api.rst`:
  - `aion.dvc_support` ist in der leichten API-Referenz enthalten.

- `docs/BEFEHLE.md`:
  - Dokumentiert automatische `dvc_run.*`-Dateien am Trainingsende.
  - Dokumentiert `aion dvc-export` und die Grenze: kein echtes `dvc.lock`
    ohne echten DVC-Lauf.

Tests/Absicherung:

- `tests/test_dvc_support.py` prueft Stage-Kategorien, JSON-/Markdown-
  Ausgabe und Runtime-Summary fuer installierte/fehlende DVC-Runtime.
- `tests/test_cli_parser.py` prueft den neuen CLI-Befehl.
- `tests/test_package_info.py` prueft das neue `data-versioning`-Extra.
- `tests/test_public_api.py` und `tests/test_sphinx_support.py` sichern API-
  und Doku-Sichtbarkeit.

Wie es in GUI/Modell aussieht:

- Modell/Training: neue Laeufe hinterlassen im Checkpoint-Ordner neben
  `evaluation_report.*` und `mlflow_run.*` jetzt `dvc_run.json` und
  `dvc_run.md`.
- GUI: Im Status-Tab erscheint eine Sektion `DVC Data Versioning` mit
  Installationsstatus, Feature-Liste, Exportkommando und Installationshinweis.
- CLI: `aion dvc-export` macht vorhandene Checkpoint-Ordner nachtraeglich
  DVC-naeher dokumentierbar.

Noch bewusst offen:

- Kein Schreiben einer echten `dvc.yaml`, weil die Quelle in dieser lokalen
  Kopie nur die DVC-Startseite ist und ein vollwertiger DVC-Repo-Workflow
  Projektroot, DVC-Initialisierung und optional Remote-Konfiguration braucht.
- Kein `dvc repro`, kein `dvc exp`, keine Remote-Synchronisation, solange DVC
  nicht aktiv installiert und konfiguriert ist.

## se48 - Docker Python Guide

Status: komplett gelesen und umgesetzt.

Gepruefte lokale Quelle:

- `..\_research\downloaded_sources\software_engineering\se48_Docker_Python_Guide.html`
- Original: https://docs.docker.com/guides/python/

Quellen-Eindruecke:

- Die lokale Quelle ist die Startseite des Docker-Python-Guides, keine
  Dockerfile-Detailseite.
- Belastbar sichtbar ist der Workflow, den Docker fuer Python-Apps als Guide
  strukturiert:
  - Python-Anwendung containerisieren und ausfuehren.
  - Lokale Entwicklung einer Python-Anwendung mit Containern.
  - Linting, Formatting, Typing und Best Practices.
  - CI/CD fuer eine containerisierte Python-Anwendung mit GitHub Actions.
  - Lokales Kubernetes-Deployment zum Testen und Debuggen.
- Die Seite verlinkt Detailunterseiten wie `containerize`, `develop`,
  `lint-format-typing`, `configure-github-actions` und `deploy`; diese liegen
  lokal nicht als separate Quellen vor.

Entscheidung:

- Aion uebernimmt in dieser Runde den belegten Workflow und macht ihn
  diagnostisch/exportierbar.
- Kein Dockerfile, kein `compose.yaml`, kein Kubernetes-Manifest wird in dieser
  Runde erzeugt. Die konkrete Dockerfile-Syntax kommt quellenbasiert mit der
  naechsten Quelle `se49` Dockerfile Reference.
- Dadurch bleibt die Umsetzung wissenschaftlich sauber: aus einer Uebersichts-
  quelle entsteht ein Workflowplan, keine erfundene Container-Build-Datei.

Code-Umsetzung:

- `src/aion/docker_support.py`:
  - Neues leichtes Diagnose-/Planungsmodul.
  - `docker_runtime_info(...)` erkennt `docker`, liest `docker --version` und
    `docker compose version`, prueft `Dockerfile`, `compose.yaml`,
    `.dockerignore` und die vorhandene Python-GitHub-Actions-CI.
  - `format_docker_runtime_summary(...)` zeigt die Docker-Python-Workflow-
    Readiness fuer Doctor und GUI.
  - `build_docker_python_plan(...)` erzeugt einen Plan mit den aus der Quelle
    sichtbaren Stufen `containerize`, `develop`, `quality`, `ci_cd` und
    `local_kubernetes`.
  - `write_docker_python_plan(...)` schreibt `docker_python_plan.json` und
    `docker_python_plan.md`.

- `src/aion/cli.py`:
  - Neuer Befehl `aion docker-plan --output-dir reports/docker`.
  - Optionen: `--project-name`, `--image-name`, `--output`,
    `--markdown-output`.
  - `aion doctor` zeigt die neue `Docker Python Workflow`-Sektion.

- `src/aion/gui.py`:
  - Der Status-/Hardware-Tab zeigt dieselbe Docker-Workflow-Sektion.

- `docs/sphinx/api.rst`:
  - `aion.docker_support` ist in der leichten API-Referenz enthalten.

- `docs/BEFEHLE.md`:
  - Dokumentiert `aion docker-plan`, die erzeugten Dateien und die bewusste
    Grenze, dass Dockerfile-/Compose-Erzeugung erst nach `se49` folgt.

Tests/Absicherung:

- `tests/test_docker_support.py` prueft fehlende Docker-Runtime, Versions-
  erkennung, Datei-Readiness, Planstufen sowie JSON-/Markdown-Ausgabe.
- `tests/test_cli_parser.py` prueft `aion docker-plan`.
- `tests/test_public_api.py` und `tests/test_sphinx_support.py` sichern API-
  und Doku-Sichtbarkeit.

Wie es in GUI/Modell aussieht:

- Modell/Training: keine Aenderung am Modellpfad; Containerisierung bleibt ein
  Deployment-/Workflow-Thema.
- GUI: Im Status-Tab erscheint `Docker Python Workflow` mit Docker-/Compose-
  Status, vorhandenen Containerdateien und Planbefehl.
- CLI: `aion docker-plan` erzeugt einen reproduzierbaren Plan fuer die
  Containerisierungsarbeiten, ohne einen unfundierten Dockerfile-Inhalt zu
  schreiben.

Noch bewusst offen:

- Dockerfile-Inhalt, `.dockerignore`-Regeln, `compose.yaml`-Details und
  Build-Cache-/Layer-Regeln werden mit `se49` Dockerfile Reference umgesetzt.
- Kein Docker-Build oder Kubernetes-Deployment wird automatisch gestartet.

Naechste Quelle:

- `se49` Dockerfile Reference.

## se49 - Dockerfile Reference

Status: komplett gelesen und umgesetzt.

Gepruefte lokale Quelle:

- `..\_research\downloaded_sources\software_engineering\se49_Dockerfile_Reference.html`
- Original: https://docs.docker.com/reference/dockerfile/

Quellen-Eindruecke:

- Die Quelle ist die Dockerfile-Referenz und listet die verfuegbaren
  Instruktionen wie `FROM`, `RUN`, `COPY`, `ENTRYPOINT`, `CMD`, `ENV`,
  `EXPOSE`, `USER`, `WORKDIR` und `HEALTHCHECK`.
- Parser-Direktiven stehen am Anfang des Dockerfiles. Besonders relevant ist
  `# syntax=docker/dockerfile:1`, weil damit die stabile BuildKit-Dockerfile-
  Syntax fuer moderne Features verwendet wird.
- Eine echte Dockerfile-Build-Datei beginnt nach Parser-Direktiven, Kommentaren
  und globalen `ARG`-Werten mit `FROM`.
- `.dockerignore` reduziert den Build-Kontext und verhindert, dass unnoetige
  oder schwere lokale Dateien ins Image-Build-Kontextpaket gehen.
- `RUN --mount=type=cache` ist fuer Paketmanager-/Compiler-Caches gedacht. Die
  Quelle betont, dass dieser Cache nur Performance liefern soll; der Build muss
  mit beliebigem Cache-Inhalt korrekt bleiben.
- `COPY --from` und benannte Build-Stages unterstuetzen Multi-Stage-Builds und
  Stage-uebergreifende Kopien.
- `RUN`, `CMD` und `ENTRYPOINT` besitzen Shell- und Exec-Form. Fuer Images, die
  als ausfuehrbare CLI laufen, ist die Kombination `ENTRYPOINT` plus `CMD` in
  Exec-Form sauberer, weil Runtime-Argumente kontrolliert ueberschreibbar
  bleiben und keine Shell-String-Munging-Schicht dazwischenliegt.
- `USER` setzt den Standardnutzer fuer folgende `RUN`-Schritte und Runtime-
  Befehle. Fuer Aion ist daraus ein nicht-root Runtime-User abgeleitet.
- `HEALTHCHECK` beschreibt, wie Docker Container-Gesundheit prueft. Fuer einen
  Aion-CLI-Runtime-Container ist `aion doctor` ein naheliegender leichter
  Probe-Befehl.

Entscheidung:

- Die in `se48` bewusst aufgeschobene Dockerfile-Erzeugung wird jetzt
  quellenbasiert umgesetzt.
- Aion schreibt Dockerfile und `.dockerignore` nicht automatisch beim Doctor-
  oder GUI-Start. Stattdessen gibt es den expliziten CLI-Befehl
  `aion docker-scaffold`, damit keine vorhandenen Projektdateien ungefragt
  ueberschrieben werden.
- Der Scaffold ist fuer den Aion-Projektroot gedacht: `pyproject.toml`,
  `README.md` und `src/` bilden den Build-Kontext. Wenn der Dockerfile in
  einem Unterordner exportiert wird, muss Docker mit `-f` auf diesen Pfad
  zeigen und den Projektroot als Kontext behalten.

Code-Umsetzung:

- `src/aion/docker_support.py`:
  - Neue Konstanten fuer `DOCKERFILE_REFERENCE_URL`,
    `DOCKERFILE_TEMPLATE_FILE`, `DOCKERIGNORE_TEMPLATE_FILE` und die verwendeten
    Referenz-Instruktionen.
  - Neue Dataclass `DockerfileTemplate` mit Dockerfile, `.dockerignore`,
    Quelle, Build-Parametern und `to_dict()`.
  - `build_aion_dockerfile_template(...)` erzeugt ein Dockerfile mit:
    - `# syntax=docker/dockerfile:1`
    - `FROM python:3.14-slim AS runtime`
    - OCI-nahem `LABEL`
    - Python-/pip-`ENV`
    - `WORKDIR /app`
    - `COPY pyproject.toml README.md ./` und `COPY src ./src`
    - `RUN --mount=type=cache,target=/root/.cache/pip ...`
    - nicht-root Systemnutzer `aion`
    - `EXPOSE 8000`
    - optionalem `HEALTHCHECK`
    - `ENTRYPOINT ["python", "-m", "aion.cli"]`
    - `CMD ["doctor"]`
  - `.dockerignore` schliesst Git-/Codex-/Runtime-Caches, Python-Caches,
    Build-Artefakte, Modelle, Checkpoints, Logs, Reports, `_research` und
    grosse Modellformate aus.
  - `write_aion_dockerfile_template(...)` schreibt die Dateien und verweigert
    vorhandene Ziele ohne `overwrite=True`.
  - `format_docker_runtime_summary(...)` nennt jetzt
    `aion docker-scaffold --output-dir .` statt weiter auf `se49` zu warten.
  - `build_docker_python_plan(...)` nennt den Scaffold als ersten
    Containerisierungsschritt.

- `src/aion/cli.py`:
  - Neuer Befehl `aion docker-scaffold`.
  - Optionen: `--project-name`, `--base-image`, `--workdir`, `--port`,
    `--app-user`, `--app-uid`, `--app-gid`, `--entrypoint`, `--cmd`,
    `--no-healthcheck`, `--output-dir`, `--dockerfile-output`,
    `--dockerignore-output` und `--overwrite`.
  - Die CLI gibt Dockerfile-Pfad, `.dockerignore`-Pfad, Quelle und Anzahl der
    verwendeten Instruktionen aus.

- `docs/BEFEHLE.md`:
  - Dokumentiert `aion docker-scaffold`, die erzeugten Dockerfile-Bausteine,
    Schreibschutz und die Nutzung mit `docker build -f ...`.

- `QUELLEN_ERKENNTNISSE.md`:
  - Neuer kompakter `se49`-Eintrag.
  - Status auf Software Engineering `se01` bis `se49` aktualisiert.
  - Naechste Quelle auf `se50` gesetzt.

- `QUELLEN_ARBEITSLISTE.md`:
  - `se49` ist abgehakt.

Tests/Absicherung:

- `tests/test_docker_support.py` prueft:
  - Runtime-Zusammenfassung nennt jetzt den Scaffold.
  - Dockerfile enthaelt Syntax-Direktive, `FROM`, Cache-Mount,
    `ENTRYPOINT`/`CMD` in Exec-Form, nicht-root `USER`, `HEALTHCHECK`.
  - `.dockerignore` enthaelt `.git/`, `_research/` und Modell-/Artefaktpfade.
  - Eingaben wie injizierte Base-Images werden abgelehnt.
  - Schreiben funktioniert und verweigert vorhandene Ziele.
- `tests/test_cli_parser.py` prueft `aion docker-scaffold` end-to-end in einem
  temporaren Ausgabeordner.

Wie es in GUI/Modell aussieht:

- Modell/Training: keine direkte Modellarchitektur-Aenderung. Die Quelle
  verbessert Packaging und Reproduzierbarkeit, nicht MoE/Tokenizer/Training.
- CLI: `aion docker-scaffold --output-dir .` erzeugt die Container-Basis.
- GUI/Doctor: Die Docker-Sektion zeigt neben `docker-plan` jetzt den konkreten
  Scaffold-Befehl und weist fehlende `Dockerfile`/`.dockerignore` gezielt aus.

Noch bewusst offen:

- `compose.yaml`, Docker-Compose-Services, Kubernetes-Manifeste und CI-Docker-
  Build-Jobs werden nicht aus dieser Quelle erfunden. Sie brauchen eigene
  Quellen oder die spaetere Compose-/Deployment-Runde.
- Es wurde kein Docker-Build gestartet; die Tests sichern die Generatorlogik.

Naechste Quelle:

- `se50` Python Developer Guide.

## se50 - Python Developer Guide

Status: komplett gelesen und umgesetzt.

Gepruefte lokale Quelle:

- `..\_research\downloaded_sources\software_engineering\se50_Python_Developer_Guide.html`
- Original: https://devguide.python.org/

Quellen-Eindruecke:

- Die Quelle ist die Startseite des offiziellen Python Developer's Guide.
- Sie beschreibt den Guide als umfassende Ressource fuer neue und erfahrene
  Beitragende zur Python-Referenzimplementierung CPython.
- Die sichtbaren Hauptbereiche sind:
  - Contributing.
  - Quick reference.
  - Proposing changes to Python itself.
  - Key resources.
  - Additional resources.
  - Code of conduct.
  - Other interpreter implementations.
  - Full table of contents.
- Die Contributing-Tabelle fuehrt konkrete Arbeitsfelder auf:
  Dokumentation, Core Development und Triage.
- Die Quick-Reference nennt belegbare Schritte: Git/Dependencies einrichten,
  CPython klonen, Python bauen, Tests ausfuehren, Branch anlegen, Issue/PR
  oeffnen und ggf. News/Blurb beachten.
- Die Inhaltsnavigation nennt fuer Entwicklerarbeit relevante Themen wie
  Setup and building, Running and writing tests, Increase test coverage,
  Working with buildbots, Issue tracker, Triaging, Documentation, Style guide
  und Pull request lifecycle.

Entscheidung:

- Aion uebernimmt aus dieser Quelle keinen CPython-spezifischen Buildprozess.
  Das waere fuer ein lokales KI-Projekt falsch und wuerde Details aus anderen
  Unterseiten voraussetzen.
- Stattdessen wird der belegte Beitragenden-Workflow auf Aion gemappt:
  Projektsetup, lokale Runtime, Tests, Pre-Commit, CI, Dokumentation, API-Doku,
  Issue-Triage und Code-of-Conduct-Readiness.
- Fehlende Struktur wird nicht erfunden oder automatisch erstellt. Sie wird
  sichtbar gemacht, damit spaeter bewusst entschieden werden kann, ob
  Issue-Templates oder ein Code of Conduct ergaenzt werden.

Code-Umsetzung:

- `src/aion/python_devguide_support.py`:
  - Neues leichtes Modul fuer den Python-Developer-Workflow.
  - `PythonDevguideCheck` beschreibt eine Quelle-zu-Aion-Readiness-Pruefung.
  - `PythonDevguideCommand` beschreibt wiederholbare Entwicklerbefehle.
  - `PythonDevguideReport` buendelt Quelle, Themen, Checks und Befehle als
    JSON-kompatible Struktur.
  - `build_python_devguide_report(...)` prueft:
    - `pyproject.toml`
    - `AI\python.bat`
    - `tests`
    - `.pre-commit-config.yaml`
    - `.github\workflows\python.yml`
    - `docs`
    - `docs\sphinx\api.rst`
    - `.github\ISSUE_TEMPLATE`
    - `CODE_OF_CONDUCT.md`
  - `format_python_devguide_summary(...)` erzeugt eine kompakte Doctor-/GUI-
    Summary mit Readiness-Zaehler, fehlenden Strukturen, Themen und
    Report-Befehl.
  - `write_python_devguide_report(...)` schreibt
    `python_devguide_report.json` und `python_devguide_report.md`.

- `src/aion/cli.py`:
  - Neuer Befehl `aion python-devguide-report`.
  - Optionen: `--output-dir`, `--output`, `--markdown-output`.
  - `aion doctor` zeigt die neue `Python Developer Workflow`-Sektion.

- `src/aion/gui.py`:
  - Der Status-/Hardware-Tab zeigt denselben Python-Developer-Workflow.

- `docs/sphinx/api.rst`:
  - `aion.python_devguide_support` ist in der leichten API-Referenz enthalten.

- `docs/BEFEHLE.md`:
  - Dokumentiert `aion python-devguide-report`, die erzeugten Dateien und die
    Readiness-Grenzen.

- `QUELLEN_ERKENNTNISSE.md`:
  - Neuer kompakter `se50`-Eintrag.
  - Status auf Software Engineering `se01` bis `se50` aktualisiert.
  - Naechste offene Quelle auf `lab02` gesetzt, weil `lab01` bereits als
    Downloadfehler markiert ist.

- `QUELLEN_ARBEITSLISTE.md`:
  - `se50` ist abgehakt.

Tests/Absicherung:

- `tests/test_python_devguide_support.py` prueft Mapping der Quellenthemen,
  Readiness-Zaehler, fehlende Issue-/Code-of-Conduct-Strukturen, JSON/Markdown-
  Export und Summary.
- `tests/test_cli_parser.py` prueft `aion python-devguide-report`.
- `tests/test_public_api.py` prueft Public-API-Docstrings.
- `tests/test_sphinx_support.py` prueft Sphinx-API-Sichtbarkeit.

Wie es in GUI/Modell aussieht:

- Modell/Training: keine Modellarchitektur-Aenderung. Die Quelle betrifft
  Entwicklerworkflow und Qualitaetssicherung.
- CLI: `aion python-devguide-report --output-dir reports/python-devguide`
  exportiert den Workflow-Vertrag.
- GUI/Doctor: Neue Sektion `Python Developer Workflow` mit Quelle, Readiness,
  fehlenden Strukturen und Kernbefehlen.

Noch bewusst offen:

- Issue-Templates und `CODE_OF_CONDUCT.md` werden nur als fehlend gemeldet,
  nicht automatisch erzeugt.
- CPython-spezifische Details wie C-API, Grammar, Buildbots oder Blurb werden
  nicht in Aion-Code gegossen, solange keine passendere Detailquelle fuer Aion
  vorliegt.

Naechste Quelle:

- `lab02` Google JAX Documentation (`lab01` ist als Downloadfehler markiert).

## lab02 - Google JAX Documentation

Quelle:

- Lokal: `_research\downloaded_sources_extra\google_deepmind\lab02_Google_JAX_Documentation.html`
- URL: https://docs.jax.dev/en/latest/
- Gelesener Stand: JAX-Startseite inklusive sichtbarer Inhaltsnavigation und
  Haupttext.

Kernerkenntnisse aus der Quelle:

- JAX wird als Python-Bibliothek fuer accelerator-orientierte
  Array-Berechnung und Programmtransformation beschrieben.
- Die Quelle betont eine vertraute NumPy-nahe API.
- Die zentrale technische Idee sind komponierbare Transformationen:
  Kompilation, Batching, automatische Differentiation und Parallelisierung.
- Derselbe Programmstil soll auf CPU, GPU und TPU laufen koennen.
- JAX selbst bleibt eng fokussiert auf effiziente Array-Operationen und
  Transformationen; hoehere Trainings-/Modellschichten liegen im Oekosystem.
- Die sichtbare Navigation nennt fuer spaetere Quellenarbeit relevante
  Detailthemen: `jit`, Autodiff, Pytrees, Pseudorandom Numbers,
  Control Flow mit JIT, Host Offloading, Distributed/Multi-Host-JAX,
  Checkpointing/`remat`, Debugging, Benchmarking, GPU Performance Tips,
  Pallas, `jax.sharding`, `jax.profiler` und `jax.tree_util`.
- Das Oekosystem nennt u.a. Flax, Equinox, Keras, Optax, Orbax, Chex,
  BlackJAX, NumPyro, JAX MD, Brax und MaxText.

Entscheidung:

- Aion wechselt den Trainingspfad nicht still von PyTorch auf JAX.
  Die gelesene Seite ist eine Start-/Uebersichtsquelle, keine belastbare
  Migrationsanleitung fuer das bestehende MoE-Training.
- Stattdessen wird JAX als sichtbarer Readiness- und Forschungsbericht
  umgesetzt:
  Welche JAX-Runtime ist lokal importierbar?
  Welche Backends und Devices sind sichtbar?
  Welche JAX-Transformationen waeren fuer Aion fachlich relevant?
- Damit bleibt der aktive PyTorch-Pfad stabil, waehrend ein spaeterer
  JAX-Backend-Pfad wissenschaftlich dokumentiert und testbar vorbereitet wird.

Code-Umsetzung:

- `src/aion/jax_support.py`:
  - Neues leichtes Modul ohne harte JAX-Abhaengigkeit.
  - `JaxRuntimeInfo` beschreibt Installationsstatus, `jax`-/`jaxlib`-
    Versionen, Default-Backend, Devices, lokale Device-Anzahl,
    Prozessanzahl und optionale Fehlermeldung.
  - `JaxTransformation` mappt Quellenkonzepte wie `jit`, `vmap`, `grad`,
    `pmap/sharding`, `pytrees` und `checkpoint/remat` auf Aion-Nutzung.
  - `JaxReadinessReport` buendelt Quelle, Quellenthemen, Runtime und
    Aion-Position als JSON-kompatible Struktur.
  - `jax_runtime_info(...)` importiert JAX nur, wenn es lokal gefunden wird,
    und bleibt bei fehlender Installation sauber defensiv.
  - `format_jax_runtime_summary(...)` erzeugt eine kompakte Doctor-/GUI-
    Sektion.
  - `write_jax_readiness_report(...)` schreibt
    `jax_readiness_report.json` und `jax_readiness_report.md`.

- `src/aion/cli.py`:
  - Neuer Befehl `aion jax-report`.
  - Optionen: `--output-dir`, `--output`, `--markdown-output`.
  - `aion doctor` zeigt die neue `JAX Runtime`-Sektion.

- `src/aion/gui.py`:
  - Der Status-/Hardware-Tab zeigt denselben JAX-Readiness-Block.

- `docs/sphinx/api.rst`:
  - `aion.jax_support` ist in der leichten API-Referenz enthalten.

- `docs/BEFEHLE.md`:
  - Dokumentiert `aion jax-report`, erzeugte Dateien und die Grenze:
    PyTorch bleibt aktiv, JAX ist ein vorbereiteter Forschungs-/Readiness-Pfad.

- `QUELLEN_ERKENNTNISSE.md`:
  - Neuer kompakter `lab02`-Eintrag.
  - Status auf Lab `lab02` aktualisiert.
  - Naechste offene Quelle auf `lab03` gesetzt.

- `QUELLEN_ARBEITSLISTE.md`:
  - `lab02` ist abgehakt.

Tests/Absicherung:

- `tests/test_jax_support.py` prueft:
  - Fake-JAX-Runtime mit Backend, Device und Versionen.
  - Fehlende lokale JAX-Installation.
  - Summary mit `jit`, `vmap`, `grad`, PyTorch-Status und Report-Befehl.
  - JSON-/Markdown-Export.
- `tests/test_cli_parser.py` prueft `aion jax-report`.
- `tests/test_public_api.py` prueft Public-API-Docstrings.
- `tests/test_sphinx_support.py` prueft Sphinx-API-Sichtbarkeit.

Wie es in GUI/Modell aussieht:

- Modell/Training: keine Architektur-Aenderung und kein stiller JAX-Backend-
  Wechsel.
- CLI: `aion jax-report --output-dir reports/jax` exportiert den
  quellenbasierten Runtime-/Transformationsbericht.
- GUI/Doctor: Neue Sektion `JAX Runtime` mit Quelle, Installationsstatus,
  Versionen, Backend/Devices, Quellenthemen und Aion-Position.

Noch bewusst offen:

- Konkrete Flax-/MaxText-/T5X-Trainingsmuster werden erst mit den naechsten
  Detailquellen umgesetzt.
- Echte JAX-Ausfuehrung wird nicht erzwungen, solange JAX lokal nicht als
  Projektabhaengigkeit entschieden ist.
- Multi-Host-, Sharding-, Pallas- und TPU-Pfade bleiben Forschungsanker fuer
  spaetere Quellen.

Naechste Quelle:

- `lab03` Google Flax Documentation (`lab01` ist als Downloadfehler markiert).

## lab03 - Google Flax Documentation

Quelle:

- Lokal: `_research\downloaded_sources_extra\google_deepmind\lab03_Google_Flax_Documentation.html`
- URL: https://flax.readthedocs.io/en/latest/
- Gelesener Stand: Flax-Startseite mit Haupttext, Features, Basic Usage,
  Installation und sichtbarer Inhaltsnavigation.

Kernerkenntnisse aus der Quelle:

- Flax positioniert sich als flexible End-to-End-Erfahrung fuer Forschende und
  Entwickler, die JAX fuer neuronale Netze nutzen.
- Kern der aktuellen Doku ist Flax NNX, eine vereinfachte API zum Erstellen,
  Inspizieren, Debuggen und Analysieren von neuronalen Netzen in JAX.
- NNX unterstuetzt normale Python-Objekte und Python-Referenzsemantik.
- Die Feature-Karten betonen:
  - Pythonic: regulaere Python-Objekte.
  - Simple: Python-Objektmodell fuer schnellere Entwicklung.
  - Expressive: fein steuerbarer Modell-State ueber Filter.
  - Familiar: Functional API fuer Integration mit normalem JAX-Code.
- Die Quelle sagt explizit, dass Flax Linen in naher Zukunft nicht deprecated
  wird, neue Nutzer aber Flax NNX verwenden sollen.
- Das Basic-Usage-Beispiel zeigt:
  - `from flax import nnx`
  - `import optax`
  - Modellklasse als `nnx.Module`
  - `nnx.Linear`, `nnx.BatchNorm`, `nnx.Dropout`
  - explizite `nnx.Rngs`
  - eager Initialization
  - `nnx.Optimizer(..., optax.adam(...), wrt=nnx.Param)`
  - `@nnx.jit` mit automatischer State Propagation
  - `nnx.value_and_grad`
  - Optimizer-Update im Trainingsschritt.
- Installation wird als `pip install flax` oder GitHub-Install aus
  `google/flax` beschrieben.
- Die Navigation nennt weitere spaetere Detailthemen: Flax basics, Why NNX,
  JAX/Flax Key Concepts, Module & Pytree, Randomness, Checkpointing,
  NNX-vs-JAX-Transforms, Multi-Device Scaling, Linen/NNX-Bridge, Optimizer-
  Cookbook, PyTorch-to-JAX/Flax-Migration und miniGPT-Beispiel.

Entscheidung:

- Aion baut aus dieser Startseite keinen echten Flax-Trainingspfad. Dafuer
  fehlen in dieser Quelle die Detailvertraege fuer Migration, Parameter-
  Konvertierung, Sharding, Checkpoint-Kompatibilitaet und Modellarchitektur.
- Stattdessen wird Flax NNX als sichtbarer Readiness- und Architekturbericht
  umgesetzt:
  Welche Flax-/NNX-/JAX-/Optax-/Orbax-Runtime ist lokal vorhanden?
  Welche NNX-Konzepte sind fuer einen spaeteren Aion-JAX/Flax-Pfad relevant?
- PyTorch bleibt der aktive Trainingspfad. Flax NNX wird als dokumentierter
  Forschungsanker fuer spaetere Detailquellen vorbereitet.

Code-Umsetzung:

- `src/aion/flax_support.py`:
  - Neues leichtes Modul ohne harte Flax-Abhaengigkeit.
  - `FlaxRuntimeInfo` beschreibt Installationsstatus, Flax-Version,
    `flax.nnx`-Verfuegbarkeit, JAX-/Optax-/Orbax-Checkpoint-Versionen,
    Importpfad und optionale Fehlermeldung.
  - `FlaxConcept` mappt NNX-Quellenkonzepte wie `nnx.Module`, Filter/State,
    Functional API, `nnx.Rngs`, `nnx.Optimizer`, `nnx.jit`,
    `value_and_grad` und Linen-Bridge auf Aion-Nutzung.
  - `FlaxReadinessReport` buendelt Quelle, Quellenthemen, Runtime und
    Aion-Position als JSON-kompatible Struktur.
  - `flax_runtime_info(...)` importiert Flax nur, wenn es lokal gefunden wird,
    und bleibt bei fehlender Installation defensiv.
  - `format_flax_runtime_summary(...)` erzeugt eine kompakte Doctor-/GUI-
    Sektion.
  - `write_flax_readiness_report(...)` schreibt
    `flax_readiness_report.json` und `flax_readiness_report.md`.

- `src/aion/cli.py`:
  - Neuer Befehl `aion flax-report`.
  - Optionen: `--output-dir`, `--output`, `--markdown-output`.
  - `aion doctor` zeigt die neue `Flax NNX Runtime`-Sektion.

- `src/aion/gui.py`:
  - Der Status-/Hardware-Tab zeigt denselben Flax-NNX-Readiness-Block.

- `docs/sphinx/api.rst`:
  - `aion.flax_support` ist in der leichten API-Referenz enthalten.

- `docs/BEFEHLE.md`:
  - Dokumentiert `aion flax-report`, erzeugte Dateien und die Grenze:
    PyTorch bleibt aktiv, Flax NNX ist ein vorbereiteter Architekturvertrag.

- `QUELLEN_ERKENNTNISSE.md`:
  - Neuer kompakter `lab03`-Eintrag.
  - Status auf Lab `lab02` bis `lab03` aktualisiert.
  - Naechste offene Quelle auf `lab04` gesetzt.

- `QUELLEN_ARBEITSLISTE.md`:
  - `lab03` ist abgehakt.

Tests/Absicherung:

- `tests/test_flax_support.py` prueft:
  - Fake-Flax-/NNX-Runtime mit JAX-/Optax-/Orbax-Versionen.
  - Fehlende lokale Flax-Installation.
  - Summary mit `nnx.Module`, `nnx.Rngs`, `nnx.jit`, PyTorch-Status und
    Report-Befehl.
  - JSON-/Markdown-Export.
- `tests/test_cli_parser.py` prueft `aion flax-report`.
- `tests/test_public_api.py` prueft Public-API-Docstrings.
- `tests/test_sphinx_support.py` prueft Sphinx-API-Sichtbarkeit.

Wie es in GUI/Modell aussieht:

- Modell/Training: keine Architektur-Aenderung und kein stiller Flax-Backend-
  Wechsel.
- CLI: `aion flax-report --output-dir reports/flax` exportiert den
  quellenbasierten Runtime-/NNX-Konzeptbericht.
- GUI/Doctor: Neue Sektion `Flax NNX Runtime` mit Quelle, Installationsstatus,
  NNX-Verfuegbarkeit, Versionen, Quellenthemen und Aion-Position.

Noch bewusst offen:

- Echte PyTorch-zu-JAX/Flax-Migration wird erst mit der passenden
  Migrationsquelle umgesetzt.
- Multi-Device-Scaling, Checkpointing und Optimizer-Cookbook bleiben
  Forschungsanker fuer spaetere Detailquellen.
- Flax wird noch nicht als Projektabhaengigkeit erzwungen.

Naechste Quelle:

- `lab04` Google MaxText GitHub (`lab01` ist als Downloadfehler markiert).

## lab04 - Google MaxText GitHub

Quelle:

- Lokal: `_research/downloaded_sources_extra/google_deepmind/lab04_Google_MaxText_GitHub.html`
- URL: `https://github.com/AI-Hypercomputer/maxtext`
- Gelesener Stand: GitHub-README-Snapshot mit Repo-Baum, Installation,
  News-Archiv, Use-Cases, Pre-Training, Post-Training, Model-Library,
  Beteiligung und Apache-2.0-Lizenz.

Kernerkenntnisse aus der Quelle:

- MaxText beschreibt sich als performante, hoch skalierbare Open-Source-
  LLM-Bibliothek und Referenzimplementierung in Python/JAX fuer TPU- und
  GPU-Training.
- Pre-Training wird als Referenzpfad fuer Experimente von kleinen Dense-
  Modellen bis zu grossen MoE-Modellen wie DeepSeek-V3 positioniert.
- Post-Training nutzt Tunix und nennt SFT, GRPO, GSPO sowie vLLM-Sampling;
  Multi-Host-Pfade werden als Skalierungsthema sichtbar.
- Der JAX-AI-Stack besteht in der Quelle aus Flax fuer neuronale Netze,
  Tunix fuer Post-Training, Orbax fuer Checkpointing, Optax fuer Optimizer
  und Grain fuer Datenladen.
- MaxText nennt multimodales Training mit Gemma-/Llama-VLMs, grosse Dense-
  und MoE-Modellfamilien, Sharding, Quantisierung, Checkpointing,
  Vocabulary-Tiling fuer effizientere Speichernutzung, Multi-Token
  Prediction und Performance-Metriken fuer lange Sequenzen.

Entscheidung fuer Aion:

- Kein stiller Wechsel des aktiven Trainingspfads auf JAX/MaxText.
- MaxText wird als quellenbasierter Skalierungs-, MoE-, Post-Training-,
  Multimodal- und Performance-Vertrag sichtbar gemacht.
- Die Quelle bestaerkt Aions bestehende Richtung: MoE nur mit begrenzter
  Anzahl aktiver Experten pro Token, MTP explizit konfigurierbar,
  Speicherpfade messbar dokumentieren und grosse Kontext-/Multimodalziele
  als Roadmap statt als unbelegte Behauptung fuehren.

Code-Umsetzung:

- `src/aion/maxtext_support.py`:
  - Neues leichtes Modul ohne harte MaxText-Abhaengigkeit.
  - `MaxTextRuntimeInfo` erkennt Distributionen fuer MaxText, JAX, Flax,
    Optax, Orbax-Checkpoint, Grain, Tunix und vLLM.
  - `MaxTextCapability` mappt Quellenkonzepte wie Pre-Training,
    Post-Training, JAX-AI-Stack, Large MoE, Sharding, Quantisierung,
    Checkpointing, Vocabulary-Tiling, MTP, Multimodal-Training und
    Performance-Metriken auf Aion-Entscheidungen.
  - `MaxTextReadinessReport` buendelt Quelle, Docs, Themen, Runtime und
    Aion-Position als JSON-kompatiblen Report.
  - `format_maxtext_runtime_summary(...)` erzeugt die Doctor-/GUI-Sektion
    `MaxText Scaling Reference`.
  - `write_maxtext_readiness_report(...)` schreibt
    `maxtext_scaling_report.json` und `maxtext_scaling_report.md`.

- `src/aion/cli.py`:
  - Neuer Befehl `aion maxtext-report`.
  - Optionen: `--output-dir`, `--output`, `--markdown-output`.
  - `aion doctor` zeigt die neue `MaxText Scaling Reference`-Sektion.

- `src/aion/gui.py`:
  - Der Status-/Hardware-Tab zeigt denselben MaxText-Skalierungsblock.

- `docs/sphinx/api.rst`:
  - `aion.maxtext_support` ist in der leichten API-Referenz enthalten.

- `docs/BEFEHLE.md`:
  - Dokumentiert `aion maxtext-report`, erzeugte Dateien und die Grenze:
    PyTorch bleibt aktiv, MaxText ist ein vorbereiteter Skalierungsvertrag.

- `QUELLEN_ERKENNTNISSE.md`:
  - Neuer kompakter `lab04`-Eintrag.
  - Status auf Lab `lab02` bis `lab04` aktualisiert.
  - Naechste offene Quelle auf `lab05` gesetzt.

- `QUELLEN_ARBEITSLISTE.md`:
  - `lab04` ist abgehakt.

Tests/Absicherung:

- `tests/test_maxtext_support.py` prueft:
  - Fake-Distributionen fuer MaxText und angrenzenden JAX-AI-Stack.
  - Fehlende lokale MaxText-Installation.
  - Summary mit Large MoE, Vocabulary-Tiling, MTP, PyTorch-Status und
    Report-Befehl.
  - JSON-/Markdown-Export.
- `tests/test_cli_parser.py` prueft `aion maxtext-report`.
- `tests/test_public_api.py` prueft Public-API-Docstrings.
- `tests/test_sphinx_support.py` prueft Sphinx-API-Sichtbarkeit.

Wie es in GUI/Modell aussieht:

- Modell/Training: keine Architektur-Aenderung und kein stiller MaxText-
  Backend-Wechsel.
- CLI: `aion maxtext-report --output-dir reports/maxtext` exportiert den
  quellenbasierten Skalierungs-/MoE-Bericht.
- GUI/Doctor: Neue Sektion `MaxText Scaling Reference` mit Quelle, Docs,
  Installationsstatus, angrenzenden Paketversionen, Quellenthemen,
  Faehigkeiten und Aion-Position.

Noch bewusst offen:

- Echte MaxText-Trainingsintegration, Multi-Host-Startskripte, Checkpoint-
  Konvertierung und Modellimport werden erst mit passenden Detailquellen
  umgesetzt.
- Konkrete Sharding-/Quantisierungsplaene muessen aus Detaildokumenten
  abgeleitet werden, nicht aus dem README allein.
- Multimodal-Input/Output bleibt Roadmap, bis Datenpipeline, Modelladapter
  und Evaluation quellenbasiert implementiert sind.

Naechste Quelle:

- `lab05` Google Research T5X GitHub (`lab01` ist als Downloadfehler markiert).

## lab05 - Google Research T5X GitHub

Quelle:

- Lokal: `_research/downloaded_sources_extra/google_deepmind/lab05_Google_Research_T5X_GitHub.html`
- URL: `https://github.com/google-research/t5x`
- Gelesener Stand: GitHub-README-Snapshot mit Repo-Baum, Quickstart,
  Installation, TPU-/GPU-Hinweisen, Training, Fine-Tuning, Evaluation,
  Inferenz, Export, Custom Components, Checkpoints und Zitationshinweis.

Kernerkenntnisse aus der Quelle:

- T5X beschreibt sich als modulares, komponierbares und
  forschungsfreundliches Framework fuer performantes, konfigurierbares
  Training, Evaluation und Inferenz von Sequenzmodellen in JAX und Flax.
- T5X ist als neue, verbesserte Implementierung der T5-Codebasis positioniert
  und ersetzt den aelteren Mesh-TensorFlow-Pfad nicht blind, sondern bietet
  Migrations- und Checkpoint-Kompatibilitaet.
- SeqIO-Tasks und -Mixtures sind der sichtbare Datenvertrag: Features,
  Vokabular, Preprocessors, Cache-Platzhalter und Metriken gehoeren zur
  reproduzierbaren Aufgabenbeschreibung.
- Gin-Konfiguration wird als zentrale Dependency-Injection-Schicht genutzt;
  `config.gin` wird in das Modellverzeichnis geschrieben und erhoeht
  Reproduzierbarkeit und Debugbarkeit.
- `model-info.txt` dokumentiert Parameter-Shapes, Achsennamen,
  Partitionierungsinformationen und Optimizer-States.
- T5X nennt konkrete Skalierungspfade: XManager/Vertex AI fuer TPU-VMs,
  Single-/Multi-Host-Quota, GPU-Single-/Multi-Node-Pfade mit SLURM/pyxis und
  `PjitPartitioner.num_partitions` als steuerbaren Parallelisierungshebel.
- Training, Evaluation und Inferenz sind getrennte Scripts mit getrennten
  Artefakten; Inferenz schreibt JSON-Predictions inklusive Ziel-Features.
- Export erfolgt als TensorFlow SavedModel mit expliziten Feature-Laengen,
  Dtype-, Beam- und Batch-Parametern sowie Backend-Grenzen.
- Fuer wiederholte grosse Runs empfiehlt die Quelle native T5X-Checkpoints;
  Mesh-TensorFlow-Checkpoints koennen geladen, aber bei starker
  Modellparallelitaet ineffizient sein und sollten dann konvertiert werden.

Entscheidung fuer Aion:

- Kein stiller Wechsel des aktiven Trainingspfads auf JAX/T5X.
- T5X wird als quellenbasierter Sequenzmodell-, SeqIO-Datenpipeline-,
  Gin-Konfigurations-, Partitioning-, Checkpoint- und Export-Vertrag sichtbar
  gemacht.
- Die Quelle bestaerkt Aions Richtung, grosse Modell- und Kontextziele nur
  mit expliziten Artefakten, Konfigurationssnapshots, Datenvorbereitung,
  Hardware-/Partitioning-Plan und Checkpoint-Strategie zu behaupten.
- Cloud-/TPU-/SLURM-Starts werden nicht versteckt automatisiert; der Report
  beschreibt Readiness und Anforderungen, ohne externe Jobs zu starten.

Code-Umsetzung:

- `src/aion/t5x_support.py`:
  - Neues leichtes Modul ohne harte T5X-Abhaengigkeit.
  - `T5XRuntimeInfo` erkennt Distributionen fuer T5X, SeqIO, JAX, Flax,
    Gin-Config, TensorFlow Datasets, TensorFlow, TensorBoard und XManager.
  - `T5XCapability` mappt Quellenkonzepte wie SeqIO-Tasks, Gin,
    `model-info`, Pjit-Partitioning, TPU/GPU-Skalierung, TFDS-Vorbereitung,
    train/eval/infer-Scripts, SavedModel-Export, Checkpoint-Migration und
    TensorBoard-Artefakte auf Aion-Entscheidungen.
  - `T5XReadinessReport` buendelt Quelle, Docs, Paper, Themen, Runtime und
    Aion-Position als JSON-kompatiblen Report.
  - `format_t5x_runtime_summary(...)` erzeugt die Doctor-/GUI-Sektion
    `T5X/SeqIO Runtime`.
  - `write_t5x_readiness_report(...)` schreibt `t5x_readiness_report.json`
    und `t5x_readiness_report.md`.

- `src/aion/cli.py`:
  - Neuer Befehl `aion t5x-report`.
  - Optionen: `--output-dir`, `--output`, `--markdown-output`.
  - `aion doctor` zeigt die neue `T5X/SeqIO Runtime`-Sektion.

- `src/aion/gui.py`:
  - Der Status-/Hardware-Tab zeigt denselben T5X-/SeqIO-Block.

- `docs/sphinx/api.rst`:
  - `aion.t5x_support` ist in der leichten API-Referenz enthalten.

- `docs/BEFEHLE.md`:
  - Dokumentiert `aion t5x-report`, erzeugte Dateien und die Grenze:
    PyTorch bleibt aktiv, T5X ist ein vorbereiteter Sequenzmodell-,
    Datenpipeline-, Checkpoint-, Partitioning- und Export-Vertrag.

- `QUELLEN_ERKENNTNISSE.md`:
  - Neuer kompakter `lab05`-Eintrag.
  - Status auf Lab `lab02` bis `lab05` aktualisiert.
  - Naechste offene Quelle auf `lab06` gesetzt.

- `QUELLEN_ARBEITSLISTE.md`:
  - `lab05` ist abgehakt.

Tests/Absicherung:

- `tests/test_t5x_support.py` prueft:
  - Fake-Distributionen fuer T5X, SeqIO und angrenzenden JAX/TensorFlow-
    Stack.
  - Fehlende lokale T5X-Installation.
  - Summary mit SeqIO, Gin, PjitPartitioner, nativen T5X-Checkpoints,
    PyTorch-Status und Report-Befehl.
  - JSON-/Markdown-Export.
- `tests/test_cli_parser.py` prueft `aion t5x-report`.
- `tests/test_public_api.py` prueft Public-API-Docstrings.
- `tests/test_sphinx_support.py` prueft Sphinx-API-Sichtbarkeit.

Wie es in GUI/Modell aussieht:

- Modell/Training: keine Architektur-Aenderung und kein stiller T5X-
  Backend-Wechsel.
- CLI: `aion t5x-report --output-dir reports/t5x` exportiert den
  quellenbasierten T5X-/SeqIO-Readiness-Bericht.
- GUI/Doctor: Neue Sektion `T5X/SeqIO Runtime` mit Quelle, Docs, Paper,
  Installationsstatus, angrenzenden Paketversionen, Quellenthemen,
  Faehigkeiten und Aion-Position.

Noch bewusst offen:

- Echte T5X-Trainingsintegration, SeqIO-Dataset-Engine, Cloud-/TPU-Launch,
  GPU-/SLURM-Skripte, Checkpoint-Konvertierung und SavedModel-Export werden
  erst mit passenden Detailquellen umgesetzt.
- Konkrete Pjit-/Mesh-/Shardingplaene muessen aus Detaildokumenten und
  Hardwaretests abgeleitet werden, nicht aus dem README allein.
- Multimodal-Input/Output und 1M-Token-Kontext bleiben Roadmap-Themen, bis
  Datenpipeline, Modelladapter, Speicherstrategie und Evaluation
  quellenbasiert implementiert sind.

Naechste Quelle:

- `lab06` Google AI Principles (`lab01` ist als Downloadfehler markiert).

## lab06 - Google AI Principles

Quelle:

- Lokal: `_research/downloaded_sources_extra/google_deepmind/lab06_Google_AI_Principles.html`
- Queue-URL: `https://ai.google/responsibility/principles/`
- Kanonische URL laut lokaler Quelle: `https://ai.google/principles/`
- Gelesener Stand: Google-AI-Principles-Seite mit Metadaten, Haupttext,
  drei Prinzipienachsen, Sprachdownloads und verwandten Ressourcen zu
  Responsible AI, AI-Principles-geleiteten Produkten und strukturierten
  Modellinformationen.

Kernerkenntnisse aus der Quelle:

- Die Quelle beschreibt AI Principles als Rahmen fuer verantwortliche
  Entwicklung und Nutzung von KI sowie fuer Transparenz und Accountability im
  Entwicklungsprozess.
- Google formuliert den Ansatz als zugleich mutig und verantwortlich:
  schneller Fortschritt, breite Nuetzlichkeit und wissenschaftliche
  Entdeckungen, aber mit Verantwortung fuer User Needs, Safety, Security und
  Privacy.
- Prinzip 1 `Bold innovation`: KI soll Menschen assistieren, empowern und
  inspirieren, wirtschaftlichen Fortschritt treiben, Leben verbessern,
  wissenschaftliche Durchbrueche ermoeglichen und reale Probleme loesen. Der
  wahrscheinliche Gesamtnutzen soll vorhersehbare Risiken deutlich
  ueberwiegen.
- Prinzip 2 `Responsible development and deployment`: Verantwortung gilt
  ueber den gesamten Lifecycle von Design, Testing, Deployment bis Iteration.
  Gefordert werden Human Oversight, Due Diligence, Feedback-Mechanismen,
  Alignment mit User-Zielen, sozialer Verantwortung, internationalem Recht
  und Menschenrechten.
- Die Quelle nennt Safety- und Security-Forschung, Benchmarks, technische
  Risikoloesungen und geteilte Learnings als zentrale Entwicklungspraktiken.
- Fuer Bias und Halluzinationen relevant: Rigorous Design, Testing,
  Monitoring und Safeguards sollen unbeabsichtigte oder schaedliche Outcomes
  mindern und unfair bias vermeiden.
- Die Quelle betont Privacy, Security und Respekt vor Intellectual Property
  Rights.
- Prinzip 3 `Collaborative progress, together`: KI soll andere befaehigen,
  kreativ, produktiv und innovativ zu handeln; Zusammenarbeit mit Forschung,
  Industrie, Regierungen und Zivilgesellschaft wird als notwendig
  beschrieben.
- Verwandte Ressourcen auf der Seite verweisen auf Open Research on
  Responsible AI, AI-Principles-geleitete Produkte und einfache,
  strukturierte Modellinformationen.

Entscheidung fuer Aion:

- Keine Umsetzung einer blinden `alles beantworten`-Freigabe als
  Architekturziel.
- Aion bleibt forschungsnah und lokal kontrollierbar, aber Fairness,
  Halluzinationsvermeidung, Privacy, Security, Logging, Evaluation und
  menschliche Review-Punkte werden als technische Vertrage sichtbar gemacht.
- Die bereits vorhandenen Mechanismen werden zusammengefuehrt: Fairness-Scan
  in der Quellenaufbereitung, `unknown=true`/`Ich weiss es nicht` bei
  fehlender Grounding-Basis, Evaluation-/Benchmark-Reports, Activity-Logs,
  Secret-Redaction, Pre-Commit/Doctor und spaetere Modellkarten.
- Fairness-Hinweise entfernen Daten nicht automatisch; sie erzeugen
  Kurationssignale. Das passt zur Forderung, nicht rassistisch oder
  diskriminierend zu trainieren, ohne Quellen blind zu zensieren.

Code-Umsetzung:

- `src/aion/ai_principles_support.py`:
  - Neues leichtes Modul ohne externe Runtime-Abhaengigkeit.
  - `AIPrinciplesCheckpoint` mappt Quellenthemen auf Aion-Mechanismen,
    Status und Artefakte.
  - `AIPrinciplesReport` buendelt Source-URL, kanonische URL, Quellenthemen,
    Checkpoints, Readiness-Zahl und Aion-Position.
  - `build_ai_principles_report()` erzeugt Checkpoints fuer Benefit/Risk,
    Grounded Uncertainty, Unfair Bias Mitigation, Human Oversight,
    Monitoring/Safeguards, Privacy/Security, Safety Benchmarks,
    International Law/Human Rights, strukturierte Modellinformationen und
    Collaborative Progress.
  - `format_ai_principles_summary(...)` erzeugt die Doctor-/GUI-Sektion
    `Google AI Principles`.
  - `write_ai_principles_report(...)` schreibt `ai_principles_report.json`
    und `ai_principles_report.md`.

- `src/aion/cli.py`:
  - Neuer Befehl `aion ai-principles-report`.
  - Optionen: `--output-dir`, `--output`, `--markdown-output`.
  - `aion doctor` zeigt die neue `Google AI Principles`-Sektion.

- `src/aion/gui.py`:
  - Der Status-/Hardware-Tab zeigt denselben Responsible-AI-Block.

- `docs/sphinx/api.rst`:
  - `aion.ai_principles_support` ist in der leichten API-Referenz enthalten.

- `docs/BEFEHLE.md`:
  - Dokumentiert `aion ai-principles-report`, erzeugte Dateien und die
    Verbindung zu Fairness-Scan, Strict-Grounding, Evaluation, Logs,
    Secret-Redaction und geplanter Modellkarte.

- `QUELLEN_ERKENNTNISSE.md`:
  - Neuer kompakter `lab06`-Eintrag.
  - Status auf Lab `lab02` bis `lab06` aktualisiert.
  - Naechste offene Quelle auf `lab07` gesetzt.

- `QUELLEN_ARBEITSLISTE.md`:
  - `lab06` ist abgehakt.

Tests/Absicherung:

- `tests/test_ai_principles_support.py` prueft:
  - Source-URLs, Quellenthema `avoid unfair bias`, Checkpoints fuer Fairness,
    Grounded Uncertainty und strukturierte Modellinformation.
  - Summary mit Responsible-AI-Mechanismen und Report-Befehl.
  - Stabile JSON-Felder inklusive Readiness 8/10.
  - JSON-/Markdown-Export.
- `tests/test_cli_parser.py` prueft `aion ai-principles-report`.
- `tests/test_public_api.py` prueft Public-API-Docstrings.
- `tests/test_sphinx_support.py` prueft Sphinx-API-Sichtbarkeit.

Wie es in GUI/Modell aussieht:

- Modell/Training: keine Architektur-Aenderung und kein stiller Backend-
  Wechsel.
- CLI: `aion ai-principles-report --output-dir reports/ai-principles`
  exportiert den quellenbasierten Responsible-AI-Bericht.
- GUI/Doctor: Neue Sektion `Google AI Principles` mit Quelle, kanonischer
  URL, Readiness, Quellenthemen, Checkpoints, geplanten Punkten und
  Aion-Position.
- Training/Daten: Fairness-Signale bleiben reviewbare Hinweise; unbekannte
  oder nicht belegte Antworten koennen per Grounding/JSON als `unknown`
  markiert werden.

Noch bewusst offen:

- Eine echte Modellkarte als `model_card.json/md` wird als naechster
  strukturierter Export geplant, aber noch nicht erfunden.
- Rechtliche/Menschenrechtspruefung bleibt menschlicher Review-Workflow und
  kein automatisierter Modellentscheid.
- Safety-Benchmarks koennen dokumentiert werden; spezifische Benchmarks und
  Thresholds brauchen eigene Quellen und Tests.

Naechste Quelle:

- `lab07` Microsoft DeepSpeed Docs (`lab01` ist als Downloadfehler markiert).

## lab07 - Microsoft DeepSpeed Docs

Quelle:

- Lokal: `_research/downloaded_sources_extra/microsoft/lab07_Microsoft_DeepSpeed_Docs.html`
- Queue-URL: `https://www.deepspeed.ai/`
- Dokumentationslink laut lokaler Quelle: `https://deepspeed.readthedocs.io/`
- Gelesener Stand: DeepSpeed-Start-/Dokumentationslandingpage mit
  Navigationspunkten zu `ds_config`, Tutorials, ZeRO, Offload, MoE,
  Parallelismus, Profiling, Monitoring, Kompression, Inference,
  Publikationsliste und Integrationshinweisen.

Kernerkenntnisse aus der Quelle:

- Die Quelle beschreibt DeepSpeed als Optimierungsbibliothek, die verteiltes
  Training einfacher, effizienter und effektiver machen soll.
- Als zentrale Systeminnovationen werden ZeRO, 3D-Parallelism,
  DeepSpeed-MoE und ZeRO-Infinity genannt; die Seite verbindet diese
  Innovationen mit sehr grossen Sprachmodellen wie MT-530B, BLOOM und
  weiteren 100B+-Beispielen.
- Die `ds_config`-Navigation nennt Autotuning, Batch-Size-Parameter,
  Optimizer, FP16/BFLOAT16-Training, ZeRO-Optimierungen, Logging,
  Flops Profiler, Monitoring, Communication Logging, Model Compression
  und Data Efficiency.
- Die Tutorial-Navigation nennt Automatic Tensor Parallelism fuer Inference
  und Training, DeepNVMe, Inference, Mixture-of-Experts, MoE for NLG,
  MoE Inference, Model Compression, Mixture-of-Quantization,
  Pipeline Parallelism, Sparse Attention, Transformer Kernel,
  ZeRO-Offload, ZeRO und ZeRO++.
- Die Publikationsliste belegt ZeRO als Speicheroptimierung fuer
  Trillion-Parameter-Training, ZeRO-Offload fuer Billion-Scale-Training,
  ZeRO-Infinity zum Durchbrechen der GPU Memory Wall, DeepSpeed-MoE fuer
  MoE-Inference und -Training, DeepSpeed Inference fuer grosse
  Transformer-Inferenz, ZeroQuant/Model Compression, Data Efficiency,
  Hybrid Tensor-Expert-Data Parallelism, Arctic Long Sequence Training
  fuer Multi-Million-Token-Sequenzen und DeepSpeed-VisualChat als
  multimodale Causal-Attention-Richtung.

Entscheidung fuer Aion:

- Kein stiller Wechsel auf DeepSpeed, keinen Launcher und keine vorgetaeuschte
  ZeRO-/NVMe-/Expert-Parallel-Funktion aktivieren.
- DeepSpeed wird als Skalierungsvertrag sichtbar gemacht: Aion soll
  spaeter Daten-, Tensor-, Pipeline- und Expert-Parallelitaet explizit
  konfigurieren, rank-sicher checkpointen und Offload-/Kommunikationskosten
  messen.
- Aions vorhandene MoE-Linie passt zur Quelle: Gesamtparameter,
  aktive Experten pro Token, Router-Auslastung und spaeterer Expert
  Parallelism muessen getrennt bleiben.
- CPU-/NVMe-Offload und 1M-Kontext sind kein einzelner Schalter, sondern
  brauchen Speicherplanung, I/O-Budget, Recovery-Tests und Evaluation.
- Multimodal-Input/Output wird als Forschungsrichtung dokumentiert; echte
  Bild/Video/Audio-Pfade brauchen eigene Adapter, Datenformate,
  Speicherplaene und Tests.

Code-Umsetzung:

- `src/aion/deepspeed_support.py`:
  - Neues leichtes Modul ohne schweren DeepSpeed-Import.
  - `DeepSpeedRuntimeInfo` erkennt optionale Distributionen
    `deepspeed`, `torch`, `triton` und `accelerate` per
    `importlib.metadata`.
  - `DeepSpeedCapability` mappt Quellenthemen auf konkrete Aion-
    Entscheidungen.
  - `DeepSpeedReadinessReport` buendelt Source-URL, Docs-URL,
    Quellenthemen, Runtime-Info, Faehigkeiten und Aion-Position.
  - `build_deepspeed_readiness_report()` erzeugt Faehigkeiten fuer
    Distributed Training/Inference, ZeRO, ZeRO-Offload, ZeRO-Infinity,
    DeepNVMe, 3D Parallelism, DeepSpeed-MoE, MoE Inference, `ds_config`
    JSON, Profiling/Monitoring, Kompression/Quantisierung, Data
    Efficiency/Autotuning sowie Long-Sequence-/Multimodal-Roadmap.
  - `format_deepspeed_runtime_summary(...)` erzeugt die Doctor-/GUI-
    Sektion `DeepSpeed Distributed Scaling Reference`.
  - `write_deepspeed_readiness_report(...)` schreibt
    `deepspeed_readiness_report.json` und
    `deepspeed_readiness_report.md`.

- `src/aion/cli.py`:
  - Neuer Befehl `aion deepspeed-report`.
  - Optionen: `--output-dir`, `--output`, `--markdown-output`.
  - `aion doctor` zeigt die neue DeepSpeed-Sektion.

- `src/aion/gui.py`:
  - Der Status-/Hardware-Tab zeigt denselben DeepSpeed-Block.

- `docs/sphinx/api.rst`:
  - `aion.deepspeed_support` ist in der leichten API-Referenz enthalten.

- `docs/BEFEHLE.md`:
  - Dokumentiert `aion deepspeed-report`, erzeugte Dateien und die
    Verbindung zu ZeRO, Offload, 3D Parallelism, MoE, Monitoring,
    Kompression, Long-Sequence- und Multimodal-Roadmap.

- `QUELLEN_ERKENNTNISSE.md`:
  - Neuer kompakter `lab07`-Eintrag.
  - Status auf Lab `lab02` bis `lab07` aktualisiert.
  - Naechste offene Quelle auf `lab08` gesetzt.

- `QUELLEN_ARBEITSLISTE.md`:
  - `lab07` ist abgehakt.

Tests/Absicherung:

- `tests/test_deepspeed_support.py` prueft:
  - Fake-Distributionen fuer DeepSpeed, Torch, Triton und Accelerate.
  - Fehlende lokale DeepSpeed-Installation.
  - Summary mit ZeRO, ZeRO-Infinity, DeepSpeed-MoE, NVMe, PyTorch-Status
    und Report-Befehl.
  - Stabile JSON-Felder und JSON-/Markdown-Export.
- `tests/test_cli_parser.py` prueft `aion deepspeed-report`.
- `tests/test_public_api.py` prueft Public-API-Docstrings.
- `tests/test_sphinx_support.py` prueft Sphinx-API-Sichtbarkeit.

Wie es in GUI/Modell aussieht:

- Modell/Training: keine Architektur-Aenderung und kein stiller DeepSpeed-
  Backend-Wechsel.
- CLI: `aion deepspeed-report --output-dir reports/deepspeed` exportiert
  den quellenbasierten DeepSpeed-Readiness-Bericht.
- GUI/Doctor: Neue Sektion `DeepSpeed Distributed Scaling Reference` mit
  Quelle, Docs, Installationsstatus, angrenzenden Paketversionen,
  Quellenthemen, Faehigkeiten und Aion-Position.
- MoE/Skalierung: Aions bestehende MoE-Transparenz wird als Voraussetzung
  fuer spaeteren Expert Parallelism festgehalten, nicht als bereits
  implementierter DeepSpeed-MoE-Backendpfad verkauft.

Noch bewusst offen:

- Echter DeepSpeed-Launcher, `deepspeed.initialize`, ZeRO-Stages,
  ZeRO-Offload/Infinity, DeepNVMe, Pipeline-/Tensor-/Expert-Parallelism,
  DeepSpeed-Inference, Quantisierung/Kompression und Flops-/Communication-
  Profiling werden erst mit Detailquellen und Hardwaretests umgesetzt.
- 1M-Token-Kontext und multimodale IO bleiben Roadmap-Themen, bis
  Datenpipeline, Modelladapter, Speicherstrategie und Evaluation
  quellenbasiert implementiert sind.

Naechste Quelle:

- `lab08` Microsoft DeepSpeed Research (`lab01` ist als Downloadfehler markiert).

## lab08 - Microsoft DeepSpeed Research

Quelle:

- Lokal:
  `_research/downloaded_sources_extra/microsoft/lab08_Microsoft_DeepSpeed_Research.html`
- URL:
  `https://www.microsoft.com/en-us/research/blog/deepspeed-extreme-scale-model-training-for-everyone/`
- Sichtbarer Titel:
  `DeepSpeed: Extreme-scale model training for everyone - Microsoft Research`
- Sichtbarer Publikationsstand: 2020-09-10, spaeter modifiziert
  2022-11-01.
- Sichtbare Autoren auf der Seite: DeepSpeed Team, Rangan Majumder,
  Junhua Wang.

Gelesene Kernaussagen:

- Die Quelle stellt DeepSpeed als offene Trainingsoptimierungsbibliothek
  vor und hebt vier Systembeitraege hervor: 3D Parallelism,
  ZeRO-Offload, Sparse Attention und 1-bit Adam.
- 3D Parallelism kombiniert ZeRO-Datenparallelitaet, Pipeline-
  Parallelitaet und Tensor-Slicing-Model-Parallelism. Die Quelle nennt fuer
  Mixed-Precision Adam bei 1T Parametern etwa 16 TB Speicher nur fuer
  Parameter, Gradienten und Optimizer States. Fuer ein 1T-Beispiel werden
  4096 A100 mit 8-way model parallel, 64-way pipeline parallel und 8-way
  data parallel beschrieben.
- Die Quelle trennt Modellzustand, Aktivierungen, Microbatch,
  Gradient Accumulation, Pipeline-Stages, Topologie und Netzwerkbandbreite
  als eigene Skalierungsfaktoren. Das ist wichtig, weil grosse
  Gesamtparameter nicht automatisch hohe aktive Kapazitaet oder gute
  Auslastung bedeuten.
- ZeRO-Offload verschiebt Optimizer States und Gradienten in CPU-Speicher.
  Als Referenz nennt die Quelle 13B Parameter auf einer 32GB V100,
  waehrend der PyTorch-Referenzpfad bei 1.3B Parametern endet. Die Quelle
  betont ausserdem Overlap von GPU-/CPU-Kommunikation mit Backward- und
  Optimizer-Arbeit.
- Sparse Attention adressiert die quadratische Attention-Speicher- und
  Rechenkomplexitaet `O(n^2)` und nutzt Block-Sparse-Strukturen mit
  `O(w n)`. Die Quelle nennt lokale, globale, zufaellige und kombinierte
  Sparse-Muster sowie mehr als 10x laengere Sequenzen und schnellere
  Ausfuehrung in den referenzierten Benchmarks.
- 1-bit Adam adressiert Kommunikationsengpaesse. Nach einem Adam-Warmup von
  etwa 15-20 Prozent der Trainingsschritte wird die Varianz als stabil
  behandelt und Momentum-Kommunikation komprimiert. Die Quelle nennt bis zu
  5x weniger Kommunikationsvolumen und deutliche Speedups in
  kommunikationsbegrenzten Setups.

Aion-Entscheidung aus der Quelle:

- DeepSpeed-Forschung wird nicht als still aktiviertes Backend umgesetzt.
  Sie wird als messbarer Vertrag in Aion sichtbar gemacht.
- Trillion-Scale ist kein lokaler Modus, sondern braucht 3D-Parallelism,
  ZeRO-Partitionierung, Topologieplanung, rank-sichere Checkpoints,
  Microbatch-/Gradient-Accumulation-Konfiguration und Kommunikationsmetriken.
- ZeRO-Offload wird als Speicherbudget-Gate behandelt: CPU/GPU-Transfer,
  Optimizer-State-Platzierung, Durchsatz und Recovery muessen gemessen
  werden, bevor ein Backend-Schalter als produktiv gilt.
- 1M-Token-Kontext bleibt an eine echte Attention-/Retrieval-Strategie,
  Speicherklasse, Genauigkeitstest und Nichtwissen-Fallback gebunden.
- 1-bit Adam und aehnliche Kompression duerfen erst nach Warmup-,
  Konvergenz- und Kommunikationsmessung aktiviert werden.

Umsetzung im Code:

- `src/aion/deepspeed_support.py`:
  - Neue Konstante `DEEPSPEED_RESEARCH_URL` fuer die Research-Quelle.
  - Neue oeffentliche Referenzwerte:
    `ADAM_MIXED_PRECISION_STATE_BYTES_PER_PARAMETER`,
    `PYTORCH_SINGLE_GPU_REFERENCE_PARAMETERS`,
    `ZERO_OFFLOAD_SINGLE_GPU_REFERENCE_PARAMETERS`,
    `TRILLION_PARAMETER_REFERENCE`,
    `SPARSE_ATTENTION_DENSE_MEMORY`,
    `SPARSE_ATTENTION_BLOCK_SPARSE_MEMORY` und
    `ONE_BIT_ADAM_WARMUP_SHARE_RANGE`.
  - Neue Dataclass `DeepSpeedResearchFinding` fuer Research-Signal,
    Aion-Gate und Status.
  - Neue Dataclass `DeepSpeedScaleEstimate` fuer Parameterzahl,
    Mixed-Precision-Adam-State-Speicher, Activation-Checkpointing-Gate,
    Single-Accelerator-Offload-Gate, Trillion-Scale-Parallelism-Gate
    und Notizen.
  - Neue Funktion `estimate_deepspeed_scale_requirements(...)`, die aus der
    lab08-Quelle Speicher- und Skalierungs-Gates fuer beliebige positive
    Parameterzahlen ableitet.
  - `DeepSpeedReadinessReport` exportiert jetzt `research_url`,
    `research_findings` und `scale_estimates`; Schema-Version auf `2`.
  - `build_deepspeed_readiness_report()` fuegt fuenf Research-Gates hinzu:
    3D parallelism, ZeRO-Offload, Sparse attention, 1-bit Adam und
    Batch and communication discipline.
  - Der Report enthaelt Referenz-Schaetzungen fuer 1.3B, 13B und 1T
    Parameter.
  - `format_deepspeed_runtime_summary(...)` zeigt Research-URL,
    Research-Gates und Skalierungsanker an; dadurch erscheinen die neuen
    Informationen automatisch in `aion doctor` und im GUI-Status.
  - Markdown-Export enthaelt neue Abschnitte `Research Gates` und
    `Scale Estimates`.

- `tests/test_deepspeed_support.py`:
  - Prueft Summary-Sichtbarkeit fuer Sparse Attention, 1-bit Adam und 13B.
  - Prueft Speicherbudget: 1B -> 16 GB, 13B -> 208 GB, 1T -> 16 TB
    als reine Dezimalbytes fuer den lab08-Adam-State-Anker.
  - Prueft Offload-Gate fuer 13B, Trillion-Parallelism-Gate fuer 1T und
    Fehler fuer nicht-positive Parameterzahlen.
  - Prueft JSON-Vertrag fuer Research-URL, fuenf Findings und drei
    Scale Estimates.
  - Prueft Markdown-Vertrag fuer `Research Gates` und `Scale Estimates`.

- `docs/BEFEHLE.md`:
  - DeepSpeed-Report dokumentiert jetzt die Research-Gates und
    Referenz-Skalen.

- `QUELLEN_ERKENNTNISSE.md`:
  - Neuer kompakter `lab08`-Eintrag.
  - Status auf Lab `lab02` bis `lab08` aktualisiert.
  - Naechste offene Quelle auf `lab09` gesetzt.

- `QUELLEN_ARBEITSLISTE.md`:
  - `lab08` ist abgehakt.

Wie es in GUI/Modell aussieht:

- Modell/Training: keine still aktivierte DeepSpeed-Engine, kein
  vorgetaeuschter 1T-Trainingspfad.
- CLI: `aion deepspeed-report --output-dir reports/deepspeed` schreibt
  dieselben Research-Gates und Skalierungsanker in JSON/Markdown.
- GUI/Doctor: Die bestehende Sektion
  `DeepSpeed Distributed Scaling Reference` zeigt jetzt Research-URL,
  Research-Gates und Skalierungsanker wie `13B -> 208 GB Adam-State`.
- MoE/Skalierung: Aion unterscheidet weiterhin Gesamtparameter,
  aktive Experten pro Token, Microbatch, Gradient Accumulation und
  Kommunikation; lab08 staerkt diese Trennung.

Noch bewusst offen:

- Kein `deepspeed.initialize`, kein Launcher, kein ZeRO-Offload-Backend und
  keine 1-bit-Adam-Kompression ohne eigene Detailquelle, Hardwaremessung und
  Recovery-/Checkpoint-Tests.
- Sparse Attention ist als Gate sichtbar, aber noch keine 1M-Token-
  Implementierung.
- Trillion-Scale bleibt ein dokumentierter Distributed-Forschungsanker,
  nicht eine lokale Ausfuehrungsbehauptung.

Naechste Quelle:

- `lab09` Microsoft ONNX Runtime GitHub (`lab01` ist als Downloadfehler markiert).

## lab09 - Microsoft ONNX Runtime GitHub

Quelle:

- Lokal:
  `_research/downloaded_sources_extra/microsoft/lab09_Microsoft_ONNX_Runtime_GitHub.html`
- URL:
  `https://github.com/microsoft/onnxruntime`
- Sichtbarer Titel:
  `GitHub - microsoft/onnxruntime: ONNX Runtime: cross-platform, high performance ML inferencing and training accelerator`
- Sichtbare lokale Snapshot-Information:
  Die gespeicherte GitHub-Seite zeigt ONNX Runtime als plattformuebergreifenden
  Inference- und Training-Accelerator, nicht als Aion-spezifische
  Implementierungsanleitung.

Gelesene Kernaussagen:

- ONNX Runtime wird als plattformuebergreifender Inference- und
  Training-Accelerator beschrieben.
- Inference soll schnellere Nutzererfahrungen und geringere Kosten
  ermoeglichen und Modelle aus PyTorch, TensorFlow/Keras sowie klassischen
  ML-Bibliotheken wie scikit-learn, LightGBM und XGBoost ausfuehren koennen.
- Die Quelle betont Hardware-, Treiber- und Betriebssystem-Kompatibilitaet,
  Hardware Accelerators sowie Graph-Optimierungen und Transformationsschritte.
- Fuer Training nennt die README beschleunigtes Transformer-Training auf
  Multi-Node-NVIDIA-GPUs mit minimaler Aenderung bestehender PyTorch-Skripte.
  Die Details gehoeren in die naechste Quelle `lab10`.
- Sichtbare Ressourcen sind ONNX-Runtime-Dokumentation, Roadmap,
  Inference-Beispiele, Training-Beispiele und QNN Plugin Execution Provider.
- Die Quelle verweist auf Privacy-/Telemetry-Hinweise fuer Windows-
  Distributionen, auf CONTRIBUTING, Issues/Discussions, Code of Conduct und
  MIT License.

Aion-Entscheidung aus der Quelle:

- ONNX Runtime wird nicht still als neues Backend aktiviert.
- PyTorch bleibt der aktive Trainingspfad; OpenVINO bleibt der aktuell
  implementierte alternative Inference-Export.
- ONNX Runtime wird als expliziter Readiness-Vertrag sichtbar gemacht:
  portabler ONNX-Export, Execution-Provider-Auswahl, Graph-
  Optimierungsvalidierung, Privacy-/Telemetry-Transparenz und spaetere
  ORT-Training-Experimente.
- Execution Provider duerfen nicht aus blosser Hardware-Anwesenheit geraten
  werden. Aion meldet nur lokal importierbare Runtime-Provider oder einen
  geplanten Zielpfad.
- ORT-Training bleibt bis `lab10` ein geplanter Pfad, kein behaupteter lokaler
  Distributed-Trainingsmodus.

Umsetzung im Code:

- `src/aion/onnxruntime_support.py`:
  - Neues Modul fuer ONNX-Runtime-Readiness.
  - Erkennt optional installierte Distributionen `onnxruntime`,
    `onnxruntime-gpu`, `onnxruntime-directml`, `onnxruntime-openvino`,
    `onnxruntime-training`, `onnx`, `torch` und importierbare Execution
    Providers.
  - Neue Dataclasses `OnnxRuntimeRuntimeInfo`, `OnnxRuntimeCapability` und
    `OnnxRuntimeReadinessReport`.
  - `build_onnxruntime_readiness_report(...)` mappt lab09-Themen auf acht
    Aion-Faehigkeiten: Cross-platform accelerator, Framework boundary,
    Hardware execution providers, Graph optimizations, Transformer training
    path, Samples and roadmap, Plugin execution providers sowie Telemetry and
    governance.
  - `format_onnxruntime_summary(...)` macht dieselben Informationen fuer
    Doctor und GUI sichtbar.
  - `write_onnxruntime_readiness_report(...)` schreibt JSON und Markdown als
    reproduzierbare Artefakte.

- `src/aion/cli.py`:
  - Neuer Befehl `aion onnxruntime-report`.
  - `aion doctor` zeigt jetzt eine `ONNX Runtime Readiness`-Sektion.

- `src/aion/gui.py`:
  - Der Status-/Hardware-Tab zeigt dieselbe ONNX-Runtime-Sektion.

- `pyproject.toml`:
  - Neues optionales Extra `onnxruntime` fuer `onnxruntime>=1.20` und
    `onnx>=1.16`.

- `docs/sphinx/api.rst`:
  - `aion.onnxruntime_support` ist in der leichten API-Referenz enthalten.

- Tests:
  - `tests/test_onnxruntime_support.py` prueft Fake-Runtime, fehlende Runtime,
    Source-Topic-Mapping, Summary und JSON/Markdown-Export.
  - `tests/test_cli_parser.py` prueft den neuen CLI-Report.
  - `tests/test_public_api.py` und `tests/test_sphinx_support.py` sichern
    Public-API-Docstrings und Sphinx-Autodoc-Eintrag.

Wie es in GUI/Modell aussieht:

- Modell/Training: kein automatischer Backend-Wechsel zu ONNX Runtime, kein
  behauptetes ORT-Training und kein stiller Export.
- CLI: `aion onnxruntime-report --output-dir reports/onnxruntime` schreibt
  `onnxruntime_readiness_report.json` und
  `onnxruntime_readiness_report.md`.
- Doctor/GUI: Die neue Sektion `ONNX Runtime Readiness` zeigt Quelle, Docs,
  Roadmap, Installationsstatus, Paketversionen, Execution Providers,
  Quellenthemen, Faehigkeiten, Privacy-Hinweis und Aion-Status.
- Inference-Roadmap: ONNX Runtime ist jetzt als kuenftiger Export-/EP- und
  Graphoptimierungspfad dokumentiert, waehrend OpenVINO weiter der konkrete
  implementierte Export bleibt.

Noch bewusst offen:

- Kein ONNX-Export aus Aion-Checkpoints in diesem Schritt.
- Keine ONNX-Runtime-Inference-Schleife ohne numerische Regression gegen den
  Torch-Pfad.
- Kein ORT-Training vor `lab10` und vor rank-/checkpoint-sicherer
  Distributed-Validierung.
- Keine automatische Installation oder Aktivierung eines Execution Providers.

Checks:

- `ruff check` fuer neues Modul, CLI, GUI und betroffene Tests: bestanden.
- `ruff format --check` fuer neues Modul, CLI, GUI und betroffene Tests:
  bestanden.
- `mypy src/aion/onnxruntime_support.py`: bestanden.
- `pytest tests/test_onnxruntime_support.py tests/test_cli_parser.py
  tests/test_public_api.py tests/test_sphinx_support.py`: bestanden.

Dokumentationsstatus:

- `QUELLEN_ERKENNTNISSE.md`:
  - Neuer kompakter `lab09`-Eintrag.
  - Status auf Lab `lab02` bis `lab09` aktualisiert.
  - Naechste offene Quelle auf `lab10` gesetzt.
- `QUELLEN_ARBEITSLISTE.md`:
  - `lab09` ist abgehakt.
  - Review-Notiz zu lab09 ergaenzt.
- `docs/BEFEHLE.md`:
  - Neuer Abschnitt `ONNX-Runtime-Readiness`.

Naechste Quelle:

- `lab10` ONNX Runtime Training (`lab01` ist als Downloadfehler markiert).

## lab10 - ONNX Runtime Training

Quelle:

- Lokal:
  `_research/downloaded_sources_extra/microsoft/lab10_ONNX_Runtime_Training.html`
- URL:
  `https://onnxruntime.ai/docs/get-started/training-pytorch.html`
- Sichtbarer Titel:
  `Large Model Training | onnxruntime`
- Hauptueberschrift:
  `Get started with Large Model Training with ORTModule`

Gelesene Kernaussagen:

- ONNX Runtime Training bietet mit `ORTModule` eine High-Performance-
  Trainingsengine fuer Modelle, die ueber das PyTorch-Frontend definiert sind.
- `ORTModule` soll grosse Modelle beschleunigen, ohne die Modelldefinition zu
  aendern. Die Quelle nennt als Script-Aenderung einen einzelnen Wrap.
- Mit `ORTModule` fuehrt ONNX Runtime laut Quelle Forward- und Backward-Pass
  ueber einen optimierten, automatisch exportierten ONNX-Computationsgraphen
  aus.
- Der dokumentierte Installationspfad ist:
  `pip install torch-ort`.
- Der dokumentierte Konfigurationsschritt ist:
  `python -m torch_ort.configure`.
- Der dokumentierte Code-Wrap ist:
  `from torch_ort import ORTModule` und
  `model = ORTModule(build_model())`.
- Die Quelle warnt, dass die Default-Versionen von `torch-ort` und
  `onnxruntime-training` auf spezifische CUDA-Bibliotheksversionen gemappt
  sind und fuer Installationsoptionen auf onnxruntime.ai verwiesen werden
  soll.
- Die Seite verweist auf das Repository
  `https://github.com/microsoft/onnxruntime-training-examples`.

Aion-Entscheidung aus der Quelle:

- Aion aktiviert ORTModule-Training nicht still.
- Die Quelle ist sehr konkret, aber sie zeigt nur den Minimalpfad. Fuer Aion
  braucht dieser Pfad zusaetzliche Gates: Hardware-/Paketabgleich,
  `torch_ort.configure`, Checkpoint-Kompatibilitaet, State-Dict-Verhalten,
  Forward-/Backward-/Loss-Regression gegen den bestehenden Torch-Pfad,
  RNG-/Seed-Kontrolle und Recovery-Tests.
- Auf der aktuellen lokalen Runtime ist Torch XPU sichtbar; die Quelle nennt
  aber CUDA-gemappte Default-Pakete. Deshalb darf Aion daraus keinen
  automatisch passenden Intel-XPU-Trainingspfad ableiten.
- ORTModule wird als Trainingsvertrag im Readiness-Report sichtbar gemacht,
  nicht als neuer Trainer.

Umsetzung im Code:

- `src/aion/onnxruntime_support.py`:
  - `ONNXRUNTIME_TRAINING_DOCS_URL` verweist auf die lab10-Quelle.
  - `ONNXRUNTIME_TORCH_ORT_INSTALL_COMMAND` dokumentiert
    `pip install torch-ort`.
  - `ONNXRUNTIME_TORCH_ORT_CONFIGURE_COMMAND` dokumentiert
    `python -m torch_ort.configure`.
  - `OnnxRuntimeRuntimeInfo` erkennt nun `torch-ort`,
    `torch_ort`-Importierbarkeit, `ORTModule` und Importpfad.
  - `OnnxRuntimeTrainingContract` mappt lab10 auf sechs Gates:
    Installation, Configure gegen lokale PyTorch-Version, ORTModule-Wrap,
    automatisch exportierter ONNX-Trainingsgraph, CUDA-Paketmapping und
    Training-Beispiele.
  - `OnnxRuntimeReadinessReport` exportiert `training_docs_url`,
    `training_contracts`, Install-/Configure-Kommandos und nutzt
    Schema-Version 2.
  - `format_onnxruntime_summary(...)` zeigt `torch-ort`, `ORTModule`,
    Install-/Configure-Hinweise und ORTModule-Training-Gates in Doctor und
    GUI.
  - Markdown-Export hat einen neuen Abschnitt
    `ORTModule Training Contracts`.

- `pyproject.toml`:
  - Neues optionales Extra `onnxruntime-training = ["torch-ort"]`.

- Tests:
  - `tests/test_onnxruntime_support.py` nutzt eine Fake-`torch_ort`-Runtime
    mit `ORTModule`, prueft Version, Importierbarkeit, Schema-Version 2,
    Training-Contracts, Install-/Configure-Kommandos, Summary und Markdown.
  - `tests/test_cli_parser.py` prueft, dass der CLI-Report die lab10-
    Source-Topics, Schema 2 und Training-Contracts exportiert.

Wie es in GUI/Modell aussieht:

- Modell/Training: keine direkte Trainer-Aenderung, kein ORTModule-Wrap im
  aktiven Trainingspfad.
- CLI: `aion onnxruntime-report --output-dir reports/onnxruntime` enthaelt
  jetzt `torch-ort`, `ORTModule`, Install-/Configure-Kommandos und
  Training-Contracts.
- GUI/Doctor: Die Sektion `ONNX Runtime Readiness` zeigt nun, ob `torch_ort`
  importierbar ist, ob `ORTModule` verfuegbar ist und welche Gates vor
  Aktivierung offen sind.
- Architektur: Der vorhandene PyTorch-Pfad bleibt kanonisch; ORTModule wird
  erst nach explizitem Backend-Schalter und Regressionsmessung relevant.

Noch bewusst offen:

- Kein `model = ORTModule(...)` im echten Aion-Trainer.
- Kein automatisches `torch_ort.configure`.
- Keine Installation im Code.
- Keine CUDA-spezifische ORT-Paketwahl ohne lokale Zielhardware- und
  Versionspruefung.
- Keine Checkpoint-/State-Dict-Migration, bevor ein kleines reproduzierbares
  Beispiel und Recovery-Tests existieren.

Checks:

- `ruff check src/aion/onnxruntime_support.py tests/test_onnxruntime_support.py
  tests/test_cli_parser.py`: bestanden.
- `ruff format --check src/aion/onnxruntime_support.py
  tests/test_onnxruntime_support.py tests/test_cli_parser.py`: bestanden.
- `mypy src/aion/onnxruntime_support.py`: bestanden.
- `pytest tests/test_onnxruntime_support.py tests/test_cli_parser.py
  tests/test_public_api.py`: bestanden.

Dokumentationsstatus:

- `QUELLEN_ERKENNTNISSE.md`:
  - Neuer kompakter `lab10`-Eintrag.
  - Status auf Lab `lab02` bis `lab10` aktualisiert.
  - Naechste offene Quelle auf `lab11` gesetzt.
- `QUELLEN_ARBEITSLISTE.md`:
  - `lab10` ist abgehakt.
  - Stand auf 2026-07-07 aktualisiert.
  - Review-Notiz zu lab10 ergaenzt.
- `docs/BEFEHLE.md`:
  - ONNX-Runtime-Readiness beschreibt nun ORTModule-Training,
    `torch-ort`, Configure-Schritt, CUDA-Paketmapping und Aion-Gates.

Naechste Quelle:

- `lab11` Microsoft Semantic Kernel Docs (`lab01` ist als Downloadfehler markiert).

## lab11 - Microsoft Semantic Kernel Docs

Quelle:

- Lokal:
  `_research/downloaded_sources_extra/microsoft/lab11_Microsoft_Semantic_Kernel_Docs.html`
- URL:
  `https://learn.microsoft.com/en-us/semantic-kernel/overview/`
- Sichtbarer Titel:
  `Introduction to Semantic Kernel | Microsoft Learn`
- Metadaten:
  `ms.service=semantic-kernel`, `ms.date=2023-07-11T00:00:00Z`,
  `source_path=semantic-kernel/overview/index.md`

Gelesene Kernaussagen:

- Semantic Kernel ist ein leichtgewichtiges Open-Source-Development-Kit, um
  AI-Agents zu bauen und aktuelle AI-Modelle in C#-, Python- oder Java-Code zu
  integrieren.
- Die Quelle beschreibt Semantic Kernel als Middleware fuer schnelle
  Enterprise-Loesungen.
- Enterprise-Reife wird ueber Flexibilitaet, Modularitaet, Observability,
  Telemetrie, Hooks und Filter begruendet.
- Version 1.0+ wird fuer C#, Python und Java genannt, mit Anspruch auf
  Non-Breaking-Changes.
- Bestehende Chat-APIs sollen laut Quelle auf weitere Modalitaeten wie Voice
  und Video erweiterbar sein.
- Semantic Kernel soll Modellwechsel erleichtern, ohne die gesamte Codebasis
  umzuschreiben.
- Fuer Business-Prozesse verbindet Semantic Kernel Prompts mit bestehenden
  APIs. Das Modell fordert einen Funktionsaufruf an, die Middleware uebersetzt
  diesen Request in einen Funktionsaufruf und gibt die Ergebnisse zurueck an
  das Modell.
- Bestehender Code kann als Plugin eingebunden werden.
- OpenAPI-Spezifikationen werden als Portabilitaetsformat genannt, unter
  anderem mit Verweis auf Microsoft 365 Copilot.
- Der Quickstart soll Agenten bauen, die automatisch Funktionen aufrufen.

Aion-Entscheidung aus der Quelle:

- Aion aktiviert keine freie Modell-zu-Python-Ausfuehrung.
- Die Quelle ist wertvoll als Agenten-/Plugin-/Middleware-Vertrag: Modelle
  duerfen Toolaufrufe anfragen, aber Aion muss validieren, erlauben,
  protokollieren und kontrolliert ausfuehren.
- Hooks und Filter werden als technische Pflicht-Gates interpretiert:
  Berechtigungen, Secret-Redaction, Grounding, Fairness-sensitive Toolaktionen
  und Ergebnisvalidierung.
- Telemetrie wird mit Aions lokalen Activity-Logs verbunden, nicht mit
  ungefragter externer Beobachtung.
- OpenAPI wird vorerst als statisches Tool-Manifest geplant. Aktive externe
  Aufrufe brauchen spaeter separate Credentials, Rate-Limits und
  Nutzerfreigabe.
- Voice/Video werden als spaetere Adapter-Grenze dokumentiert, nicht als jetzt
  implementierte Multimodal-Pipeline.

Umsetzung im Code:

- `src/aion/semantic_kernel_support.py`:
  - Neues Modul fuer Semantic-Kernel-Agenten-Readiness.
  - Erkennt optional installiertes `semantic-kernel` und Importierbarkeit von
    `semantic_kernel`, ohne das Paket schwer zu importieren.
  - Neue Dataclasses `SemanticKernelRuntimeInfo`,
    `SemanticKernelCapability`, `SemanticKernelIntegrationGate` und
    `SemanticKernelReadinessReport`.
  - `build_semantic_kernel_readiness_report(...)` mappt lab11-Themen auf acht
    Aion-Faehigkeiten: Agent middleware boundary, Existing API bridge,
    Function-call mediation, Hooks and filters, Telemetry observability,
    OpenAPI plugin portability, Model swapping und Multimodal expansion.
  - Integration-Gates dokumentieren Plugin-Registry, Function-call-Allowlist,
    Hooks/Filter, Telemetry-Vertrag, OpenAPI-Import, Version-Vertrag und
    Multimodal-Grenze.
  - `format_semantic_kernel_summary(...)` macht dieselben Informationen fuer
    Doctor und GUI sichtbar.
  - `write_semantic_kernel_readiness_report(...)` schreibt JSON und Markdown.

- `src/aion/cli.py`:
  - Neuer Befehl `aion semantic-kernel-report`.
  - `aion doctor` zeigt jetzt eine `Semantic Kernel Agent Middleware`-Sektion.

- `src/aion/gui.py`:
  - Der Status-/Hardware-Tab zeigt dieselbe Semantic-Kernel-Sektion.

- `pyproject.toml`:
  - Neues optionales Extra `semantic-kernel = ["semantic-kernel>=1.0"]`.

- `docs/sphinx/api.rst`:
  - `aion.semantic_kernel_support` ist in der leichten API-Referenz enthalten.

- Tests:
  - `tests/test_semantic_kernel_support.py` prueft Fake-Runtime,
    fehlende Runtime, Source-Topic-Mapping, Summary und JSON/Markdown-Export.
  - `tests/test_cli_parser.py` prueft den neuen CLI-Report.
  - `tests/test_public_api.py` und `tests/test_sphinx_support.py` sichern
    Public-API-Docstrings und Sphinx-Autodoc-Eintrag.

Wie es in GUI/Modell aussieht:

- Modell/Training: keine direkte Trainer-Aenderung, kein neuer Agentenrunner
  und keine freie Funktionsausfuehrung aus Modelltext.
- CLI: `aion semantic-kernel-report --output-dir reports/semantic-kernel`
  schreibt `semantic_kernel_readiness_report.json` und
  `semantic_kernel_readiness_report.md`.
- GUI/Doctor: Die neue Sektion `Semantic Kernel Agent Middleware` zeigt Quelle,
  Paketstatus, Quellenthemen, Faehigkeiten, Integrations-Gates und
  Install-Hinweis.
- Architektur: Semantic Kernel wird als spaeterer Tool-/Agentenpfad
  dokumentiert. Toolaufrufe bleiben hinter Registry, Allowlist,
  Argument-Schema, Filtern, Grounding und Activity-Logs.

Noch bewusst offen:

- Kein Agentenloop.
- Keine automatische Installation von `semantic-kernel`.
- Kein Import oder Ausfuehren externer OpenAPI-Tools.
- Kein automatischer Voice-/Video-Adapter.
- Keine freie Python-Codeausfuehrung durch Modellantworten.
- Keine heimliche Cloud-/Netzwerkbindung.

Checks:

- `ruff check src/aion/semantic_kernel_support.py
  tests/test_semantic_kernel_support.py tests/test_cli_parser.py src/aion/cli.py
  src/aion/gui.py`: bestanden.
- `ruff format --check src/aion/semantic_kernel_support.py
  tests/test_semantic_kernel_support.py tests/test_cli_parser.py src/aion/cli.py
  src/aion/gui.py`: bestanden.
- `mypy src/aion/semantic_kernel_support.py`: bestanden.
- `pytest tests/test_semantic_kernel_support.py tests/test_cli_parser.py
  tests/test_public_api.py tests/test_sphinx_support.py`: bestanden.
- Voller Projektcheck: `pytest` 470 bestanden, `ruff check .`, `ruff format
  --check .`, `mypy src`, `git diff --check`, `aion doctor`,
  GUI-Import und `aion semantic-kernel-report --output-dir
  .tmp/semantic-kernel-lab11-check`: bestanden.

Dokumentationsstatus:

- `QUELLEN_ERKENNTNISSE.md`:
  - Neuer kompakter `lab11`-Eintrag.
  - Status auf Lab `lab02` bis `lab11` aktualisiert.
  - Naechste offene Quelle auf `lab12` gesetzt.
- `QUELLEN_ARBEITSLISTE.md`:
  - `lab11` ist abgehakt.
  - Review-Notiz zu lab11 ergaenzt.
- `docs/BEFEHLE.md`:
  - Neuer Abschnitt `Semantic-Kernel-Agenten-Readiness`.
- `_research/pdf_quellen/PDF_QUELLEN.md`:
  - PDF-Abgleich auf 2026-07-07 aktualisiert: 55 PDFs, keine neuen Dateien,
    `pdf30` weiter defekt.

Naechste Quelle:

- `lab12` Microsoft Responsible AI Standard (`lab01` ist als Downloadfehler markiert).

---

## 2026-07-07 - lab12 Microsoft Responsible AI Standard

Quelle:

- Lokale Datei:
  `_research/downloaded_sources_extra/microsoft/lab12_Microsoft_Responsible_AI_Standard.html`
- Quell-URL:
  `https://www.microsoft.com/en-us/ai/responsible-ai`
- Titel/Signal:
  `Responsible AI: Ethical policies and practices | Microsoft AI`
- PDF-Abgleich:
  `_research/pdf_quellen/PDF_QUELLEN.md` wurde erneut gezaehlt. Ergebnis:
  55 PDF-Dateien im Ordner `pdfs`, 55 Katalogzeilen, `pdf30` bleibt
  beschaedigt. Keine neue PDF-Datei wurde in dieser Iteration gefunden.

Gelesene Kernaussagen:

- Die Seite positioniert `Responsible AI at Microsoft` als Sammlung von
  Tools, Practices und Policies, um Responsible-AI-Prinzipien umzusetzen.
- Microsoft beschreibt verantwortliche AI als Design, Build und Release von
  AI-Technologien mit Menschen im Zentrum.
- Die Quelle nennt sechs Kernwerte:
  Fairness, Reliability and safety, Privacy and security, Transparency,
  Accountability und Inclusiveness.
- Als Transparenzsignal wird der `2025 Responsible AI Transparency Report`
  genannt.
- Als Engineering-/Governance-Signale erscheinen Red-Teaming generativer
  AI-Produkte, sichere und vertrauenswuerdige Apps mit Azure AI,
  Responsible AI Dashboard, Human-AI-Interaction, Frontier Governance
  Framework, Microsoft Privacy Commitments, Customer Copyright Commitment,
  Open-Source-Responsible-AI-Tools und globale AI-Governance.

Aion-Entscheidung aus der Quelle:

- Die Quelle wird nicht als pauschale Antwortzensur umgesetzt.
- Aion soll bei rechtmaessigen, belegten und im Kontext beantwortbaren
  Anfragen direkt antworten koennen.
- Die Quelle wird als messbarer Kontrollvertrag fuer Training, Evaluation,
  Logging, GUI/Doctor und spaetere Modell-/Datenkarten umgesetzt.
- Fairness bedeutet fuer Aion: diskriminierende Trainingssignale markieren,
  reporten und menschlich pruefen, statt sie blind zu trainieren oder
  stillschweigend zu loeschen.
- Reliability and safety bedeutet: Grounding und `unknown=true` sind
  vorzuziehen, wenn keine belastbare Grundlage vorhanden ist.
- Privacy and security bedeutet: keine Secrets in Logs und spaeter
  Provenance-/Consent-Pruefung fuer Trainingsdaten.
- Accountability bedeutet: Recht, Medizin, Arbeit, Strafzumessung und andere
  Hochrisikoentscheidungen sind Review-Vertraege, keine autonomen
  Modellurteile.
- Inclusiveness bleibt als offener Punkt sichtbar, weil explizite
  Accessibility-, Mehrsprachigkeits- und inklusive UX-Tests noch fehlen.

Umsetzung im Code:

- `src/aion/microsoft_responsible_ai_support.py`:
  - Neues dependency-freies Report-Modul.
  - Konstanten fuer Quelle, Principles, Tools und Transparency-Report.
  - Dataclasses `MicrosoftResponsibleAIValue`,
    `MicrosoftResponsibleAIPractice` und
    `MicrosoftResponsibleAIReadinessReport`.
  - `build_microsoft_responsible_ai_report()` mappt die sechs Werte auf
    Aion-Kontrollen.
  - Praxis-Gates dokumentieren Transparency Report, Red-Team-Learnings,
    Azure-AI-Trustworthy-App-Signale, Responsible AI Dashboard,
    Human-AI-Interaction, Frontier Governance, Privacy Commitments,
    Customer Copyright Commitment, Open-Source-Tools und Global Governance.
  - `format_microsoft_responsible_ai_summary(...)` liefert die Doctor-/GUI-
    Ansicht.
  - `write_microsoft_responsible_ai_report(...)` schreibt JSON und Markdown.

- `src/aion/cli.py`:
  - Neuer Befehl `aion microsoft-responsible-ai-report`.
  - `aion doctor` zeigt jetzt eine `Microsoft Responsible AI`-Sektion.

- `src/aion/gui.py`:
  - Der Status-/Hardware-Tab zeigt dieselbe Microsoft-RAI-Sektion.

- `docs/sphinx/api.rst`:
  - `aion.microsoft_responsible_ai_support` ist in der leichten
    API-Referenz enthalten.

- Tests:
  - `tests/test_microsoft_responsible_ai_support.py` prueft sechs Werte,
    Source-Topics, Summary, stabile JSON-Struktur und Markdown-Export.
  - `tests/test_cli_parser.py` prueft den neuen CLI-Report.
  - `tests/test_public_api.py` und `tests/test_sphinx_support.py` sichern
    Docstrings und Sphinx-Autodoc.

Wie es in GUI/Modell aussieht:

- Modell/Training:
  - Keine direkte Trainer-Aenderung und kein neuer Safety-Classifier.
  - Der bestehende Trainings-/Quellenpfad bekommt einen expliziten
    Microsoft-RAI-Vertrag gegen Bias, Halluzinationen ohne Grounding,
    Secret-Leaks und autonome Hochrisikoentscheidungen.
- CLI:
  - `aion microsoft-responsible-ai-report --output-dir
    reports/microsoft-responsible-ai` schreibt
    `microsoft_responsible_ai_report.json` und
    `microsoft_responsible_ai_report.md`.
- GUI/Doctor:
  - Die Sektion `Microsoft Responsible AI` zeigt Quelle, Principles, Tools,
    Transparency-Report, Werte-Readiness, Practice-Gates, offene Werte und
    offene Practice-Gates.

Noch bewusst offen:

- Keine automatische Red-Team-Suite.
- Kein Responsible-AI-Dashboard mit Metrikplots, bis die Metriken als
  maschinenlesbare Reports existieren.
- Kein automatischer Rechts-/Medizin-/Arbeits- oder Strafentscheid.
- Keine pauschale Lizenz-/Copyright-Freigabe fuer Trainingsdaten ohne
  spaetere Provenance-Pruefung.
- Keine Behauptung vollstaendiger Inclusiveness ohne Accessibility-,
  Mehrsprachigkeits- und UX-Tests.

Checks:

- `ruff check src/aion/microsoft_responsible_ai_support.py src/aion/cli.py
  src/aion/gui.py tests/test_microsoft_responsible_ai_support.py
  tests/test_cli_parser.py tests/test_public_api.py tests/test_sphinx_support.py`:
  bestanden.
- `ruff format --check src/aion/microsoft_responsible_ai_support.py
  src/aion/cli.py src/aion/gui.py tests/test_microsoft_responsible_ai_support.py
  tests/test_cli_parser.py tests/test_public_api.py tests/test_sphinx_support.py`:
  bestanden.
- `mypy src/aion/microsoft_responsible_ai_support.py`: bestanden.
- `pytest tests/test_microsoft_responsible_ai_support.py
  tests/test_cli_parser.py tests/test_public_api.py tests/test_sphinx_support.py`:
  38 bestanden.
- Voller Projektcheck: `ruff check .`, `ruff format --check .`, `mypy src`
  und `pytest`: bestanden, 475 Tests.
- Einstiegspunkte: `aion microsoft-responsible-ai-report --output-dir
  %TEMP%/aion_microsoft_responsible_ai_lab12_check`, `aion doctor` und
  GUI-Import `from aion.gui import AionMainWindow`: bestanden.
- `pre-commit run --all-files`: bestanden nach Freigabe fuer den
  Pre-Commit-Cache unter `$HOME/.cache/pre-commit`.

Dokumentationsstatus:

- `QUELLEN_ERKENNTNISSE.md`:
  - Neuer kompakter `lab12`-Eintrag.
  - Status auf Lab `lab02` bis `lab12` aktualisiert.
  - Naechste offene Quelle auf `lab13` gesetzt.
- `QUELLEN_ARBEITSLISTE.md`:
  - `lab12` ist abgehakt.
  - Review-Notiz zu lab12 ergaenzt.
- `docs/BEFEHLE.md`:
  - Neuer Abschnitt `Microsoft-Responsible-AI-Readiness`.
- `_research/pdf_quellen/PDF_QUELLEN.md`:
  - PDF-Abgleich auf 2026-07-07 in der lab12-Iteration aktualisiert.

Naechste Quelle:

- `lab13` Meta Llama GitHub (`lab01` ist als Downloadfehler markiert).

---

## 2026-07-07 - lab13 Meta Llama GitHub

Quelle:

- Lokale Datei:
  `_research/downloaded_sources_extra/meta/lab13_Meta_Llama_GitHub.html`
- Quell-URL:
  `https://github.com/meta-llama`
- Titel/Signal:
  `Meta Llama - GitHub`
- PDF-Abgleich:
  `_research/pdf_quellen/PDF_QUELLEN.md` wurde erneut gezaehlt. Ergebnis:
  55 PDF-Dateien im Ordner `pdfs`, 55 Katalogzeilen, `pdf30` bleibt
  beschaedigt. Keine neue PDF-Datei wurde in dieser Iteration gefunden.

Gelesene Kernaussagen:

- Die Meta-Llama-GitHub-Organisation nennt 12 sichtbare Repositories.
- `llama` ist als Inference-Code fuer Llama-Modelle beschrieben.
- `llama3` ist ein Archiv der offiziellen Meta-Llama-3-GitHub-Seite.
- `llama-cookbook` buendelt Einstieg, Inference, Fine-Tuning, RAG,
  End-to-End-Probleme und Provider-Services.
- `codellama` ist ein Archiv fuer CodeLlama-Inference-Code.
- `llama-models` stellt Utilities fuer Llama-Modelle bereit.
- `PurpleLlama` stellt Werkzeuge bereit, um LLM-Security zu bewerten und
  zu verbessern.
- `llama-api-python` und `llama-api-typescript` sind offizielle API-Clients.
- `prompt-ops` adressiert Prompt-Optimierung.
- `llama-verifications` nennt funktionale Tests und Benchmarks fuer
  Llama-Modellprovider.
- `synthetic-data-kit` ist fuer hochwertige synthetische Datensaetze
  beschrieben.
- `llama-stack-ops` enthaelt Ops-Dateien fuer den Llama-Stack.

Aion-Entscheidung aus der Quelle:

- Die Quelle wird nicht als stiller Backend-Wechsel umgesetzt.
- Es werden keine Llama-Gewichte, API-Clients oder Provider automatisch
  aktiviert.
- Meta Llama wird als Oekosystemvertrag dokumentiert: Aion muss spaeter
  explizite Grenzen fuer Llama-Inference, Rezept-Workflows, RAG,
  Security-Assessment, Provider-Verifikation, Prompt-Optimierung,
  synthetische Daten, API-Integration und Ops erfuellen.
- Der lokale PyTorch/MoE-Trainings- und Inferenzpfad bleibt aktiv.
- RAG-Grounding ist das einzige Gate, das bereits direkt durch Aions
  bestehendes striktes Grounding gestuetzt wird; die anderen Gates bleiben
  sichtbar geplant, statt als fertig behauptet zu werden.

Umsetzung im Code:

- `src/aion/meta_llama_support.py`:
  - Neues dependency-freies Report-Modul.
  - Dataclasses `MetaLlamaRepository`, `MetaLlamaReadinessGate` und
    `MetaLlamaReadinessReport`.
  - `build_meta_llama_readiness_report()` mappt die 12 sichtbaren
    Repositories auf Aion-Entscheidungen.
  - Readiness-Gates fuer Llama-Inference-Boundary, Recipe-Workflow,
    RAG-Grounding, Security-Assessment, Provider-Verifikation,
    Prompt-Optimierung, Synthetic-Data-Provenance, API-Isolation und
    Ops-Boundary.
  - `format_meta_llama_summary(...)` liefert die Doctor-/GUI-Ansicht.
  - `write_meta_llama_readiness_report(...)` schreibt JSON und Markdown.

- `src/aion/cli.py`:
  - Neuer Befehl `aion meta-llama-report`.
  - `aion doctor` zeigt jetzt eine `Meta Llama Ecosystem`-Sektion.

- `src/aion/gui.py`:
  - Der Status-/Hardware-Tab zeigt dieselbe Meta-Llama-Sektion.

- `docs/sphinx/api.rst`:
  - `aion.meta_llama_support` ist in der leichten API-Referenz enthalten.

- Tests:
  - `tests/test_meta_llama_support.py` prueft Repository-Liste, Summary,
    JSON-Struktur und Markdown-Export.
  - `tests/test_cli_parser.py` prueft den neuen CLI-Report.
  - `tests/test_public_api.py` und `tests/test_sphinx_support.py` sichern
    Docstrings und Sphinx-Autodoc.

Wie es in GUI/Modell aussieht:

- Modell/Training:
  - Keine Trainer-Aenderung, kein Llama-Checkpoint-Loader und kein
    automatischer API-Client.
  - Der bestehende lokale PyTorch/MoE-Pfad bleibt der aktive Pfad.
- CLI:
  - `aion meta-llama-report --output-dir reports/meta-llama` schreibt
    `meta_llama_ecosystem_report.json` und
    `meta_llama_ecosystem_report.md`.
- GUI/Doctor:
  - Die Sektion `Meta Llama Ecosystem` zeigt Quelle, Repository-Zaehler,
    umgesetzte Gates, offene Gates, lokale Aion-Position und den passenden
    Report-Befehl.

Noch bewusst offen:

- Kein Llama-Gewichtsdownload.
- Kein Llama-API-Client oder externer Providerpfad.
- Kein automatisches Uebernehmen von Cookbook-Rezepten in Trainingslaeufe.
- Keine PurpleLlama-Security-Suite.
- Keine Provider-Verifikationssuite.
- Keine Prompt-Ops-Automatisierung.
- Keine Synthetic-Data-Pipeline ohne Provenance- und Qualitaetspruefung.
- Kein Llama-Stack-Deployment.

Checks:

- `ruff check src/aion/meta_llama_support.py src/aion/cli.py src/aion/gui.py
  tests/test_meta_llama_support.py tests/test_cli_parser.py
  tests/test_public_api.py tests/test_sphinx_support.py`: bestanden.
- `ruff format src/aion/meta_llama_support.py src/aion/cli.py
  src/aion/gui.py tests/test_meta_llama_support.py tests/test_cli_parser.py
  tests/test_public_api.py tests/test_sphinx_support.py`: ausgefuehrt.
- `mypy src/aion/meta_llama_support.py`: bestanden.
- `pytest tests/test_meta_llama_support.py tests/test_cli_parser.py
  tests/test_public_api.py tests/test_sphinx_support.py`: 39 bestanden.
- Voller Projektcheck: `ruff check .`, `ruff format --check .`, `mypy src`
  und `pytest`: bestanden, 480 Tests.
- Einstiegspunkte: `aion meta-llama-report --output-dir
  .tmp/meta-llama-lab13-check`, `aion doctor` und GUI-Import
  `from aion.gui import AionMainWindow`: bestanden.
- `pre-commit run --all-files`: blockiert, weil der Benutzer-Cache unter
  `$HOME/.cache/pre-commit` in dieser Sandbox schreibgeschuetzt ist.
  Der Versuch brach vor den eigentlichen Hooks mit `attempt to write a
  readonly database` ab.

Dokumentationsstatus:

- `QUELLEN_ERKENNTNISSE.md`:
  - Neuer kompakter `lab13`-Eintrag.
  - Status auf Lab `lab02` bis `lab13` aktualisiert.
  - Naechste offene Quelle auf `lab14` gesetzt.
- `QUELLEN_ARBEITSLISTE.md`:
  - `lab13` ist abgehakt.
  - Review-Notiz zu lab13 ergaenzt.
- `docs/BEFEHLE.md`:
  - Neuer Abschnitt `Meta-Llama-Oekosystem-Readiness`.
- `_research/pdf_quellen/PDF_QUELLEN.md`:
  - PDF-Abgleich auf 2026-07-07 in der lab13-Iteration aktualisiert.

Naechste Quelle:

- `lab14` Meta Llama Cookbook (`lab01` ist als Downloadfehler markiert).

---

## 2026-07-12 - lab14 Meta Llama Cookbook

Quelle:

- Lokale Datei:
  `_research/downloaded_sources_extra/meta/lab14_Meta_Llama_Cookbook.html`
- Quell-URL:
  `https://github.com/meta-llama/llama-cookbook`
- Qualitaetspruefung:
  Vollstaendige GitHub-Repository-Seite mit eingebettetem README, Dateibaum
  und Quellrevision; kein Redirect und keine reine Metadatenseite.
- PDF-Abgleich:
  55 PDF-Dateien und 55 Katalogeintraege; `pdf30` bleibt beschaedigt. Die
  HTML-Quelle fuegte keine neue PDF-Datei hinzu.

Gelesene Kernaussagen:

- Das Cookbook ist der offizielle Einstieg fuer Inferenz, Fine-Tuning und
  End-to-End-Anwendungen mit der Llama-Modellfamilie.
- Es deckt verbreitete Community-Ansaetze und aktuelle Rezepte fuer Text- und
  Vision-Modelle ab.
- `Getting Started` verweist auf Inferenz-, Fine-Tuning- und RAG-Beispiele.
- `3P Integrations` enthaelt Provider-Rezepte; `End to End Use Cases` deckt
  verschiedene Domaenen und Anwendungen ab.
- Ein Llama-4-Scout-Rezept nennt eine modellgebundene 5M-Langkontext-
  Demonstration. Das ist kein Beleg fuer Aions Kontextfenster oder Ausgabe.
- Der README nennt einen Repository-Umbau und `archive-main` als Snapshot vor
  dem Refactoring.
- Fuer Llama 2, 3, 3.1, 3.2, 3.3 und 4 werden modellfamilienbezogene Lizenzen
  und Acceptable Use Policies verlinkt.

Aion-Entscheidung aus der Quelle:

- Cookbook-Inhalte werden als versionierte Rezeptvertraege behandelt, nicht
  als automatisch ausfuehrbarer Fremdcode.
- Kein Gewichtsdownload, Llama-API-Zugriff oder Providerwechsel wird aktiviert.
- Langkontextzahlen bleiben modell- und revisionsgebundene Evidenz. Vor einer
  Aion-Angabe sind Tests fuer effektiven Recall, Speicher, Latenz, Tokenizer
  und begrenzte Ausgabe noetig.
- Text/Vision verlangt explizite Adapter, Eingabeschemata, Preprocessing,
  Ressourcenbudgets und Tests. Die Quelle belegt fuer Aion weder Audio noch
  Video.
- Jedes externe Modell braucht vor Nutzung dokumentierte Modellkarte, Lizenz
  und Use-Policy-Pruefung.

Umsetzung im Code:

- `src/aion/meta_llama_support.py`:
  - Report-Schema von 1 auf 2 angehoben.
  - `META_LLAMA_COOKBOOK_URL` und `MetaLlamaCookbookRecipe` ergaenzt.
  - Sieben Rezeptvertraege fuer Inferenz, Fine-Tuning, RAG, Text/Vision,
    Langkontext, Drittanbieter-Integrationen und End-to-End-Anwendungen.
  - Vier neue Gates: `Long-context evidence`, `Text and vision boundary`,
    `Recipe revision pinning` und `Model license and use policy`.
  - JSON und Markdown enthalten Rezeptanzahl und Rezeptvertragstabelle.
  - Summary nennt Cookbook-Quelle, sieben Bereiche und insgesamt 13 Gates.
- `src/aion/cli.py`:
  - `meta-llama-report` gibt zusaetzlich `Cookbook-Rezepte: 7` aus.
- `tests/test_meta_llama_support.py` und `tests/test_cli_parser.py`:
  - Schema 2, sieben Rezepte, 13 Gates, 5M-Modellbindung, Modalitaetsgrenze,
    Lizenzgate, Summary und Markdown werden abgesichert.

Wie es in GUI/Modell aussieht:

- Modell/Training:
  - Keine Aenderung des lokalen PyTorch-/Sparse-MoE-Pfads.
  - Kein Llama-Checkpoint, keine API und kein Provider werden aktiviert.
  - Die bestehende Trennung von Gesamt- und pro Token aktiver MoE-Kapazitaet
    bleibt unveraendert.
- CLI:
  - `aion meta-llama-report --output-dir reports/meta-llama` schreibt Schema 2
    mit 12 Repositories, sieben Cookbook-Rezepten und 13 Gates.
- GUI/Doctor:
  - Die gemeinsame Sektion zeigt die Cookbook-Quelle, sieben Rezeptbereiche,
    `Gates: 1/13` und die offenen Aktivierungsbedingungen.
  - Der Status sagt explizit, dass 5M Kontext, Audio, Video und Million-Token-
    Ausgabe fuer Aion nicht als umgesetzt gelten.

Checks:

- Fokussiert: Ruff-Lint und Ruff-Format-Check bestanden; mypy fuer
  `meta_llama_support.py` bestanden; 40 Report-/CLI-/Public-API-/Sphinx-Tests
  bestanden.
- Vollstaendig: `ruff check .`, `ruff format --check .` und `mypy src`
  bestanden; 481 Tests bestanden.
- Runtime: Python 3.14.5; `aion doctor` bestanden und meldet Torch 2.12.0+xpu,
  `xpu:0` sowie erfolgreiche XPU-/CPU-Tensorproben.
- Einstiegspunkte: GUI-Import bestanden; `aion meta-llama-report --output-dir
  .tmp/meta-llama-lab14-check` schreibt JSON/Markdown mit 7 Rezepten und 13
  Gates.
- Pre-Commit mit workspace-lokalem Cache: Black, Ruff und mypy bestanden.

Dokumentationsstatus:

- `QUELLEN_ERKENNTNISSE.md`: kompakter `lab14`-Eintrag und naechste Quelle
  `lab15`.
- `QUELLEN_ARBEITSLISTE.md`: `lab14` abgehakt und Review-Notiz ergaenzt.
- `BEFEHLE.md`: Schema-2-Rezeptvertraege und Grenzen ergaenzt.
- `_research/pdf_quellen/PDF_QUELLEN.md`: PDF-Abgleich auf 2026-07-12 gesetzt.

Naechste Quelle:

- `lab15` Torchtune Docs (`lab01` ist als Downloadfehler markiert).
