# Distributed Training und DDP

Stand: 2026-05-20

Die Quellen `ai06` (`PyTorch DDP Tutorial`) und `ai07` (`What is Distributed
Data Parallel`) wurden als lokale PyTorch-Seiten gelesen. Aion trainiert aktuell
bewusst als einzelner Prozess. Wenn ein Lauf versehentlich ueber `torchrun` mit
`WORLD_SIZE > 1` gestartet wird, blockiert Aion den Trainingsstart, damit nicht
mehrere unkoordinierte Prozesse denselben Checkpoint schreiben.

Ergaenzung aus `ai25` (`HF Accelerate Quicktour`): `aion doctor` zeigt jetzt
zusaetzlich, ob Hugging Face Accelerate installiert ist, welche Version und
welche Default-Config gefunden wurden. Die Quelle empfiehlt `accelerate config`
oder `write_basic_config(mixed_precision='fp16')` sowie `accelerate env` zur
Verifikation. Aion nutzt diese Information vorerst als Readiness-Diagnose, nicht
als versteckten Launch-Schalter.

## Erkenntnisse aus ai06

- DistributedDataParallel nutzt einen Prozess pro Modell-Replikat.
- Jedes DDP-Replikat braucht eine korrekt initialisierte Process Group.
- DDP synchronisiert Gradienten im Backward-Pass ueber Autograd-Hooks.
- GPU-Devices sollen nicht von mehreren DDP-Prozessen gleichzeitig genutzt
  werden: praktisch ein Prozess pro GPU.
- Checkpoints sollen rank-bewusst geschrieben werden. Typisch schreibt nur
  Rank 0, andere Ranks warten per Synchronisation und laden danach mit passender
  `map_location`.
- DDP-Synchronisationspunkte muessen in allen Prozessen in derselben Reihenfolge
  erreicht werden. Unterschiedliche Workloads koennen Timeouts verursachen.
- `ai07` betont zusaetzlich `DistributedSampler`: Datenparallelismus darf nicht
  heissen, dass alle Ranks dieselben Batches sehen. Spaeter muss jeder Rank
  nicht-ueberlappende Datenanteile bekommen.
- DDP repliziert das Modell nur einmal pro Prozess und vermeidet dadurch die
  zusaetzlichen Kosten und GIL-Probleme von `DataParallel`.

## Umsetzung in Aion

- `src/aion/distributed.py` liest `RANK`, `LOCAL_RANK` und `WORLD_SIZE`.
- Die Werte werden validiert: `WORLD_SIZE >= 1`, Ranks nicht negativ und
  `RANK < WORLD_SIZE`.
- `aion train` erkennt Torchrun/DDP-Umgebungen vor dem eigentlichen Training.
- Bei `WORLD_SIZE > 1` bricht Aion kontrolliert mit einer klaren Fehlermeldung
  ab, statt Checkpoints zu gefaehrden.
- `aion doctor` zeigt eine DDP-Readiness-Zusammenfassung inklusive
  `torch.distributed`-Verfuegbarkeit und DistributedSampler-Regel.
- Checkpoint-Sidecars speichern die aktuelle Distributed-Umgebung, damit spaeter
  nachvollziehbar bleibt, ob ein Modellstand im Single-Process- oder
  Distributed-Kontext geschrieben wurde.
- `aion doctor` zeigt Accelerate-Readiness und ausgewaehlte Config-Schluessel,
  falls Accelerate installiert und konfiguriert ist.
- Tests pruefen Default-Single-Process, Torchrun-Umgebungsvariablen und den
  Schutz gegen versehentliche Multi-Process-Laeufe.

## Warum noch kein echtes DDP

Echtes DDP muss gemeinsam mit Modellverwaltung, Pause/Stop, CPU-Offload,
CUDA/XPU-Auswahl, Checkpoint-Sidecars und GUI-Prozesssteuerung rank-sicher
gebaut werden. Ein halb eingebauter DDP-Schalter waere gefaehrlicher als kein
DDP, weil mehrere Prozesse denselben Modellstand zerstoeren koennten.

## Spaetere Ausbaustufe

Der naechste echte DDP-Schritt sollte separat erfolgen:

- eigener CLI-Modus fuer `torchrun`
- Initialisierung und Cleanup der Process Group
- genau ein Prozess pro Accelerator
- `DistributedSampler` fuer Trainingsdaten
- Distributed-Metadaten in Modellverwaltung und GUI sichtbar machen
- Rank-0-Checkpointing plus Synchronisation
- rank-sichere Logs und Metadaten
- Tests fuer Environment-Parsing und mindestens CPU/Gloo-Minimalpfad
- spaeter optionaler Accelerate-Launcher, aber erst wenn Rank-0-Checkpointing,
  DistributedSampler und GUI-Prozesssteuerung stabil sind
