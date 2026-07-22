# Recherche-Synthese fuer den Neustart

Stand: 2026-05-12

## Umfang

Ich habe 123 Quellen heruntergeladen und lokal indexiert:

- 13 DeepSeek-nahe Quellen (`ds01` bis `ds13`)
- 60 KI/Python-Quellen (`ai01` bis `ai60`)
- 50 Software-Engineering-Quellen (`se01` bis `se50`)

Der vollstaendige Index liegt in `_research/QUELLENINDEX.md`, die maschinenlesbare Liste in `_research/sources_manifest.json`, die Downloads unter `_research/downloaded_sources/`.

## Kernerkenntnisse fuer dieses Projekt

### 1. Erst ein solides Mini-GPT, dann erst "super schlau"

Die Forschungslinie von "Attention is All You Need" ueber GPT-2/GPT-3 bis Chinchilla zeigt: Sprachmodelle werden nicht durch einzelne Tricks schlau, sondern durch eine abgestimmte Kombination aus Architektur, Datenmenge, Trainingsbudget, Evaluation und Inferenzstrategie (`ai34`, `ai35`, `ai36`, `ai37`, `ai38`). Fuer dieses Projekt bedeutet das: Wir bauen zuerst einen korrekten, testbaren Decoder-Transformer, der wirklich stabil trainiert. Danach skalieren wir Kontext, Modellgroesse und Daten.

### 2. Der aktuelle Code braucht Positionsinformation und laengeren Kontext

Ein Decoder-Transformer ohne Positionsinformation kann Reihenfolge nur schlecht lernen. Moderne Varianten nutzen Positions-Embeddings oder Rotary Position Embeddings (`ai34`, `ai46`). Der alte Stand nutzt nur Token-Embeddings und 64 Tokens Kontext. Der Neustart sollte mindestens 256 Tokens Kontext unterstuetzen und sauber fuer 512/1024 skalierbar sein.

### 3. Daten muessen gestreamt und in Bloecke gepackt werden

Die Hugging-Face-Datasets-Dokumentation empfiehlt Streaming, wenn Datensaetze gross sind oder nicht komplett in RAM/Disk-Preprocessing passen (`ai21`, `ai22`). Die bisherige Pipeline liest eine grosse Textdatei komplett in den Speicher. Der neue Ansatz sollte Textdaten inkrementell tokenisieren, in Bloecke packen, shufflen und Checkpoints speichern.

### 4. CPU und GPU gehoeren in denselben Codepfad

PyTorch beschreibt CUDA als explizites Device-Modell: Tensoren und Modelle muessen auf dasselbe Device, und CUDA sollte erkannt, aber nicht vorausgesetzt werden (`ai01`, `ai02`, `ai03`). Der Trainingscode soll deshalb `auto`, `cpu`, `cuda`, spaeter optional `mps`/`xpu` als Device-Optionen haben. CPU bleibt Fallback, GPU ist bevorzugt.

### 5. Mixed Precision ist GPU-Optimierung, nicht GUI-Zauber

Automatic Mixed Precision reduziert Speicher- und Rechenkosten auf kompatiblen GPUs (`ai04`, `ai05`). Das gehoert in den Training Loop. Die GUI selbst "trainiert nicht auf GPU"; sie steuert Worker-Prozesse/Threads, zeigt GPU-Metriken und startet Trainingsjobs, waehrend PyTorch das Modell auf CUDA ausfuehrt.

### 6. Inferenz braucht Sampling-Strategien

Hugging Face Generation-Docs und DeepSeek-R1-Empfehlungen zeigen, dass Temperatur, Top-p/Top-k und Max-Laenge entscheidend sind (`ai18`, `ds01`). Reines Argmax macht kleine Modelle schnell repetitiv. Der neue Prompt-Modus braucht konfigurierbare Sampling-Parameter und eine klare Kontextbegrenzung.

### 7. DeepSeek ist vor allem als Pipeline- und Effizienzvorbild nuetzlich

DeepSeek-R1 zeigt: Reasoning entsteht nicht nur aus Pretraining, sondern aus Post-Training/RL, Cold-Start-Daten, Distillation und Evaluationsdisziplin (`ds01`, `ds02`). DeepSeek-V3/V2/MoE zeigen Effizienzideen wie MoE und spezialisierte Architekturentscheidungen (`ds03`, `ds04`, `ds05`, `ds06`, `ds10`, `ds11`). Fuer einen lokalen Einstieg uebernehmen wir nicht die riesige Architektur, sondern die Arbeitsweise: saubere Stufen, Evaluation, Distillation als spaeterer Schritt.

### 8. GRPO/RL ist spaeter, nicht Tag 1

TRLs GRPO-Trainer und DeepSeek-R1 machen RL fuer Reasoning relevant (`ai27`, `ds01`, `ds02`). Fuer dieses Projekt ist GRPO aber erst sinnvoll, wenn ein Basismodell, ein Reward-Signal und Evaluationsaufgaben existieren. Sofortiger Fokus: Pretraining plus kleine Instruktionsdaten.

### 9. Professionelle Softwarestruktur ist Pflicht

Python Packaging empfiehlt `pyproject.toml` als zentrale Projektkonfiguration (`se11`, `se12`, `se13`). pytest, Ruff, mypy/pyright, pre-commit und GitHub Actions liefern die Mindestbasis fuer professionelles Arbeiten (`se16`, `se17`, `se19`, `se21`, `se22`, `se23`, `se28`, `se29`). Der Neustart bekommt deshalb Paketstruktur, Tests, Linting, Typisierung und klare CLI-Kommandos.

### 10. Git soll Code tracken, nicht riesige Daten/Checkpoints

Git ist fuer Quellcode, Konfiguration und kleine Dokumente ideal (`se26`, `se27`). Die Wikipedia-Dateien und `.pth`-Gewichte gehoeren nicht ins normale Git-Tracking. Der neue Stand braucht `.gitignore`, optional DVC/MLflow fuer Daten- und Experimenttracking (`se30`, `se46`, `se47`).

## Architekturentscheidung fuer den Neustart

Wir starten mit einem lokalen Paket `aion`:

- `aion.model`: Decoder-only Transformer mit Token-Embedding, Positions-Embedding, LayerNorm, causal self-attention, MLP, Dropout.
- `aion.data`: Textdateien und optionale Hugging-Face-Datasets als Stream, Tokenisierung, Blockbildung.
- `aion.train`: CPU/GPU Training, AMP, Checkpoints, Resume, Loss-Logging.
- `aion.generate`: Prompting mit Sampling, Kontextfenster, Device-Auswahl.
- `aion.gui`: PySide6-GUI als Steuerzentrale mit Worker-Prozess, GPU-Status und Log-Ansicht.
- `aion.config`: dataclass/Pydantic-nahe Konfigurationen.
- `tests`: schnelle Unit-Tests fuer Tokenisierung, Modellformen, Sampling und Checkpointing.

## Sofortige Umsetzung nach der Recherche

1. Altes `AI` bleibt gesichert; neuer Code entsteht sauber in `AI/aion` oder einem frischen Projektordner unter `AI`.
2. Git wird initialisiert, aber grosse Daten/Modelle werden ignoriert.
3. `pyproject.toml` wird die zentrale Konfiguration.
4. Training bekommt ein Mini-Dataset fuer schnelle Tests und kann spaeter Wikipedia streamen.
5. GUI startet keine schweren Berechnungen im UI-Thread, sondern steuert Training/Prompting als Hintergrundjob.
