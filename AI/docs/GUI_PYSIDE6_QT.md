# GUI mit PySide6 / Qt

Die GUI wurde von Dear PyGui auf PySide6/Qt umgestellt.

## Start

```powershell
cd AI
.\python.bat start_gui.py
```

Alternativ:

```powershell
.\aion.bat gui
```

Ohne VS/Terminal: `Start_KI_GUI.bat` im Projektordner doppelklicken.
Die Batchdatei bevorzugt `AI\.runtime\python\current\python.exe`. Wenn diese
lokale Runtime fehlt, startet sie `scripts\install_local_python314.ps1` und
richtet Python 3.14 plus Pakete im KI-Ordner ein.

Unter Linux/macOS:

```bash
cd /pfad/zum/Projektordner
./Start_KI_GUI.sh
```

## Aufbau

- `Quellen`: Dateien/Ordner inklusive PDFs auswaehlen, mehr als 100 Hugging-Face-Presets exportieren, Streaming-Samples mit Skip/Shuffle-Buffer vorbereiten, Webquellen herunterladen, bereinigten Trainingskorpus erstellen und den Aion-Standard-ByteLevel-BPE-Tokenizer aus einer vorbereiteten Trainingsdatei trainieren.
- `Modelle`: Modelle anlegen, umbenennen, archivieren und Metadaten sehen.
- `Training`: Modell per Dropdown waehlen, Trainings- und optionale Validierungsdatei auswaehlen, bei Bedarf einen abweichenden Tokenizer-JSON-Pfad setzen, erkannte Hardware per Checkbox ankreuzen, optionales Resume aus dem Modell-Checkpoint, Steps, Daten-Ausschnitt, Eval-Intervall, kurzen PyTorch-Profiler, Batch, Kontext, RAM/VRAM/CPU-Limits, DataLoader-Worker, Daten-Seed, CUDA-Pinned-Memory, AMP Mixed Precision, Gradient Accumulation mit optionaler Warmup-Rampe, MoE-Experten, Shared Experts, Expert-Hidden-Groessen, Router-Z-Loss, Multi-Token Prediction und aktive Experten pro Token setzen. Activation Checkpointing bleibt fuer dense Modelle verfuegbar; bei Sparse MoE wird es automatisch deaktiviert, damit dynamisches Expert-Routing nicht beim Recompute bricht.
- `Benutzung`: Modell per Dropdown waehlen, automatisch dessen neuesten Checkpoint nutzen, erkannte Hardware per Checkbox ankreuzen, Kontextdateien fuer Grounding waehlen, striktes `Ich weiss es nicht.` aktivieren, Temperatur/Top-p, Decoding-Strategie, Beam-Anzahl setzen und optional den Reasoning-Modus nutzen.
- `Status & Logs`: Hardwarestatus, PyQtGraph-Trainingsmetriken und laufende Prozessausgaben.

Alle wichtigen Labels, Eingabefelder, Checkboxen, Auswahlfelder und Buttons
haben Tooltips. Wenn man mit der Maus darueber faehrt, erklaert die GUI, was
der Punkt bedeutet, wann man ihn nutzt und welche Wirkung die Einstellung hat.
`Striktes Grounding` ist standardmaessig ausgeschaltet, damit normales Prompting
ohne Kontextdatei nicht automatisch `Ich weiss es nicht.` ausgibt. Wenn es
aktiviert ist und keine Kontextdatei gewaehlt wurde, meldet die GUI das vor dem
Prompting ausdruecklich.

Wenn ein Modell noch keinen `models/<id>/checkpoints/latest.pt` hat, meldet die GUI direkt, dass zuerst dieses Modell trainiert werden muss.

Beim Schliessen der GUI werden laufende Aufgaben kontrolliert beendet. Ein Training bekommt ein Stop-Signal ueber den Control-Ordner des aktiven Modells, damit dessen `latest.pt` noch geschrieben werden kann. Falls ein Prozess haengt, beendet die GUI ihn nach einer Wartezeit.

Training, Prompting, Downloads und Quellenaufbereitung starten ueber dieselbe lokale Python-3.14-Runtime im Projektordner. GUI-Unterprozesse bekommen UTF-8-Ausgabe und setzen `AI/src` im `PYTHONPATH`, damit `python -m aion.cli ...` auch nach Kopieren auf einen anderen Windows-Benutzer funktioniert. Sobald PyTorch echte Devices sieht, erscheinen sie als Checkboxen: CPU, konkrete CUDA/ROCm-Devices wie `cuda:0` und konkrete Intel-XPU-Devices wie `xpu:0`. Ein einzelner Accelerator startet nur auf diesem Device; Accelerator plus CPU startet als `cuda:0+cpu` oder `xpu:0+cpu` und aktiviert CPU-Offload fuer Embeddings, Output-Head und die letzten eingestellten CPU-Offload-Layer. Mehrere Accelerator gleichzeitig werden aktuell als Auswahl sichtbar gelassen, aber der Single-Process-Trainingspfad nutzt nur den ersten Accelerator plus optional CPU-Offload und loggt einen Hinweis. Fuer Neustarts wird im Tab `Training` oder `Benutzung` das richtige Modell ausgewaehlt; die GUI setzt dann automatisch `models/<id>/checkpoints/latest.pt`. `Daten Start-Zeichen` und `Daten Max-Zeichen` trainieren nur einen Ausschnitt einer grossen Korpusdatei. `Daten Stride (0 = Kontext)` steuert den Token-Abstand zwischen Trainingsfenstern: `1` nutzt jedes Sliding-Window, `0` nutzt HF-artige volle Kontext-Chunks mit weniger Ueberlappung. `DataLoader Workers` steuert zusaetzliche Ladeprozesse, `Daten Seed` macht die Batch-Reihenfolge reproduzierbar, und `CUDA Pinned Memory` beschleunigt nur CUDA-Transfers; CPU/XPU bleiben dabei bewusst ohne Pinning. `Validierungsdatei`, `Eval alle n Steps` und `Eval Batches` berechnen optional getrennte `eval_loss`- und `eval_ppl`-Werte mit `model.eval()` und `torch.no_grad()`, ohne Optimizer-Updates auf dieser Datei. Der Abschnitt `Profiler` misst optional nur wenige Trainingssteps und schreibt Texttabelle plus Chrome-Trace nach `models/<id>/profiles`; 0 Steps laesst ihn komplett aus. Jeder Trainingslauf schreibt im Modell-Checkpointordner zusaetzlich `trainer_metrics.jsonl`, `train_results.json` und `all_results.json`, damit Loss, LR, Runtime, RAM und Eval-Metriken spaeter auch ausserhalb des Logfensters nachvollziehbar sind. Der Status-Tab liest `trainer_metrics.jsonl` mit PyQtGraph als interaktiven Plot: Loss, Eval-Loss, Tokens/s, RAM und MoE-Auslastung werden als normalisierte Kurven mit Legende gezeichnet, alle zwei Sekunden waehrend Training aktualisiert und koennen als PNG oder SVG exportiert werden. Die Zahlenbox unter dem Plot zeigt die echten Start- und Aktuellwerte. `AMP Mixed Precision` und `AMP dtype` steuern Autocast/GradScaler fuer CUDA/XPU. Die GUI bietet Pause speichern, Fortsetzen, Stop/Abbrechen, Status und Stop-Flag-Loeschen direkt im Training-Tab. Bei CUDA/ROCm erscheinen im Logfenster zusaetzlich PyTorch-Speicherwerte wie `cuda_mem alloc`, `reserved` und Peaks; der Status-Tab zeigt dieselbe Runtime-Pruefung wie `aion doctor`.

Ein Checkpoint ist nicht an das zuletzt benutzte Device gebunden. Du kannst also
auf `xpu:0` anfangen, pausieren, die GUI oder den PC neu starten und danach im
Training-Tab CPU ankreuzen, um dasselbe Modell auf CPU fortzusetzen. Umgekehrt
geht auch CPU -> XPU/CUDA, sofern die aktuelle Python-Runtime dieses Device
wirklich meldet.

Im Tab `Benutzung` kann `Inference Backend` zwischen `PyTorch` und `OpenVINO`
wechseln. PyTorch nutzt die Checkbox-Hardware direkt. OpenVINO exportiert den
Checkpoint bei Bedarf als OpenVINO IR und nutzt `OpenVINO Device` (`AUTO`,
`CPU`, `GPU`, `NPU`) fuer Inference. NPU wird nur genutzt, wenn OpenVINO sie
meldet und das exportierte Modell kompilieren kann; dynamische Sparse-MoE-
Checkpoints brauchen dafuer noch einen statischeren Exportpfad. Training selbst
bleibt PyTorch; OpenVINO Training-time-Optimierung laeuft spaeter ueber
NNCF/QAT und ist in `OPENVINO_INFERENCE_TRAINING.md` beschrieben.
`Decoding Strategie` waehlt im Benutzung-Tab die Token-Auswahl: `auto`,
`greedy`, `sample` oder `beam`. `auto` nimmt Beam Search, wenn `Num Beams`
groesser 1 ist, Greedy bei Temperatur 0 und sonst Sampling. `Num Beams`
bestimmt, wie viele Kandidatensequenzen Beam Search parallel verfolgt; fuer
normales Sampling oder Greedy bleibt der Wert 1.

Die NPU ist im Benutzung-Tab auch direkt als Checkbox sichtbar, wenn OpenVINO
eine NPU meldet. Beim Ankreuzen stellt die GUI automatisch auf OpenVINO/NPU um.
Im Training-Tab bleibt NPU absichtlich kein PyTorch-Trainingsdevice; dort sind
CPU, CUDA/ROCm und Intel XPU relevant.

Im Quellen-Tab schreibt der Hugging-Face-Download Streaming-Datasets direkt in
die Output-Datei. `Data Files` erlaubt lokale oder entfernte Datei-/Glob-Angaben
fuer Loader wie `json`, inklusive Split-Mapping wie
`train=train.jsonl;validation=valid.jsonl`. `Data Dir` begrenzt grosse
Dataset-Repositories auf einen Unterordner, `Revision` pinnt Branch/Tag/Commit,
und `JSON Field` liest verschachtelte JSON-Beispiele aus einem Top-Level-Feld.
`Start-Zeilen ueberspringen`, `Shuffle Buffer` und `Shuffle Seed` entsprechen
den HF-Streaming-Ideen `skip`, begrenztem Buffer-Shuffle und reproduzierbarer
Auswahl. Das ist fuer riesige Korpora wie FineWeb oder lokale JSONL-Sammlungen
wichtig, weil keine komplette lokale Materialisierung noetig ist.
Der Tokenizer-Abschnitt im Quellen-Tab trainiert aus der markierten
Trainingsdatei den Aion-Standard-ByteLevel-BPE-Tokenizer. `Vokabular-Groesse`
bestimmt die maximale Anzahl Tokens, `Mindestfrequenz` filtert seltene
Subword-Kandidaten und `Max. Tokenlaenge` verhindert, dass lange
Wiederholungsmuster das Vokabular verschmutzen. `Alphabet Limit (0 = voll)`
bleibt normalerweise 0; gesetzte Werte unter 256 werden blockiert, damit das
ByteLevel-Alphabet nicht kaputt begrenzt wird. `Fortschritt anzeigen` steuert
die HF-Tokenizer-Ausgabe im Log. Der Output ist standardmaessig
`tokenizers/aion_bpe.json`. Neues Training nutzt diese Datei automatisch, wenn
im Training-Tab kein anderer Tokenizer-Pfad gesetzt ist. Beim Training kopiert
Aion den Tokenizer in den Modell-Checkpointordner und nutzt ihn spaeter
automatisch fuer Resume, Prompting und OpenVINO-Export. Checkpoints ohne
Standard-Tokenizer-Sidecar werden nicht mehr automatisch fortgesetzt.

Damit die Oberflaeche bei langen Laeufen fluessiger bleibt, pausiert die
automatische Hardwarediagnose, waehrend Training, Downloads oder
Quellenaufbereitung laufen. Logs springen nicht mehr automatisch in den
Status-Tab und werden begrenzt, damit sehr lange Ausgaben die GUI nicht immer
schwerer machen.

## Warum QProcess

Training und Quellenaufbereitung laufen als eigene Prozesse. Dadurch bleibt die Qt-Oberflaeche bedienbar, und die Logs werden live in die GUI geleitet.

## Wichtige Dateien

- `src/aion/gui.py`: PySide6/Qt-Hauptfenster.
- `src/aion/training_plots.py`: plotbereite Trainingsmetriken fuer PyQtGraph.
- `src/aion/model_registry.py`: Modellverwaltung und Metadaten.
- `start_gui.py`: direkte Startdatei.
- `python.bat` und `aion.bat`: Windows-Starter ueber die lokale Runtime.
- `..\Start_KI_GUI.bat`: Windows-Doppelklickstart.
- `..\Start_KI_GUI.sh`: Linux/macOS-Startskript.
- `src/aion/sources.py`: Quellenbereinigung fuer Training.
