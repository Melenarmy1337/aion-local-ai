# Training steuern und Ressourcen begrenzen

Training kann jetzt pausieren, fortgesetzt und sauber beendet werden. In der GUI
speichert jedes Modell in seinem eigenen Ordner unter `models/<id>/`. Bei
`Pause speichern`, Stop und `Ctrl+C` wird `latest.pt` gespeichert, damit du
nach einem PC-Neustart weitertrainieren kannst. Wenn eine Validierungsdatei
aktiv ist, schreibt Aion bei verbessertem Eval-Loss zusaetzlich `best.pt`;
dieser Checkpoint ist fuer Modellvergleich oder Prompting gedacht, waehrend
`latest.pt` der robuste Fortsetzungsstand bleibt. Beim Weitertrainieren bleibt
ein vorhandener besserer `best.pt` erhalten, bis ein neuer Eval-Loss wirklich
kleiner ist.

## Start

```powershell
cd AI
.\aion.bat train --device auto --data data/sample.txt --steps 1000
```

`auto` versucht zuerst CUDA/ROCm-HIP, dann Intel/oneAPI XPU, sonst CPU.
Konkrete Devices koennen als `cuda:0`, `cuda:1`, `xpu:0` usw. gewaehlt
werden. In der GUI passiert das ueber Checkboxen: CPU, konkrete CUDA/ROCm-
Devices und konkrete Intel-XPU-Devices. Accelerator plus CPU wird zu
`cuda:0+cpu` oder `xpu:0+cpu` und aktiviert CPU/RAM-Offload. Ein Checkpoint
kann spaeter auf anderer Hardware fortgesetzt werden, weil er beim Laden auf
das neu gewaehlte Device gemappt wird.

## Pause, Resume, Stop

```powershell
aion control status
aion control pause
aion control resume
aion control stop
aion control clear-stop
```

Nach Stop oder Neustart:

```powershell
aion train --resume checkpoints/latest.pt --device auto --steps 20000
```

In der GUI nutzt du stattdessen das Feld `Modell` im Tab `Training`.
`Training starten` setzt Checkpoint- und Control-Ordner automatisch auf dieses
Modell und addiert die eingetragenen `Steps` auf den letzten gespeicherten Step.
Der Tab `Modelle` ist fuer Anlegen, Umbenennen, Archivieren und Details.

## Nur CPU

```powershell
aion train --device cpu --cpu-threads 6 --ram-limit-gb 12 --steps 5000
```

`--cpu-threads` begrenzt PyTorch-CPU-Threads. `--ram-limit-gb` ist ein weiches Limit: Wenn der Prozess darueber liegt, speichert Aion und beendet sich sauber.

## NVIDIA RTX / CUDA

```powershell
aion train --device cuda --vram-fraction 0.70 --cpu-threads 8 --steps 10000
aion train --device cuda:0 --vram-fraction 0.70 --cpu-threads 8 --steps 10000
```

`--vram-fraction` begrenzt den CUDA-Speicheranteil des Prozesses. Das ist ein VRAM-Limit, kein harter Leistungs-Prozentregler. Bei CPU und Intel XPU wird der Wert validiert und transparent geloggt, aber PyTorch bietet dort aktuell kein gleichwertiges hartes per-process VRAM-Limit.

Bei CUDA zeigt das Trainingslog zusaetzlich PyTorch-Allocator-Werte:
`cuda_mem alloc=... reserved=... peak_alloc=... peak_reserved=...`.
`alloc` ist aktive Tensorbelegung, `reserved` ist Speicher im
CUDA-Caching-Allocator. Dieser Unterschied ist normal und erklaert, warum
`nvidia-smi` mehr belegten Speicher zeigen kann als aktive Tensoren brauchen.

## RAM/VRAM sparen

```powershell
aion train --device cuda --batch-size 1 --gradient-accumulation-steps 8 --gradient-checkpointing --vram-fraction 0.70
aion train --device auto --amp-dtype auto --batch-size 1 --gradient-accumulation-steps 8
```

`--gradient-checkpointing` speichert im Transformer weniger Aktivierungen und berechnet sie beim Rueckwaerts-Pass erneut. Das spart VRAM/RAM, kostet aber Rechenzeit.

`--gradient-accumulation-steps` sammelt Gradienten ueber mehrere kleine Micro-Steps. Dadurch kann die Micro-Batch klein bleiben, waehrend der Optimizer erst nach mehreren Micro-Steps aktualisiert wird.

`--amp-dtype auto|float16|bfloat16` aktiviert PyTorch Automatic Mixed Precision
auf CUDA/XPU. Aion nutzt Autocast nur fuer den Forward-Pass und GradScaler bei
Float16. Vor Gradient Clipping werden Gradienten erst direkt vor dem
Optimizer-Step entskaliert, damit Gradient Accumulation mathematisch sauber
bleibt. `--no-amp` schaltet AMP fuer Fehlersuche oder instabile Laeufe ab.

`--compile-model` nutzt optional `torch.compile`. Das ist nur fuer stabile
dense CPU/CUDA-Laeufe freigegeben. Bei Sparse MoE, Intel XPU oder `+cpu`-Offload
deaktiviert Aion es automatisch und loggt den Grund, weil dynamisches
Expert-Routing und mehrere Devices viele Graph-Breaks oder Recompiles erzeugen
koennen. Der erste Step kann mit Compile deutlich laenger dauern, weil PyTorch
zuerst kompiliert.

Fuer Intel XPU und CPU begrenzen Batch Size, Kontextlaenge, Gradient Accumulation,
`--ram-limit-gb`, `--step-sleep-seconds` und `--max-steps-per-minute` den
Ressourcenverbrauch. `--gradient-accumulation-warmup-steps` kann grosse
effektive Batches sanft anlaufen lassen, ohne die echte Micro-Batch-Groesse
und damit den RAM-/VRAM-Bedarf sprunghaft zu erhoehen.

## Normale Durchsatzmessung

Jede Trainings-Logzeile enthaelt `step_ms` und `tok_s`. `step_ms` misst die
Dauer des eigentlichen Trainingssteps bis nach Backward/Optimizer-Step, aber
ohne anschliessende Evaluation oder Checkpoint-Speicherung. `tok_s` ist die
Micro-Step-Tokenzahl pro Sekunde. Die gleichen Rohwerte stehen als
`train_step_seconds` und `train_tokens_per_second` in `trainer_metrics.jsonl`,
damit CPU/XPU/CUDA-Laeufe, Ressourcenlimits und Batch-/Kontextwerte ohne
dauerhaften Profiler vergleichbar bleiben.

## Profiler fuer Bottlenecks

```powershell
aion train --device auto --data data/sample.txt --steps 100 --profile-warmup-steps 2 --profile-steps 5 --profile-output-dir models/test/profiles
```

Der Profiler ist standardmaessig aus. `--profile-steps` misst nur ein kurzes
Fenster nach `--profile-warmup-steps`, damit Start-Overhead die Messung nicht
dominiert. Aion markiert Batch-Laden, Device-Transfer, Forward, Backward,
Optimizer-Step, Eval und Checkpointing mit `record_function(...)`. Danach
entstehen eine Texttabelle, sortiert nach `self_cpu_time_total`, und ein
Chrome-Trace JSON. `--no-profile-memory` schaltet Speicherprofiling aus,
`--profile-with-stack` fuegt Datei-/Zeileninformationen hinzu, kostet aber
deutlich mehr. In der GUI liegt die Ausgabe automatisch unter
`models/<modell>/profiles`.

## CPU und GPU gemeinsam nutzen

```powershell
aion train --device auto+cpu --cpu-offload-layers 1 --steps 5000
aion generate --checkpoint checkpoints/latest.pt --prompt "Hallo" --device auto+cpu --cpu-offload-layers 1
```

Die `+cpu`-Modi nutzen das gewaehlte GPU-/Accelerator-Geraet als Hauptgeraet
und legen Embeddings, Output-Head und die letzten `--cpu-offload-layers`
Transformer-Layer auf die CPU. Das spart VRAM und nutzt CPU+GPU im selben
Training/Prompting-Lauf, ist aber langsamer als ein reiner GPU-Lauf. Wenn kein
Accelerator verfuegbar ist, faellt `auto+cpu` sauber auf CPU zurueck.

## Sparse MoE einstellen

```powershell
aion train --device auto --num-experts 8 --experts-per-token 2 --num-shared-experts 1 --moe-layer-frequency 1
aion train --device auto --dense
```

Bei MoE waehlt der Router pro Token nur `--experts-per-token` Experten aus. Damit lassen sich mehr Parameter bereitstellen, ohne dass jedes Token jeden Experten ausfuehrt.
`--num-shared-experts` aktiviert zusaetzlich gemeinsame Experten fuer jedes Token. Das folgt DeepSeekMoE, kostet aber bewusst mehr Rechenzeit.

## Intel Arc / XPU

```powershell
aion train --device xpu --steps 5000
aion train --device xpu:0 --steps 5000
```

Das funktioniert nur mit einem XPU-faehigen PyTorch-Stack. Lokal ist dieser Pfad in der lokalen Runtime verifiziert:

```powershell
.\aion.bat train --data data/sample.txt --device xpu --steps 2 --batch-size 1 --context-length 32 --num-experts 2 --experts-per-token 1
```

Der alte `+cpu`-Build konnte Intel Arc nicht fuer Training verwenden; die lokale Runtime nutzt dafuer einen `torch ... +xpu`-Build.

## AMD Radeon / ROCm-HIP

AMD ROCm/HIP erscheint in PyTorch ueber die CUDA-kompatible API. Wenn ein
passender ROCm/HIP-Build aktiv ist, sieht Aion `torch.version.hip` und Devices
wie `cuda:0`. In der GUI werden diese dann als `AMD ROCm/HIP` beschriftet.
Wenn Windows nur `AMD Radeon(TM) Graphics` meldet, PyTorch aber
`torch.cuda.is_available() == False` zeigt, ist die AMD-GPU fuer Aion noch
nicht nutzbar. Details und Quellen stehen in `AMD_ROCM_GPU.md`.

## Auslastung drosseln

PyTorch bietet keine harte GPU-Auslastungsbegrenzung wie "maximal 60 Prozent GPU". Aion kann aber die durchschnittliche Last senken:

```powershell
aion train --device cuda --max-steps-per-minute 120
aion train --device cuda --step-sleep-seconds 0.25
```

## Hinweis zu Parallelismus

Die Hybrid-Modi sind CPU-Offload, kein vollstaendiger Tensor-Parallelismus.
Sie sind fuer knappen VRAM/RAM sinnvoll. Maximale Geschwindigkeit bekommst du
meist mit einem reinen Accelerator-Modus wie `cuda` oder `xpu`.

Wenn in der GUI mehrere Accelerator angekreuzt werden, loggt Aion das als
Hinweis und nutzt im aktuellen Single-Process-Pfad den ersten Accelerator plus
optionalem CPU-Offload. Echtes CUDA+XPU- oder mehrere-GPU-Training bleibt ein
spaeterer Distributed-/Modellparallelismus-Schritt.
