# Befehle fuer die Zukunft

## Projekt aktivieren

```powershell
cd AI
.\python.bat --version
.\aion.bat doctor
```

## Installation

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\install_local_python314.ps1 -PythonVersion 3.14.5 -TorchBackend cuda13
```

Die lokale Runtime liegt danach unter `AI\.runtime\python\current\python.exe`.
Sie wird nicht in Git getrackt und braucht keinen globalen Python-Pfad.
Updates laufen z.B. so:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\update_local_python_runtime.ps1 -PythonVersion 3.14.6 -TorchBackend cuda13
```

## Python 3.14 und RTX 5070 / CUDA 13 per pip

```powershell
cd AI
powershell -ExecutionPolicy Bypass -File .\scripts\setup_python314_cuda13.ps1
```

## Hardware pruefen

```powershell
.\python.bat --version
.\aion.bat doctor
nvidia-smi
.\python.bat -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available())"
```

`aion doctor` fuehrt zusaetzlich eine echte PyTorch Runtime Probe aus:
Python-Version im PyTorch-Bereich 3.10-3.14, `torch.rand(5, 3)` auf dem
ausgewaehlten Backend, CUDA/XPU/HIP-Erreichbarkeit und ein passender pip-Hinweis
fuer CPU, CUDA 13 (`cu130`), XPU oder ROCm/HIP. Der Doctor zeigt ausserdem, ob gerade
eine Torchrun/DDP-Umgebung mit `RANK`, `LOCAL_RANK` und `WORLD_SIZE` aktiv ist.
Er nennt auch die DDP-Datenregel: spaeter muss `DistributedSampler` verhindern,
dass mehrere Ranks dieselben Batches trainieren.

Alle Befehle laufen ueber die lokale Runtime unter
`AI\.runtime\python\current\python.exe`. Separate venv-Reparaturpfade werden
nicht mehr genutzt.

## HF Accelerate pruefen

```powershell
.\python.bat -m pip install accelerate
.\python.bat -c "from accelerate.utils import write_basic_config; write_basic_config(mixed_precision='fp16')"
accelerate env
.\aion.bat doctor
```

`aion doctor` zeigt, ob Accelerate installiert ist, welche Version gefunden
wurde, wo die Default-Config liegt und welche wichtigen Config-Werte gesetzt
sind, zum Beispiel `distributed_type`, `mixed_precision`, `gpu_ids` und
`use_cpu`. Accelerate ist aktuell eine Readiness-/Diagnoseintegration: Aion
startet Training weiterhin bewusst im Single-Process-Pfad, bis Checkpoints,
Daten-Sampler, Modellverwaltung, Pause/Stop und GUI rank-sicher fuer echtes
Distributed Training umgesetzt sind.

## Intel iGPU / XPU

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\update_local_python_runtime.ps1 -TorchBackend xpu
.\aion.bat doctor
.\aion.bat train --data data/sample.txt --device xpu --steps 2 --batch-size 1 --context-length 32 --num-experts 2 --experts-per-token 1
```

Die PySide6-GUI, Training, Prompting und Quellenaufbereitung laufen damit wieder
ueber dieselbe lokale Python-3.14-Runtime. `auto` erkennt CUDA, XPU oder CPU in
dieser Reihenfolge, je nachdem welcher PyTorch-Build aktiv ist.
Eine separate venv wird fuer den Intel-GPU-Pfad nicht genutzt.

## Hydra-artige ModelConfig zusammensetzen

```powershell
.\aion.bat compose-model-config --override model.embed_dim=384 --override model.num_heads=6
.\aion.bat compose-model-config --config configs/model.yaml --override model.experts_per_token=2
.\aion.bat compose-model-config --override model.embed_dim=256,384 --override model.num_heads=8 --multirun
```

Der Befehl erzeugt noch keinen Trainingslauf. Er baut eine validierte
`ModelConfig` aus einer OmegaConf-YAML-Datei und Hydra-artigen
`key=value`-Overrides und gibt sie als JSON aus. Die YAML-Datei kann einen
`model:`-Abschnitt enthalten oder direkt `ModelConfig`-Felder setzen. OmegaConf
merged Datei und Overrides, loest Interpolationen auf und bricht bei
Pflichtwerten wie `???` ab. Danach validiert Aion strikt mit Pydantic. Mit
`--multirun` werden einfache Komma-Sweeps zu mehreren Konfigurationen
expandiert. Unbekannte Felder oder ungueltige MoE-/RoPE-/LoRA-Kombinationen
brechen vor dem Training mit einer klaren Fehlermeldung ab.

## Training

```powershell
aion train --device auto --data data/sample.txt --steps 1000
aion train --device cpu --cpu-threads 6 --ram-limit-gb 12 --steps 5000
aion train --device cuda:0 --vram-fraction 0.75 --steps 10000
aion train --device xpu:0 --steps 10000
aion train --device auto --amp-dtype auto --steps 10000
aion train --device auto --no-amp --steps 1000
aion train --device cuda:0 --optimizer adamw8bit --steps 10000
aion train --device cuda:0+cpu --cpu-offload-layers 1 --steps 10000
aion train --device cuda:0 --dense --compile-model --steps 10000
aion train --device auto --data data/train.txt --eval-data data/validation.txt --eval-every 100 --eval-batches 4 --steps 5000
aion train --device auto --data data/research_corpus.txt --context-length 128 --data-stride 0 --steps 1000
aion train --device auto --data data/research_corpus.txt --position-encoding rope --rope-theta 10000 --steps 1000
aion train --device auto --data data/research_corpus.txt --feed-forward-variant swiglu --steps 1000
aion train --device cuda:0 --data data/research_corpus.txt --data-seed 2026 --num-workers 2 --pin-memory --steps 1000
```

`auto+cpu`, `cuda:0+cpu`, `cuda+cpu`, `xpu:0+cpu` und `xpu+cpu` aktivieren Hybrid-Offload:
das Hauptmodell laeuft auf dem Accelerator, waehrend Embeddings, Output-Head
und die letzten `--cpu-offload-layers` Transformer-Layer auf CPU liegen.
Die Varianten ohne Index (`cuda`, `xpu`, `cuda+cpu`, `xpu+cpu`) bleiben als
Kompatibilitaetsform fuer das erste passende Device erhalten. In der GUI werden
echte Devices bevorzugt konkret angezeigt, zum Beispiel `NVIDIA GeForce ... (cuda:0)`
oder `Intel Arc ... (xpu:0)`.

Beim Trainingsstart zeigt Aion den Attention-Pfad an:

```text
Attention: contract=ok torch_sdpa=ja causal=ja modules=6 heads=8 head_dim=32 context=256 pos=rope rope_theta=10000 learned_pos_table=nein qkv_fused=ja qkv_ratio=3 score_scale=1/sqrt(32) softmax=ja value_sum=ja causal_mask_buffers=0 dropout=0.1 flash_backend=PyTorch_runtime_dispatch work_partitioning=backend
```

Direkt vor der Attention-Zeile zeigt Aion den Feed-Forward-Pfad:

```text
FeedForward: contract=ok modules=12 variant=swiglu gated=12 gelu_legacy=0 hidden=682 gate=silu gated_hidden_scale=0.666667
```

`swiglu`, `geglu`, `glu` und `bilinear` sind GLU-artige gated Varianten mit
zwei Eingangsprojektionen. Aion skaliert deren Hidden-Groesse auf 2/3 des
eingestellten Multiplikators, damit das Parameterbudget nah am klassischen
GELU-FFN bleibt. `gelu` ist der alte `Linear -> GELU -> Linear`-Pfad und wird
automatisch fuer alte Checkpoints ohne gespeichertes `feed_forward_variant`
gesetzt.

`torch_sdpa=ja` bedeutet: Aion nutzt PyTorchs native
`scaled_dot_product_attention` mit `is_causal=True` und ohne persistenten
quadratischen Masken-Buffer. Der konkrete Kernel wird von PyTorch je nach
Hardware, dtype und Build zur Laufzeit gewaehlt; die Zeile behauptet deshalb
nicht pauschal, dass jeder Lauf garantiert den FlashAttention-Kernel nimmt.
`heads`, `head_dim`, `context` und `qkv_fused` machen die
FlashAttention-2-relevante Attention-Geometrie sichtbar; die konkrete
Work-Partitionierung bleibt Aufgabe des Backend-Kernels. `qkv_ratio=3`,
`score_scale=1/sqrt(...)`, `softmax=ja` und `value_sum=ja` machen den
klassischen Scaled-Dot-Product-Attention-Vertrag sichtbar: Query, Key und Value,
skalierte Query-Key-Scores, Softmax-Normierung und gewichtete Value-Summe.
`pos=rope` bedeutet, dass neue Modelle Rotary Position Embedding nutzen: Query
und Key werden vor der Attention rotiert, statt eine gelernte Positions-Tabelle
zu addieren.
`learned` bleibt als explizite Option fuer Checkpoints oder Vergleichslaeufe
verfuegbar.

## LoRA Adapter-Finetuning

```powershell
aion train --resume models\base\checkpoints\latest.pt --checkpoint-dir models\lora-test\checkpoints --data data/research_corpus.txt --device auto --steps 2000 --lora-rank 8 --lora-alpha 16 --lora-target-modules attn.qkv,attn.proj
aion train --resume models\base\checkpoints\latest.pt --checkpoint-dir models\lora-small\checkpoints --data data/facts.txt --device xpu:0 --batch-size 4 --gradient-accumulation-steps 4 --lora-rank 4 --lora-dropout 0.05
```

`--lora-rank 0` ist aus und trainiert wie bisher alle Modellparameter. Rank > 0
friert die Basisgewichte ein und trainiert nur Low-Rank-Adapter in den
Zielmodulen. Der Standard `attn.qkv,attn.proj` passt zur HF-PEFT-LoRA-Quelle:
kleine Adapter in Attention-Projektionen sparen RAM/VRAM und eignen sich gut,
wenn ein vorhandener Checkpoint mit neuen Daten angepasst werden soll.
`--lora-alpha` skaliert den Adapter, `--lora-dropout` regularisiert ihn und
`--lora-no-rslora` schaltet von rank-stabilisierter Skalierung auf klassische
LoRA-Skalierung zurueck. Bei Resume eines alten Voll-Checkpoints fuegt Aion die
Adapter nach dem Laden hinzu und initialisiert den Optimizer neu, falls der alte
Optimizer-State nicht zu den neuen trainierbaren Parametern passt.
Fuer Inferenz und OpenVINO-Export faltet Aion geladene LoRA-Adapter automatisch
in die gefrorenen Basisgewichte (`base.weight += B @ A * scaling`). Dadurch
laeuft beim Prompting nicht zusaetzlich der Adapter-Matrixpfad pro Token; im
Training bleiben die Adapter natuerlich getrennt und trainierbar.

## GRPO Reward-Reports

```powershell
aion score-grpo-rewards --input data/grpo_candidates.jsonl --output data/grpo_reward_report.json --reward think-answer-format --reward boxed-answer --reward-weights 1,2 --num-generations 4
```

Die JSONL-Datei enthaelt pro Zeile mindestens `prompt` und `completion`.
Optional koennen `ground_truth` und `completion_ids` gesetzt werden. `prompt`
und `completion` duerfen einfacher Text oder Chat-Message-Listen mit
`content`-Feldern sein. Das Kommando trainiert noch nicht per GRPO; es bereitet
die Quelle `HF TRL GRPO Trainer` praktisch vor: mehrere Completions pro Prompt
werden ueber `--num-generations` gruppiert, Rewards koennen gewichtet werden,
und der Report zeigt gruppenrelative Advantages sowie Reward-Metriken.
Verfuegbare Rewards sind `length-chars`, `length-tokens`,
`think-answer-format` und `boxed-answer`.

## MoE Training

```powershell
aion train --device auto --data data/sample.txt --steps 1000 --num-experts 4 --experts-per-token 2
aion train --device cuda --data data/research_corpus.txt --steps 10000 --num-experts 8 --experts-per-token 2 --num-shared-experts 1 --routed-expert-hidden-multiplier 1.0 --shared-expert-hidden-multiplier 4.0 --moe-layer-frequency 1
aion train --device cuda --data data/research_corpus.txt --steps 10000 --batch-size 1 --gradient-accumulation-steps 8 --gradient-checkpointing --vram-fraction 0.70
aion train --device cpu --data data/sample.txt --steps 1000 --num-experts 4 --experts-per-token 2 --mtp-depth 3 --mtp-loss-weight 0.2
aion train --device cpu --data data/sample.txt --steps 1000 --num-experts 4 --experts-per-token 2 --moe-router-z-loss-weight 0.001
aion train --device cuda --data data/research_corpus.txt --steps 10000 --learning-rate 0.0003 --lr-warmup-steps 500 --min-learning-rate 0.00003
aion train --device cuda --data data/research_corpus.txt --steps 100000 --learning-rate 1.0 --lr-schedule transformer --lr-warmup-steps 4000
aion train --device cpu --data data/sample.txt --steps 1000 --dense
```

`--experts-per-token` bestimmt, wie viele Experten pro Token aktiv sind. Alle anderen Experten bleiben fuer dieses Token inaktiv.
`--num-shared-experts` sind gemeinsame Experten, die jedes Token sehen und allgemeines Wissen aufnehmen sollen.
`--routed-expert-hidden-multiplier` macht routed Experts kleiner oder groesser; fuer DeepSeekMoE-artige feine Segmentierung ist `1.0` ein guter Start.
`--mtp-depth` und `--mtp-loss-weight` aktivieren eine kleine DeepSeek-V3-inspirierte Multi-Token-Prediction-Annaeherung.
Beim Trainingsstart zeigt Aion `params_total`, `params_active_token` und `params_active_share`, damit sichtbar bleibt, wie viel Modellkapazitaet pro Token wirklich aktiv ist.
Direkt daneben zeigt `MoE-Architektur` die statische Struktur: Anzahl MoE-Layer, routed/shared Experts pro Layer, aktive routed Experts pro Token, aktive routed Expert-Quote, Expert-Slots und den aktuellen Expert-Parallelism-Modus. `ep_mode=single_process` bedeutet, dass Aion aktuell keinen echten Megatron-artigen Expert Parallelism ausfuehrt; `plan_only` ist nur eine Plan-/Validierungsdarstellung fuer spaetere Multi-GPU-EP-Arbeit.
Direkt danach zeigt `LayerNorm` die Normierungsstruktur: ob alle Transformer-Bloecke Pre-LayerNorm nutzen, ob eine abschliessende LayerNorm vorhanden ist, wie viele LayerNorm-Module gefunden wurden, welches `eps` aktiv ist und wie viele affine Norm-Parameter trainierbar sind. `train_eval_stats=gleich` bedeutet, dass LayerNorm im Gegensatz zu BatchNorm keine laufenden Batch-Statistiken zwischen Training und Inferenz umschaltet.
Direkt daneben zeigt `KV-Cache Schaetzung` die klassische KV-Cache-Speicherlast fuer aktuelle Kontextlaenge, Batchgroesse und dtype. Das hilft beim Planen von RAM/VRAM-Limits, bevor spaeter Paged KV, Offloading oder MLA-naehere Inferenz eingebaut werden.
In den Trainingslogs zeigen `moe_dead`, `moe_entropy` und `moe_top1`, ob die Router-Experten wirklich genutzt werden oder ob Routing kollabiert. `moe_dead > 0` bedeutet ungenutzte Experten im letzten Log-Fenster, niedrige `moe_entropy` und hohe `moe_top1` deuten auf sehr scharfes Routing hin.
`--lr-warmup-steps` aktiviert lineares Warmup. `--lr-schedule cosine` ist der
bisherige Standard: `--min-learning-rate` aktiviert danach Cosine Decay bis zu
diesem Wert; ohne `--min-learning-rate` bleibt die Learning Rate konstant.
`--lr-schedule transformer` nutzt den Annotated-Transformer/Noam-Plan:
linearer Warmup und danach Abfall proportional zur inversen Quadratwurzel der
Schrittzahl, skaliert mit `d_model^-0.5`. Dafuer muss `--lr-warmup-steps`
groesser als 0 sein; `--min-learning-rate` gehoert nur zum Cosine-Plan.
`--weight-decay` und `--grad-clip` sind ebenfalls direkt setzbar und werden in
Checkpoints dokumentiert.
`--optimizer adamw` nutzt den stabilen PyTorch-Standard. `--optimizer adamw8bit`
nutzt bitsandbytes `AdamW8bit`, wenn das optionale Paket in der lokalen Runtime
installiert und fuer dein Backend nutzbar ist. Installation bei Bedarf:
`.\python.bat -m pip install -e .[bitsandbytes]`. Aion faellt bei
`adamw8bit` bewusst nicht still auf AdamW zurueck; wenn bitsandbytes fehlt,
kommt eine klare Fehlermeldung.
`--weight-decay` ist bei diesen Optimierern decoupled AdamW-Weight-Decay, also
keine zusaetzliche L2-Strafe im Loss. Beim Trainingsstart zeigt
`Optimizer-Regularisierung`, ob Decay entkoppelt ist, welche Parametergruppen
aktiv sind und welche LR-/Weight-Decay-Werte wirklich im Optimizer liegen.
Bei CUDA synchronisiert Aion vor Log-Zeitmessungen und zeigt PyTorch-Caching-Allocator-Werte: `cuda_mem alloc=... reserved=... peak_alloc=... peak_reserved=...`. `reserved` kann hoeher sein als `alloc`, weil PyTorch Speicher cached; `empty_cache()` wuerde nur ungenutzten Cache freigeben, nicht aktive Tensoren.
`--amp-dtype auto|float16|bfloat16` steuert PyTorch Automatic Mixed Precision fuer CUDA/XPU. `float16` nutzt GradScaler, `bfloat16` nicht. `--no-amp` deaktiviert Autocast komplett, falls ein Lauf instabil wird.
`--compile-model` aktiviert optional `torch.compile` fuer stabile dense CPU/CUDA-Laeufe. Aion deaktiviert diese Option automatisch fuer Sparse MoE, Intel XPU und `+cpu`-Offload, weil dynamisches Expert-Routing oder mehrere Devices dort Graph-Breaks und Recompiles ausloesen koennen.
`--gradient-accumulation-steps` sammelt mehrere Micro-Batches vor einem
Optimizer-Step. `--gradient-accumulation-warmup-steps` laesst diesen Wert ueber
die angegebene Anzahl Optimizer-Updates von 1 bis zum Zielwert ansteigen. So
bleibt die echte Batch Size speicherschonend konstant, waehrend die effektive
Batchgroesse sanft groesser wird.
`--eval-data` aktiviert einen separaten Validierungs-Loss. Aion setzt das Modell dafuer auf `eval()`, nutzt `torch.no_grad()` und schaltet danach wieder in den Trainingsmodus. `--eval-every` bestimmt das Intervall, `--eval-batches` begrenzt die Arbeit pro Eval-Lauf. Im Log erscheinen `eval_loss=...` und `eval_ppl=...`; Perplexity ist `exp(eval_loss)` und wird bei zu grossen Werten sicher als `inf` formatiert. Wenn der Eval-Loss besser wird, schreibt Aion neben dem Resume-Checkpoint `latest.pt` zusaetzlich `best.pt`, `best.safetensors` und `best.json`. Beim Weitertrainieren bleibt ein vorhandener besserer `best.pt` erhalten, bis ein neuer Lauf ihn wirklich unterbietet.
`--data-stride` steuert den Token-Abstand zwischen Trainingsfenstern. `1` ist das bisherige maximal ueberlappende Sliding-Window. `0` nutzt die aktuelle Kontextlaenge fuer HF-artige volle Chunks und verwirft zu kurze Rest-Chunks; das spart bei grossen Korpora viele Duplikate.
`--data-seed` setzt nur den DataLoader-Zufall fuer die Batch-Reihenfolge. Das ist nuetzlich, wenn du denselben Korpus reproduzierbar anders oder gleich shuffeln willst, ohne die normalen Modellinitialisierungs- und Dropout-Defaults umzudeuten. `--num-workers` steuert zusaetzliche DataLoader-Prozesse; `0` ist auf Windows/OneDrive am robustesten, hoehere Werte koennen grosse lokale Korpora schneller liefern. `--pin-memory` aktiviert CUDA-Pinned-Memory fuer CPU-zu-NVIDIA-GPU-Transfers; auf CPU/XPU bleibt es aus und wird im Log transparent gemeldet.
Normale Trainingslogs enthalten jetzt `step_ms` und `tok_s`. `step_ms` misst den eigentlichen Trainingsstep ohne nachfolgende Evaluation oder Checkpoint-Speicherung; `tok_s` ist Tokens pro Sekunde fuer den Micro-Step. Die Rohwerte stehen zusaetzlich als `train_step_seconds` und `train_tokens_per_second` in `trainer_metrics.jsonl`.
`--profile-steps` aktiviert fuer wenige Schritte den PyTorch Profiler. Beispiel: `aion train --device cpu --data data/sample.txt --steps 20 --profile-warmup-steps 2 --profile-steps 3 --profile-output-dir profiles`. Aion schreibt eine sortierte Texttabelle und einen Chrome-Trace; nur kurz nutzen, weil Profiling selbst langsam ist.
Wie beim Hugging-Face-Trainer entstehen im Checkpoint-Ordner zusaetzlich rohe Metrikdateien: `trainer_metrics.jsonl` als Verlauf, `train_results.json` fuer den letzten Trainingslauf und `all_results.json` als kombinierte Ergebnisdatei. Bei Validierung enthalten sie zusaetzlich `best_eval_loss`, `best_eval_step`, `eval_improved` und `best_checkpoint`; fuer Performancevergleiche enthalten sie `train_step_seconds` und `train_tokens_per_second`. Diese Dateien sind praktisch, um GUI-Laeufe, Pausen/Resume und spaetere Vergleiche nicht nur aus dem Logfenster rekonstruieren zu muessen.
Die GUI zeigt im Tab `Status & Logs` einen echten PyQtGraph-Plot aus `trainer_metrics.jsonl` fuer Loss, Eval-Loss, Tokens/s, RAM und MoE-Auslastung. Die Kurven sind gemeinsam normalisiert, damit unterschiedliche Einheiten auf einem Plot lesbar bleiben; die Zahlenzusammenfassung darunter zeigt die echten Start- und Aktuellwerte. Waehrend Training laeuft, aktualisiert ein Timer den Plot regelmaessig. Der aktuelle Plot kann als PNG oder SVG exportiert werden.
Inspiriert von LitGPTs Trainings-Recipes schreibt Aion beim Trainingsstart ausserdem `training_recipe.json` in den Checkpoint-Ordner. Die Datei enthaelt die effektive `train_config`, den Workflow (`pretraining`, `continued-pretraining` oder `lora-finetuning`) und abgeleitete Werte wie `data_stride_effective`. Damit bleibt ein Lauf auch nach GUI-Experimenten, Pause/Resume oder spaeteren Vergleichen reproduzierbar.
`--tensorboard` schreibt dieselben Trainingsskalare zusaetzlich als TensorBoard-Events. Beispiel: `aion train --device cpu --data data/sample.txt --steps 100 --tensorboard --tensorboard-log-dir runs\aion-test`. Ohne `--tensorboard-log-dir` nutzt die CLI `<checkpoint-dir>\tensorboard`; die GUI nutzt bei leerem Feld `models\<modell>\tensorboard`. Installation bei Bedarf: `.\python.bat -m pip install -e .[tensorboard]`. Danach kannst du zum Vergleich vieler Laeufe z.B. `tensorboard --logdir models` starten.
Am Trainingsende schreibt Aion zusaetzlich `evaluation_report.json` und `evaluation_report.md`. Diese Reports fassen Metriken und Messwerte so zusammen, dass sie spaeter leichter in Modellkarten, Vergleichslisten oder Leaderboards uebernommen werden koennen.
Ebenfalls am Trainingsende entsteht `mlflow_run.json` plus `mlflow_run.md`.
Dieser Export trennt MLflow-nahe `params`, finale `metrics`, schrittweise
`metric_history` und lokale `artifacts`. Das ist bewusst ein lokaler,
reproduzierbarer Run-Export; fuer echte MLflow-Server/Registry-Nutzung kann
spaeter das Tracking-Extra installiert werden: `.\python.bat -m pip install -e .[tracking]`.
Parallel dazu entsteht `dvc_run.json` plus `dvc_run.md`. Dieser Export ordnet
denselben Lauf DVC-naeher ein: `deps` fuer die Trainingsdaten, `outs` fuer
Checkpoint-/Tokenizer-Artefakte, `metrics` fuer Ergebnisdateien, `plots` fuer
`trainer_metrics.jsonl` und `params` fuer `training_recipe.json`. Das ersetzt
keinen echten `dvc repro`-Lauf und schreibt bewusst kein falsches `dvc.lock`;
fuer echte DVC-Pipelines kann das Extra installiert werden:
`.\python.bat -m pip install -e .[data-versioning]`.

## Evaluation-Report

```powershell
aion eval-report --checkpoint-dir models\test\checkpoints --task language-modeling --dataset data\validation.txt
aion eval-report --checkpoint-dir models\test\checkpoints --task instruction-sft --training-stage instruction-finetuning
aion eval-report --checkpoint-dir models\test\checkpoints --task hellaswag --benchmark-task hellaswag,mmlu_abstract_algebra --num-fewshot 5 --limit 10 --log-samples --sample-log reports\samples.jsonl --cache-dir reports\cache --check-integrity
aion eval-report --checkpoint-dir models\test\checkpoints --task aime24 --benchmark-task aime24,math_500,gpqa:diamond,lcb:codegeneration --open-r1-reasoning-defaults --log-samples --sample-log reports\r1_samples.jsonl
aion eval-report --checkpoint-dir models\test\checkpoints --output reports\test_eval.json --markdown-output reports\test_eval.md
```

`eval-report` liest `trainer_metrics.jsonl`, `train_results.json` und
`all_results.json` aus einem Checkpoint-Ordner. Der JSON-Report trennt
Metriken wie Loss/Perplexity von Messwerten wie Laufzeit, Steps und RAM. Der
Report enthaelt ausserdem eine Trainingsstufe wie `pretraining`,
`classification-finetuning`, `instruction-finetuning` oder
`preference-or-rl-finetuning`. Ohne `--training-stage` leitet Aion die Stufe
aus `--task` ab. Der Markdown-Report enthaelt eine Model-Card-nahe Tabelle mit
Richtung `niedriger besser` oder `hoeher besser`. Das folgt der HF-Evaluate-Idee:
Evaluation soll reproduzierbar, konsistent und dokumentierbar sein, nicht nur
eine lose Logzeile im Terminal.

## MLflow-Run-Export

```powershell
aion mlflow-export --checkpoint-dir models\test\checkpoints --experiment-name aion-local-ai
aion mlflow-export --checkpoint-dir models\test\checkpoints --run-name testlauf-001 --output reports\mlflow_run.json --markdown-output reports\mlflow_run.md
```

`mlflow-export` liest einen vorhandenen Checkpoint-Ordner nachtraeglich und
schreibt dieselbe MLflow-nahe Run-Struktur wie das Training: Parameter aus
`training_recipe.json`, Metriken aus `trainer_metrics.jsonl`, `train_results.json`,
`all_results.json` und `evaluation_report.json`, sowie eine Artefaktliste fuer
Checkpoints, Reports und weitere Dateien im Ordner. Die JSON-Datei enthaelt
eine explizite Zuordnung zu `mlflow.log_params`, `mlflow.log_metrics`,
`mlflow.log_metric(..., step=...)` und `mlflow.log_artifacts`.

## DVC-Stage-Export

```powershell
aion dvc-export --checkpoint-dir models\test\checkpoints --data data\train.txt --stage-name train
aion dvc-export --checkpoint-dir models\test\checkpoints --data data\train.txt --cmd "aion train --data data\train.txt --checkpoint-dir models\test\checkpoints" --output reports\dvc_run.json --markdown-output reports\dvc_run.md
```

`dvc-export` liest einen vorhandenen Checkpoint-Ordner nachtraeglich und
schreibt eine DVC-nahe Stage-Struktur. `dvc_run.json` enthaelt eine `stage`
mit `cmd`, `deps`, `outs`, `metrics`, `plots` und `params`, plus konkrete
Metrikwerte aus den Aion-Dateien. Die Datei enthaelt ausserdem eine explizite
Zuordnung zu `dvc.yaml stages.<name>.*`; ein echtes `dvc.lock` entsteht erst,
wenn DVC installiert und die Pipeline mit `dvc repro` ausgefuehrt wird.

## Docker-Python-Workflow-Plan

```powershell
aion docker-plan --output-dir reports\docker
aion docker-plan --project-name aion-local-ai --image-name aion-local-ai:local --output reports\docker\plan.json --markdown-output reports\docker\plan.md
aion docker-scaffold --output-dir .
aion docker-scaffold --output-dir deploy\docker --base-image python:3.14-slim --port 8000
```

`docker-plan` schreibt `docker_python_plan.json` und
`docker_python_plan.md`. Der Plan bildet die in der Docker-Python-Guide-
Startseite sichtbaren Stufen ab: Python-App containerisieren und ausfuehren,
lokale Container-Entwicklung, Lint/Format/Typing, GitHub-Actions-CI/CD und
lokales Kubernetes-Testen. Der Plan nennt jetzt `aion docker-scaffold` als
ersten Containerisierungsschritt.

`docker-scaffold` schreibt ein quellenbasiertes `Dockerfile` und eine
`.dockerignore`. Das Dockerfile folgt der Dockerfile Reference: `# syntax=`
als Parser-Direktive, `FROM` als erste echte Build-Instruktion, `LABEL`,
`ENV`, `WORKDIR`, `COPY`, `RUN --mount=type=cache` fuer pip-Cache,
`EXPOSE`, nicht-root `USER`, optionaler `HEALTHCHECK` sowie `ENTRYPOINT` und
`CMD` in Exec-Form. Ohne `--overwrite` werden vorhandene Zieldateien nicht
ueberschrieben. Wenn der Scaffold nicht im Projektroot liegt, kann er z.B. mit
`docker build -f deploy\docker\Dockerfile -t aion-local-ai:local .` genutzt
werden. `aion doctor` und der GUI-Status zeigen Docker-/Compose-Verfuegbarkeit
sowie vorhandene `Dockerfile`, `compose.yaml`, `.dockerignore` und
GitHub-Actions-Python-CI.

## Python-Developer-Workflow

```powershell
aion python-devguide-report --output-dir reports\python-devguide
aion python-devguide-report --output reports\python-devguide\report.json --markdown-output reports\python-devguide\report.md
```

`python-devguide-report` uebertraegt die Startseite des Python Developer's
Guide auf Aion: Setup/Build, Tests, Dokumentation, Issue-Triage,
Pull-Request-Lifecycle, Code of Conduct sowie Buildbot-/Coverage-Ideen werden
als lokaler Readiness-Report sichtbar. Der Report schreibt
`python_devguide_report.json` und `python_devguide_report.md`, listet vorhandene
Projektstrukturen wie `pyproject.toml`, `AI\python.bat`, `tests`,
`.pre-commit-config.yaml`, `.github\workflows\python.yml`, `docs` und
`docs\sphinx\api.rst`, und markiert bewusst noch fehlende Strukturen wie
Issue-Templates oder `CODE_OF_CONDUCT.md`. `aion doctor` und der GUI-Status
zeigen dieselbe `Python Developer Workflow`-Sektion.

## JAX-Readiness

```powershell
aion jax-report --output-dir reports\jax
aion jax-report --output reports\jax\report.json --markdown-output reports\jax\report.md
```

`jax-report` uebertraegt die JAX-Startseite auf Aion als Readiness-Bericht:
accelerator-orientierte Array-Programme, NumPy-nahe API, `jit`, `vmap`,
`grad`, Parallelisierung, CPU/GPU/TPU-Backends, Pytrees,
Pseudorandom-Zahlen, Checkpointing/`remat`, Debugging/Benchmarking und das
Oekosystem um Flax/Optax/Orbax/MaxText werden sichtbar. Der Befehl schreibt
`jax_readiness_report.json` und `jax_readiness_report.md` und meldet, ob JAX
lokal importierbar ist, welche Versionen, Backends und Devices sichtbar sind.
`aion doctor` und der GUI-Status zeigen dieselbe `JAX Runtime`-Sektion.
PyTorch bleibt der aktive Trainingspfad; JAX ist hier bewusst ein
quellenbasierter Forschungs- und Readiness-Vertrag fuer einen spaeteren,
getesteten Backend-Pfad.

## Flax-NNX-Readiness

```powershell
aion flax-report --output-dir reports\flax
aion flax-report --output reports\flax\report.json --markdown-output reports\flax\report.md
```

`flax-report` uebertraegt die Flax-Startseite auf Aion als NNX-Readiness-
Bericht: Flax als JAX-Neural-Network-Schicht, die neue empfohlene NNX-API,
regulaere Python-Objekte, Python-Referenzsemantik, Inspect/Debug/Analyze,
fein steuerbarer Modell-State ueber Filter, Functional API zu normalem JAX-
Code, `nnx.Rngs`, eager Initialization, `nnx.Optimizer` mit Optax, `nnx.jit`
mit automatischer State-Propagation, `nnx.value_and_grad`, Checkpointing und
Linen-zu-NNX-Migration werden sichtbar. Der Befehl schreibt
`flax_readiness_report.json` und `flax_readiness_report.md` und meldet, ob
Flax, `flax.nnx`, JAX, Optax und Orbax-Checkpoint lokal verfuegbar sind.
`aion doctor` und der GUI-Status zeigen dieselbe `Flax NNX Runtime`-Sektion.
PyTorch bleibt der aktive Trainingspfad; Flax NNX ist hier ein
quellenbasierter Architekturvertrag fuer einen spaeteren, getesteten
JAX/Flax-Pfad.

## MaxText-Skalierungs-Readiness

```powershell
aion maxtext-report --output-dir reports\maxtext
aion maxtext-report --output reports\maxtext\report.json --markdown-output reports\maxtext\report.md
```

`maxtext-report` uebertraegt die lokale MaxText-GitHub-Quelle auf Aion als
Skalierungs- und MoE-Readiness-Bericht: MaxText ist eine performante,
skalierbare JAX-LLM-Referenz mit Pre-Training, Post-Training, JAX-AI-Stack
aus Flax, Tunix, Orbax, Optax und Grain, grossen MoE-Modellen, Sharding,
Quantisierung, Checkpointing, Vocabulary-Tiling, Multi-Token Prediction,
multimodalen VLMs und Performance-Metriken. Der Befehl schreibt
`maxtext_scaling_report.json` und `maxtext_scaling_report.md` und meldet, ob
MaxText sowie angrenzende Pakete wie JAX, Flax, Optax, Orbax-Checkpoint,
Grain, Tunix und vLLM lokal als Distributionen sichtbar sind. `aion doctor`
und der GUI-Status zeigen dieselbe `MaxText Scaling Reference`-Sektion.
PyTorch bleibt der aktive Trainingspfad; MaxText ist hier ein
quellenbasierter Skalierungsvertrag fuer einen spaeteren, getesteten
JAX/MaxText-Pfad.

## T5X/SeqIO-Readiness

```powershell
aion t5x-report --output-dir reports\t5x
aion t5x-report --output reports\t5x\report.json --markdown-output reports\t5x\report.md
```

`t5x-report` uebertraegt die lokale Google-Research-T5X-Quelle auf Aion als
SeqIO-/Gin-/Checkpoint-/Partitioning-Readiness-Bericht: T5X beschreibt ein
modulares, komponierbares und forschungsfreundliches Framework fuer
Training, Evaluation und Inferenz von Sequenzmodellen in JAX/Flax. Der
Bericht macht SeqIO-Tasks und -Mixtures, Gin-Konfiguration,
`config.gin`-Reproduzierbarkeit, `model-info` mit Shapes/Achsen/
Partitionierung/Optimizer-State, `PjitPartitioner.num_partitions`,
TFDS-Datenvorbereitung, TPU-/GPU-Skalierung, Offline-Evaluation,
Inference-JSON, TensorFlow-SavedModel-Export sowie native T5X- und
Mesh-TensorFlow-Checkpoint-Migration sichtbar. Der Befehl schreibt
`t5x_readiness_report.json` und `t5x_readiness_report.md` und meldet, ob
T5X, SeqIO, JAX, Flax, Gin-Config, TensorFlow Datasets, TensorFlow,
TensorBoard und XManager lokal als Distributionen sichtbar sind. `aion
doctor` und der GUI-Status zeigen dieselbe `T5X/SeqIO Runtime`-Sektion.
PyTorch bleibt der aktive Trainingspfad; T5X ist hier ein quellenbasierter
Sequenzmodell-, Datenpipeline-, Export- und Checkpoint-Vertrag fuer einen
spaeteren, getesteten JAX/T5X-Pfad.

## Google-AI-Principles-Readiness

```powershell
aion ai-principles-report --output-dir reports\ai-principles
aion ai-principles-report --output reports\ai-principles\report.json --markdown-output reports\ai-principles\report.md
```

`ai-principles-report` uebertraegt die lokale Google-AI-Principles-Quelle
auf Aion als Responsible-AI-Readiness-Bericht. Sichtbar werden die drei
Quellenachsen `Bold innovation`, `Responsible development and deployment`
und `Collaborative progress, together`: Nutzen muss die vorhersehbaren
Risiken ueberwiegen, Ergebnisse sollen messbar sein, Entwicklung und
Deployment brauchen Design-, Test-, Monitoring- und Feedback-Schleifen,
Human Oversight, Due Diligence, Safety-/Security-Benchmarks, Datenschutz,
Respekt vor IP-Rechten und explizite Vermeidung unfairer Bias.

Der Report mappt diese Punkte auf vorhandene Aion-Mechanismen:
Fairness-Signale in `prepare-training-sources`, `--strict-grounding` und
`--json-output` fuer `unknown=true` statt erfundener Antworten,
Evaluation-/Benchmark-Reports, Activity-Logs mit Secret-Redaction,
Pre-Commit/Doctor-Checks und die geplante strukturierte Modellkarte. Der
Befehl schreibt `ai_principles_report.json` und `ai_principles_report.md`;
`aion doctor` und der GUI-Status zeigen dieselbe `Google AI Principles`-
Sektion.

## Microsoft-Responsible-AI-Readiness

```powershell
aion microsoft-responsible-ai-report --output-dir reports\microsoft-responsible-ai
aion microsoft-responsible-ai-report --output reports\microsoft-responsible-ai\report.json --markdown-output reports\microsoft-responsible-ai\report.md
```

`microsoft-responsible-ai-report` uebertraegt die lokale Microsoft-
Responsible-AI-Quelle auf Aion als Werte- und Praxis-Readiness-Bericht.
Die Quelle nennt Responsible AI at Microsoft, Tools/Practices/Policies,
menschenzentrierte Entwicklung und sechs Kernwerte: Fairness, Reliability
and safety, Privacy and security, Transparency, Accountability und
Inclusiveness. Zusaetzlich werden Praxis-Signale sichtbar: 2025
Responsible AI Transparency Report, Red-Teaming generativer AI-Produkte,
Azure-AI-Werkzeuge fuer Security/Safety/Privacy, Responsible AI Dashboard,
Human-AI-Interaction, Frontier Governance Framework, Privacy Commitments,
Customer Copyright Commitment, Open-Source-Responsible-AI-Tools und globale
AI-Governance.

Der Report ist kein pauschaler Zensurfilter. Aion soll bei rechtmaessigen,
belegten und im Kontext beantwortbaren Anfragen direkt antworten koennen.
Die Quelle wird als Kontrollvertrag umgesetzt: keine blinde Uebernahme
diskriminierender Trainingssignale, kein Erfinden bei fehlendem Grounding,
keine Secret-Leaks in Logs und keine autonomen Hochrisiko-Entscheidungen in
Recht, Medizin, Arbeit oder Strafzumessung. Der Befehl schreibt
`microsoft_responsible_ai_report.json` und
`microsoft_responsible_ai_report.md`; `aion doctor` und der GUI-Status zeigen
dieselbe `Microsoft Responsible AI`-Sektion.

## Meta-Llama-Oekosystem-Readiness

```powershell
aion meta-llama-report --output-dir reports\meta-llama
aion meta-llama-report --output reports\meta-llama\report.json --markdown-output reports\meta-llama\report.md
```

`meta-llama-report` uebertraegt die lokale Meta-Llama-GitHub-
Organisationsseite auf Aion als Oekosystem- und Kompatibilitaetsbericht.
Die Quelle nennt 12 sichtbare Repositories: `llama` fuer Inference-Code,
`llama3` und `codellama` als Archive, `llama-cookbook` fuer Inference,
Fine-Tuning, RAG und providernahe Beispiele, `llama-models` als Utilities,
`PurpleLlama` fuer Security-Assessment, offizielle Python-/TypeScript-API-
Clients, `prompt-ops`, `llama-verifications`, `synthetic-data-kit` und
`llama-stack-ops`.

Der Report ist bewusst kein stiller Backend-Wechsel und kein automatischer
Download von Llama-Gewichten oder API-Clients. Aion bleibt beim lokalen
PyTorch/MoE-Pfad und macht stattdessen Gates sichtbar: Llama-Inference-
Boundary, Recipe-Workflow, RAG-Grounding, Security-Assessment, Provider-
Verifikation, Prompt-Optimierung, Synthetic-Data-Provenance, API-Isolation
und Ops-Boundary.

Seit dem `lab14`-Review schreibt Schema 2 ausserdem sieben explizite Cookbook-
Rezeptvertraege fuer Inferenz, Fine-Tuning, RAG, Text/Vision, Langkontext,
Drittanbieter-Integrationen und End-to-End-Anwendungen. Zusaetzliche Gates
verlangen gemessene Langkontext-Evidenz, explizite Modalitaetsadapter,
Revisionsbindung sowie Lizenz-/Acceptable-Use-Pruefung. Die im Cookbook
genannte 5M-Kontext-Demonstration ist modellbezogen und wird nicht als Aion-
Faehigkeit ausgegeben; sie belegt auch keine Audio-/Video-Unterstuetzung oder
Million-Token-Ausgabe. Der Befehl schreibt `meta_llama_ecosystem_report.json`
und `meta_llama_ecosystem_report.md`; `aion doctor` und der GUI-Status zeigen
dieselbe `Meta Llama Ecosystem`-Sektion.

## DeepSpeed-Skalierungs-Readiness

```powershell
aion deepspeed-report --output-dir reports\deepspeed
aion deepspeed-report --output reports\deepspeed\report.json --markdown-output reports\deepspeed\report.md
```

`deepspeed-report` uebertraegt die lokale DeepSpeed-Quelle auf Aion als
verteilten Skalierungsbericht. Sichtbar werden ZeRO, ZeRO-Offload,
ZeRO-Infinity, DeepNVMe, 3D-Parallelism, Pipeline Parallelism, Automatic
Tensor Parallelism, DeepSpeed-MoE, MoE Inference, `ds_config`-JSON,
FP16/BFLOAT16-Optionen, Flops Profiler, Monitoring, Communication Logging,
Model Compression, Data Efficiency, Inference sowie Forschungsnotizen zu
multi-million-token Long-Sequence-Training und multimodaler Causal Attention.
Aus der Microsoft-Research-Quelle zu DeepSpeed werden zusaetzlich
Research-Gates fuer 3D-Parallelism, ZeRO-Offload, Sparse Attention,
1-bit Adam und Batch-/Communication-Disziplin ausgegeben. Der Report haelt
Referenz-Skalen fuer 1.3B, 13B und 1T Parameter fest, inklusive geschaetztem
Mixed-Precision-Adam-State-Budget, Aktivierungs-Checkpointing-Hinweis,
Single-Accelerator-Offload-Gate und Trillion-Scale-Parallelism-Gate.

Der Report ist bewusst kein stiller Backend-Wechsel. Aion bleibt beim aktiven
PyTorch-Trainingspfad und macht stattdessen den Vertrag sichtbar, den ein
spaeterer DeepSpeed-Pfad erfuellen muss: rank-sichere Checkpoints, explizite
Konfigurationsartefakte, klare Trennung von Gesamtparametern und aktiven
MoE-Experten pro Token, getestetes CPU-/NVMe-Offload, reproduzierbare
FLOPs-/Kommunikationsmetriken und eigene Evaluation fuer Inference,
Kompression, lange Kontexte und Multimodal-Adapter. Der Befehl schreibt
`deepspeed_readiness_report.json` und `deepspeed_readiness_report.md`;
`aion doctor` und der GUI-Status zeigen dieselbe
`DeepSpeed Distributed Scaling Reference`-Sektion.

## ONNX-Runtime-Readiness

```powershell
aion onnxruntime-report --output-dir reports\onnxruntime
aion onnxruntime-report --output reports\onnxruntime\report.json --markdown-output reports\onnxruntime\report.md
```

`onnxruntime-report` uebertraegt die lokale Microsoft-ONNX-Runtime-GitHub-
Quelle auf Aion als Deployment- und Inference-Readiness-Bericht. Sichtbar
werden ONNX Runtime als plattformuebergreifender Inference- und Training-
Accelerator, Modellquellen aus PyTorch, TensorFlow/Keras und klassischen
ML-Bibliotheken, Hardware-/Treiber-/OS-Kompatibilitaet, Execution Provider,
Graph-Optimierungen und Transformationsschritte, ORTModule-Training,
Beispiel-Repositories, Roadmap, QNN-Plugin-EP sowie der Windows-Telemetry-/
Privacy-Hinweis.

Der Report ist bewusst kein stiller Backend-Wechsel. PyTorch bleibt der aktive
Trainingspfad und OpenVINO bleibt der aktuell implementierte alternative
Inference-Export. ONNX Runtime ist hier ein quellenbasierter Vertrag fuer
portablen ONNX-Export, explizite Execution-Provider-Auswahl, Graph-
Optimierungsvalidierung, Privacy-Transparenz und spaetere ORTModule-Training-
Experimente. Aus `lab10` kommt der konkrete Trainingsvertrag hinzu:
`pip install torch-ort`, danach `python -m torch_ort.configure`, dann ein
expliziter PyTorch-Wrap `model = ORTModule(build_model())`. ONNX Runtime
Training fuehrt dabei laut Quelle Forward- und Backward-Pass ueber einen
optimierten automatisch exportierten ONNX-Graphen aus; die Default-Pakete sind
auf konkrete CUDA-Bibliotheksversionen gemappt. Aion meldet diese Gates in
JSON/Markdown, aktiviert aber kein ORTModule-Training ohne expliziten
Backend-Schalter, Hardware-/Paketabgleich, Checkpoint-Kompatibilitaet und
Torch-Regressionstests. Der Befehl schreibt
`onnxruntime_readiness_report.json` und `onnxruntime_readiness_report.md`;
`aion doctor` und der GUI-Status zeigen dieselbe `ONNX Runtime Readiness`-
Sektion. Die optionalen Extras `aion-local-ai[onnxruntime]` und
`aion-local-ai[onnxruntime-training]` deklarieren die Installationspfade,
schalten aber ohne Validierung kein neues Backend frei.

## Semantic-Kernel-Agenten-Readiness

```powershell
aion semantic-kernel-report --output-dir reports\semantic-kernel
aion semantic-kernel-report --output reports\semantic-kernel\report.json --markdown-output reports\semantic-kernel\report.md
```

`semantic-kernel-report` uebertraegt die Microsoft-Learn-Quelle zu Semantic
Kernel auf Aion als Agenten-/Plugin-/Middleware-Readiness-Bericht. Sichtbar
werden Semantic Kernel als leichtgewichtiges Open-Source-Development-Kit fuer
AI-Agents, Integration aktueller Modelle in C#/Python/Java-Code, Middleware fuer
bestehende APIs, Plugins, OpenAPI-Spezifikationen, automatische
Funktionsaufrufe, Telemetrie, Hooks/Filter, Modularitaet, Modellwechsel und die
Roadmap zu Voice-/Video-Modalitaeten.

Der Report ist bewusst kein freier Agenten-Autopilot. Aions Modell darf
Funktionsaufrufe nur anfragen; Ausfuehrung braucht eine allowlistete
Plugin-Registry, Argument-Schema, Berechtigungs- und Secret-Filter, Timeout,
lokales JSONL-Audit-Log und kontrollierte Rueckgabe an den Modellkontext.
Hooks/Filter sind dabei keine Zensur-Schicht, sondern technische Gates fuer
Sicherheit, Datenschutz, Grounding und nicht-diskriminierende Tool-Aktionen.
`aion doctor` und der GUI-Status zeigen dieselbe `Semantic Kernel Agent
Middleware`-Sektion. Das optionale Extra `aion-local-ai[semantic-kernel]`
deklariert `semantic-kernel>=1.0`, aktiviert aber ohne Plugin-Registry und
Regressionstests keine automatische Toolausfuehrung.

Inspiriert vom EleutherAI `lm-evaluation-harness` kann `eval-report` zusaetzlich
einen Benchmark-Plan dokumentieren: `--benchmark-task` ist mehrfach oder
kommagetrennt nutzbar und erlaubt Wildcards, `--num-fewshot` haelt die
Few-Shot-Anzahl fest, `--limit` begrenzt schnelle Prueflaeufe,
`--log-samples`/`--sample-log` markieren geplante Antwortlogs fuer spaetere
Fehleranalyse, `--cache-dir` dokumentiert wiederaufnehmbare Runs und
`--check-integrity` merkt Datenintegritaetspruefung vor. Aion fuehrt diese
externen Benchmarks in diesem Schritt nicht selbst aus; der Report macht den
Evaluationsvertrag reproduzierbar.

Inspiriert von Open R1 kann derselbe Benchmark-Plan fuer Reasoning-Evaluation
zusaetzlich Sampling-Details festhalten. `--open-r1-reasoning-defaults` merkt
R1-nahe Defaults vor: `temperature=0.6`, `top_p=0.95`,
`max_new_tokens=32768`, Chat-Template-Nutzung und die dokumentierten
Antwortzahlen pro Prompt fuer bekannte Benchmarks (`aime24=64`,
`math_500=4`, `gpqa:diamond=8`, `lcb:codegeneration=16`). Manuell koennen
dieselben Felder mit `--responses-per-prompt`, `--benchmark-temperature`,
`--benchmark-top-p`, `--benchmark-max-new-tokens`,
`--benchmark-use-chat-template` und `--benchmark-parallelism` gesetzt werden.
Aion fuehrt damit noch keinen externen LightEval/vLLM-Lauf aus; JSON,
Model-Card-Block und Markdown halten aber den geplanten Evaluationsvertrag
so fest, dass spaetere Runs vergleichbarer werden.

## Checkpoint-Perplexity

```powershell
aion perplexity --checkpoint models\test\checkpoints\latest.pt --data data\validation.txt --device auto --batch-size 8 --max-batches 100
aion perplexity --checkpoint models\test\checkpoints\latest.pt --data data\validation.txt --context-length 128 --data-stride 0 --output reports\test_perplexity.json
```

`perplexity` bewertet einen vorhandenen Checkpoint gegen eine UTF-8-Textdatei,
ohne weiterzutrainieren. Aion laedt den zum Checkpoint gehoerenden
`tokenizer.json`-Sidecar, nutzt `eval()` plus `torch.no_grad()` und gibt Loss,
Perplexity, genutzte/verfuegbare Batches, Kontextlaenge, Data-Stride, Device
und Placement aus. `--data-stride 0` bedeutet volle Kontextfenster; kleinere
Stride-Werte pruefen staerker ueberlappend, sind aber langsamer und koennen
denselben Text haeufiger zaehlen. Die Kontextlaenge darf nicht groesser sein
als die im Checkpoint gespeicherte Modell-Kontextlaenge.

## CPU/GPU Smoke-Tests

```powershell
aion train --data data/sample.txt --device cpu --steps 2 --batch-size 1 --context-length 32 --num-experts 2 --experts-per-token 1
aion train --data data/sample.txt --device cuda --steps 2 --batch-size 1 --context-length 32 --num-experts 2 --experts-per-token 1
```

Der CUDA-Test ist erst erfolgreich, wenn `aion doctor` `CUDA verfuegbar: True` meldet.

## Distributed / torchrun

Aktuell nicht mit `torchrun` starten:

```powershell
torchrun --nproc_per_node=2 -m aion.cli train --data data/sample.txt --device cuda
```

Aion erkennt `WORLD_SIZE > 1` und blockiert den Lauf absichtlich. Hintergrund:
DDP braucht rank-sichere Process-Groups, Daten-Sampler, Logs und Checkpoints.
Bis dieser Pfad vollstaendig umgesetzt ist, verhindert Aion, dass mehrere
Prozesse denselben Modell-Checkpoint schreiben.

## Quellen vorbereiten

```powershell
aion download-hf-dataset Salesforce/wikitext --config wikitext-2-raw-v1 --split train --text-columns text --max-rows 1000 --output data/hf_wikitext_sample.txt
aion download-hf-dataset HuggingFaceFW/fineweb-edu --config sample-10BT --split train --streaming --text-columns text --shuffle-buffer 10000 --shuffle-seed 2026 --skip-rows 1000 --max-rows 10000 --output data/fineweb_edu_sample.txt
aion download-hf-dataset json --data-files "..\_research\raw\*.jsonl.gz" --split train --streaming --text-columns text --max-rows 10000 --output data/local_jsonl_stream_sample.txt
aion download-hf-dataset json --data-files "train=train.jsonl;validation=valid.jsonl" --split train --field data --text-columns text --output data/json_field_train.txt
aion download-hf-dataset allenai/c4 --data-dir en --revision main --data-files "en/c4-train.0000*-of-01024.json.gz" --split train --streaming --text-columns text --max-rows 10000 --output data/c4_subset.txt
aion download-url "https://example.com/page.html" --output ..\_research\downloaded_sources\manual\page.html
aion prepare-sources --input ..\_research --output data/research_corpus.txt
aion prepare-sources --input docs --input ..\_research\pyside6_qt_sources --output data/qt_corpus.txt
aion prepare-sources --input ..\_research --output data/research_corpus.txt --min-quality-score 0.35 --report-output data/research_corpus_report.md
aion prepare-sources --input "..\_research\pdf_quellen\pdfs" --output data/pdf_corpus.txt --report-output data/pdf_corpus_report.md
aion prepare-sources --input src --output data/code_corpus.txt --extensions .py --min-quality-score 0.20 --fim-rate 0.50 --report-output data/code_corpus_report.md
aion train-tokenizer --input data/research_corpus.txt --output tokenizers/aion_bpe.json --vocab-size 32000 --min-frequency 2 --max-token-length 64
aion inspect-tokenizer --tokenizer tokenizers/aion_bpe.json --input data/research_corpus.txt --max-chars-per-file 100000 --rare-segment-limit 10
aion train --device auto --data data/research_corpus.txt --steps 1000
```

PDFs brauchen `pypdf`. Der Report zeigt zusaetzlich Fairness-Hinweise fuer Quellenstellen, die geschuetzte Merkmale mit Strafe, Risiko, Bewertung, Recruiting, Kredit oder Stereotypen verbinden.
Code-Dateien werden nicht wie Fliesstext geglaettet: Einrueckungen bleiben erhalten, Python-Dateien werden auf Syntaxfehler geprueft und der Report zeigt `type=code`, `lang=...` sowie `Code-Signale`.
Markdown-Reports enthalten die Spalte `Sprache`, damit PDF-, Text- und mehrsprachige Codequellen spaeter gezielt fuer Trainingsmischungen ausgewaehlt werden koennen.
`--fim-rate` mischt fuer einen deterministischen Anteil akzeptierter Codequellen Fill-in-the-Middle-Beispiele mit `<fim_prefix>`, `<fim_suffix>` und `<fim_middle>` in den Korpus. `0.0` ist aus, `1.0` nutzt jede geeignete Codequelle zusaetzlich als FIM-Beispiel.
Oeffentliche Hugging-Face-Datasets funktionieren ohne Token. Private oder zugangsbeschraenkte Datasets koennen ueber `$env:HF_TOKEN` oder `--token-env` geladen werden. Externe Webquellen werden zuerst lokal gespeichert und danach mit `prepare-sources` bereinigt.
Bei sehr grossen Hugging-Face-Datasets `--streaming` nutzen. Aion schreibt dann jedes akzeptierte Beispiel direkt in die Output-Datei und haelt nicht den ganzen Export im RAM. `--shuffle-buffer` mischt Streaming-Daten mit begrenztem Puffer, `--shuffle-seed` macht diese Auswahl reproduzierbarer, `--skip-rows` ueberspringt Startbeispiele und `--max-rows` begrenzt den Export. Mit `--data-files` koennen Loader wie `json` auch lokale JSONL/JSONL.GZ-Dateien streamen. `--data-files` akzeptiert einen Pfad/Glob, mehrere Pfade mit Semikolon, JSON oder `split=pfad`-Mapping. `--data-dir` laedt nur einen Unterordner im Dataset-Repo, `--revision` pinnt Branch/Tag/Commit und `--field` liest verschachtelte JSON-Beispiele aus einem Top-Level-Feld.
`aion train-tokenizer` trainiert den Aion-Standard-Tokenizer aus einer oder mehreren bereinigten Trainingsdateien. Aion nutzt Hugging-Face-ByteLevel-BPE mit `[PAD]`, `[BOS]`, `[EOS]` und `[UNK]`, initialisiert das vollstaendige ByteLevel-Alphabet und begrenzt lange Zufallstokens standardmaessig mit `--max-token-length 64`. Neues Training nutzt ohne `--tokenizer` automatisch `tokenizers/aion_bpe.json`, kopiert die Datei als `tokenizer.json` in den Checkpointordner und nutzt beim Resume, Prompting und OpenVINO-Export immer den zum Modell passenden Sidecar. Checkpoints ohne Standard-Tokenizer-Sidecar werden nicht mehr automatisch fortgesetzt.
`--limit-alphabet 0` bedeutet beim Tokenizer-Training: kein Alphabetlimit. Falls du ein Limit setzt, muss es fuer ByteLevel-BPE mindestens 256 sein, sonst bricht Aion ab. `--no-tokenizer-progress` unterdrueckt die HF-Fortschrittsanzeige, wenn das Log ruhig bleiben soll.
`aion inspect-tokenizer` veraendert weder Vokabular noch Modell. Es misst auf rohen UTF-8-Textproben Zeichen, Tokens, Tokens pro Zeichen, UNK-Anteil und exakten Decode-Roundtrip. Zusaetzlich zeigt es die staerksten Subword-Fragmentierungsfaelle, damit seltene Woerter, Namen, Komposita, Lehnwoerter und Unicode-Faelle sichtbar werden. `--max-chars-per-file` begrenzt die Diagnose pro Datei RAM-schonend; `--rare-segment-limit 0` deaktiviert die Segmentliste; `--rare-segment-max-chars` begrenzt die Textvorschau; `--output <report.json>` speichert die Werte als JSON.

## Training steuern

```powershell
aion control status
aion control pause
aion control resume
aion control stop
aion control clear-stop
```

Wenn die GUI waehrend eines Trainings geschlossen wird, fordert sie erst Pause und Stop an,
damit der Trainingsprozess seinen Checkpoint sauber schreiben kann.

## Modelle in der GUI

Die GUI verwaltet mehrere Modelle getrennt unter `models/<id>/`. Jedes Modell
hat eigene `checkpoints/latest.pt`, `checkpoints/latest.safetensors`,
`checkpoints/latest.json` und einen eigenen Control-Ordner. Wenn Validierung
aktiv ist, kann zusaetzlich `checkpoints/best.pt` mit
`checkpoints/best.safetensors` und `checkpoints/best.json` entstehen. `latest.pt`
enthaelt Trainingsmetadaten und Optimizer-State fuer Resume,
`latest.safetensors` enthaelt die Modellgewichte, und `latest.json` ist der
lesbare Sidecar; `best.*` ist der beste Eval-Stand fuer Vergleiche oder
spaeteres Prompting. Im Tab `Modelle` kannst du Modelle anlegen, umbenennen,
archivieren und Details ansehen. Welches Modell wirklich trainiert oder
gepromptet wird, waehlst du direkt im Tab `Training` oder `Benutzung` im Feld
`Modell`; die Checkpoint-Pfade werden daraus automatisch gesetzt.
`Pause speichern` schreibt den Checkpoint und beendet den Prozess, damit danach
ein anderes Modell trainiert werden kann.

## Nach Neustart weitertrainieren

```powershell
aion train --resume checkpoints/latest.pt --device auto --steps 20000
```

Nur einen Teil einer grossen Trainingsdatei nutzen:

```powershell
aion train --data data/research_corpus.txt --data-start-char 200000 --data-max-chars 200000 --device auto --steps 500
```

## Prompting

```powershell
aion generate --checkpoint checkpoints/latest.pt --prompt "Kuenstliche Intelligenz ist" --device auto
aion generate --checkpoint checkpoints/latest.pt --prompt "Kuenstliche Intelligenz ist" --device auto+cpu --cpu-offload-layers 1
aion export-openvino --checkpoint checkpoints/latest.pt
aion generate --backend openvino --openvino-device AUTO --checkpoint checkpoints/latest.pt --prompt "Kuenstliche Intelligenz ist"
aion generate --backend openvino --openvino-device CPU --checkpoint checkpoints/latest.pt --prompt "Kuenstliche Intelligenz ist"
aion generate --checkpoint checkpoints/latest.pt --prompt "Loese die Aufgabe Schritt fuer Schritt." --reasoning-mode --max-new-tokens 512
aion generate --checkpoint checkpoints/latest.pt --prompt "Beantworte direkt und sachlich." --temperature 0.6 --top-p 0.95
aion generate --checkpoint checkpoints/latest.pt --prompt "Definiere KI in einem Satz." --decoding-strategy greedy --temperature 0
aion generate --checkpoint checkpoints/latest.pt --prompt "Schreibe drei Varianten." --decoding-strategy sample --temperature 0.8 --top-p 0.95
aion generate --checkpoint checkpoints/latest.pt --prompt "Fasse die Quelle zusammen." --decoding-strategy beam --num-beams 3 --temperature 0
aion generate --checkpoint checkpoints/latest.pt --prompt "Was steht in den Quellen?" --context-file docs/FAIRNESS_UND_OFFENE_ANTWORTEN.md --strict-grounding --grounding-max-chars 16000
aion generate --checkpoint checkpoints/latest.pt --prompt "Was steht in den Quellen?" --context-file docs/FAIRNESS_UND_OFFENE_ANTWORTEN.md --strict-grounding --json-output
```

## Lokaler OpenAI-kompatibler Server

```powershell
aion serve-openai --checkpoint models\test\checkpoints\latest.pt --model-name aion-test --host 127.0.0.1 --port 8000 --device auto
```

Der Server stellt `/health`, `/v1/models`, `/v1/completions` und
`/v1/chat/completions` bereit. Er nutzt denselben Torch/OpenVINO-Promptingpfad
wie `aion generate`; `--backend openvino --openvino-device CPU` ist ebenfalls
moeglich. Das ist eine lokale Aion-API-Schicht, kein vLLM-Ersatz: PagedAttention,
Continuous Batching, Prefix Cache und echtes Token-Streaming bleiben Roadmap.

Minimales Completion-Beispiel:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/v1/completions -Method Post -ContentType "application/json" -Body '{"model":"aion-test","prompt":"Kuenstliche Intelligenz ist","max_tokens":40,"temperature":0.8}'
```

Minimales Chat-Beispiel:

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/v1/chat/completions -Method Post -ContentType "application/json" -Body '{"model":"aion-test","messages":[{"role":"user","content":"Sag kurz hallo."}],"max_tokens":40}'
```

`--openvino-device NPU` ist vorgesehen und wird klar geprueft. Bei aktuellen
Sparse-MoE-Checkpoints kann die NPU-Kompilierung noch scheitern; dann meldet
Aion den Grund und du nutzt fuer dieses Modell `CPU`, `GPU` oder PyTorch
`xpu`/`cpu`.

`--strict-grounding` zwingt das Prompt-Template dazu, fehlendes Wissen mit `Ich weiss es nicht.` zu beantworten, statt Luecken zu erfinden.
Ohne `--context-file` ist das erwartete Verhalten bei `--strict-grounding` direkt `Ich weiss es nicht.`;
fuer freies Prompting den Schalter weglassen oder in der GUI `Striktes Grounding` deaktiviert lassen.
`--json-output` fordert ein JSON-Objekt mit `answer`, `confidence` und `unknown` an und normalisiert die finale Ausgabe zu gueltigem JSON. Das ist fuer Tools und Tests praktisch, ersetzt aber keine gute Quellenlage.
`--decoding-strategy auto|greedy|sample|beam` steuert die Token-Auswahl. `auto` nutzt Beam Search, wenn `--num-beams > 1` gesetzt ist, Greedy bei Temperatur 0 und sonst Sampling. Greedy ist deterministisch, Sampling ist variabler, Beam Search verfolgt mehrere Kandidaten und ist fuer quellgebundene Zusammenfassungen oft passender. `--num-beams` muss fuer Beam Search mindestens 2 sein.

## GUI

```powershell
aion gui
python start_gui.py
```

Ohne VS/Terminal kann die GUI per Doppelklick auf `Start_KI_GUI.bat` im Projektordner gestartet werden.
Die Batchdatei nutzt die lokale Runtime im Projektordner und repariert fehlende
Aion-Projektpakete bei Bedarf ohne Torch/CUDA-Wechsel.

Linux/macOS:

```bash
./Start_KI_GUI.sh
```

## Tests und Codequalitaet

```powershell
python -m pytest
python -m black --check .
python -m black .
python -m ruff check .
python -m ruff check . --fix
python -m mypy
python -c "from aion.gui import AionMainWindow; print('gui import ok')"
```

pre-commit aus dem Git-Root:

```powershell
$env:PRE_COMMIT_HOME = "$PWD\AI\.tmp\pre-commit-cache"
AI\python.bat -m pre_commit install
AI\python.bat -m pre_commit run --all-files
AI\python.bat -m pre_commit autoupdate
```

## Git

```powershell
git status
git add .
git commit -m "Beschreibung der Aenderung"
git log --oneline -5
git diff
```

## Quellen durchsuchen

```powershell
rg "CUDA" ..\_research
rg "fine-tuning" ..\_research
rg "Mistral" ..\_research
```
