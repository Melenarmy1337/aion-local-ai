# Sparse Mixture-of-Experts Architektur

Stand: 2026-07-02

Aion nutzt jetzt standardmaessig eine kleine sparse Mixture-of-Experts-Variante im Feed-Forward-Teil der Transformer-Blocks. Das ist kein grosser DeepSeek- oder Mixtral-Nachbau, sondern eine lokal trainierbare Startversion nach demselben Prinzip: mehr Parameter bereitstellen, aber pro Token nur wenige Experten aktivieren.

## Quellenlage

Die lokale Recherchebasis enthaelt besonders relevante MoE-Quellen:

- `ds11` DeepSeekMoE: Expertenspezialisierung, feinere Expertenaufteilung und gemeinsame Experten fuer allgemeines Wissen.
- `ds04` DeepSeek-V3: moderne Effizienzarchitektur mit sparsamer Aktivierung als Skalierungsidee.
- `ds05` DeepSeek-V2: klare Trennung zwischen Gesamtparametern und pro Token aktivierten Parametern; DeepSeek-V2 nennt 236B Gesamtparameter und 21B aktivierte Parameter pro Token.
- `lab28` Mistral Mixtral: decoder-only Sparse-MoE, bei dem ein Router pro Token zwei Experten auswaehlt.
- Switch-Transformer-Praxis: Router-Z-Loss stabilisiert Router-Logits und verhindert zu grosse Routing-Werte.
- `ai57` NVIDIA Megatron Bridge DeepSeek V2: DeepSeek-V2 trennt Gesamtparameter und aktivierte Parameter pro Token, nutzt routed/shared Experts, Multi-Head Latent Attention zur KV-Cache-Reduktion und skaliert grosse MoE-Modelle mit Expert Parallelism.
- Universitaets- und PyTorch-Quellen: erst kleine, testbare Modelle bauen, dann messen und skalieren.

Aktuell erneut gepruefte externe Quellen:

- Mixtral of Experts: `https://huggingface.co/papers/2401.04088`
- DeepSeekMoE: `https://huggingface.co/papers/2401.06066`
- DeepSeek-V3: `https://github.com/deepseek-ai/DeepSeek-V3`
- Shared Experts und normalisierte Gates: `https://huggingface.co/papers/2505.10860`

## Umsetzung im Code

Datei: `src/aion/model.py`

- `SparseMixtureOfExperts` ersetzt in MoE-Layern den normalen MLP/Feed-Forward-Block.
- Der Router ist eine lineare Projektion von `embed_dim` auf `num_experts`.
- Pro Token werden per `torch.topk` nur `experts_per_token` Experten ausgewaehlt.
- Die ausgewaehlten Expertenausgaben werden gewichtet addiert.
- Nicht ausgewaehlte Experten bleiben fuer dieses Token inaktiv.
- Optional aktive Shared Experts laufen fuer jedes Token und sollen gemeinsames Wissen aufnehmen.
- Routed Experts koennen kleiner als Shared Experts sein. Das bildet DeepSeekMoEs Idee der feineren Expertensegmentierung lokal nach.
- Ein kleiner Router-Hilfsverlust foerdert eine gleichmaessigere Expertennutzung.
- Ein separater Router-Z-Loss bestraft sehr grosse Router-Logits.
- Das Training loggt MoE-Metriken: Layerzahl, Expertenauslastung, groesster Expertenanteil, Balance-Loss und Z-Loss.
- Das Training loggt jetzt `params_total`, `params_active_token` und `params_active_share`, damit die sparsamen aktiven Parameter pro Token sichtbar sind.
- Das Training loggt zusaetzlich `MoE-Architektur`: Anzahl MoE-Layer, routed/shared Experts pro Layer, aktive routed Experts pro Token, aktive routed Expert-Quote, Expert-Slots und den aktuellen Expert-Parallelism-Status.
- Optionales Multi-Token Prediction trainiert einen zusaetzlichen Zukunftshorizont als kleine DeepSeek-V3-inspirierte Annaeherung.

Das ist bewusst einfach gehalten:

- Ein Prozess und ein Modell; standardmaessig ein Hauptgeraet, optional `+cpu`-Offload.
- Kein echter Expert Parallelism ueber mehrere GPUs. `ep_mode=single_process` ist der aktuelle lokale Modus; `plan_only` ist nur eine Plan-/Validierungsdarstellung fuer spaetere Multi-GPU-Arbeit.
- Keine spezialisierten CUDA-Kernel wie MegaBlocks.
- Dafuer: lesbar, testbar, CPU-faehig und passend zum aktuellen Projektstand.

## Wichtige Parameter

```text
--dense                         MoE deaktivieren und dense MLP nutzen
--num-experts 4                 Anzahl aller Experten
--experts-per-token 2           Anzahl aktiver Experten pro Token
--num-shared-experts 1          Gemeinsame Experten, die jedes Token sehen
--moe-layer-frequency 1         Jeder n-te Transformer-Layer wird ein MoE-Layer
--moe-aux-loss-weight 0.01      Gewicht des Router-Hilfsverlusts
--moe-router-z-loss-weight 0.001 Gewicht des Router-Z-Loss
--expert-hidden-multiplier 4.0  Hidden-Groesse jedes Experten relativ zu embed_dim
--routed-expert-hidden-multiplier 1.0 Hidden-Groesse routed Experts relativ zu embed_dim
--shared-expert-hidden-multiplier 4.0 Hidden-Groesse shared Experts relativ zu embed_dim
--mtp-depth 1                   Multi-Token-Prediction-Horizont; 1 deaktiviert MTP
--mtp-loss-weight 0.0           Gewicht des optionalen MTP-Zusatzverlusts
```

Beispiel:

```powershell
aion train --device auto --data data/sample.txt --steps 1000 --num-experts 8 --experts-per-token 2 --num-shared-experts 1 --routed-expert-hidden-multiplier 1.0
```

MTP-Testlauf:

```powershell
aion train --device cpu --data data/sample.txt --steps 1000 --num-experts 4 --experts-per-token 2 --mtp-depth 3 --mtp-loss-weight 0.2
```

Hinweis: Das ist nicht DeepSeek-V3s grosses separates MTP-Modul. Aion nutzt aktuell einen kleinen Zusatz-Loss auf denselben Logits, damit der Effekt lokal testbar bleibt.

Dense Vergleichslauf:

```powershell
aion train --device cpu --data data/sample.txt --steps 1000 --dense
```

## CPU/GPU-Verhalten

MoE nutzt denselben PyTorch-Device-Pfad wie das restliche Modell. Das bedeutet:

- `--device cpu`: Modell, Router und Experten laufen auf CPU.
- `--device cuda`: Modell, Router und Experten laufen auf NVIDIA CUDA, wenn CUDA verfuegbar ist.
- `--device xpu`: Modell, Router und Experten laufen auf Intel XPU, wenn XPU verfuegbar ist.
- `--device auto`: bevorzugt CUDA, dann XPU, dann CPU.
- `--device auto+cpu`, `cuda+cpu` oder `xpu+cpu`: Hauptgeraet ist der Accelerator, Embeddings, Output-Head und eingestellte finale Layer liegen auf CPU.

Der aktuelle lokale Stand nutzt `torch 2.9.1+xpu`; Intel Arc XPU, CPU und `auto+cpu`-Hybrid-Offload sind getestet. CUDA ist vorbereitet, wird aber erst nach Wechsel auf einen CUDA-13-PyTorch-Build aktiv.

## Grenzen und naechste Schritte

Diese MoE-Stufe ist ein sauberer Startpunkt. Fuer deutlich groessere Modelle werden spaeter noetig:

- trainierbarer BPE-Tokenizer statt Byte-Tokenizer,
- Validierungs-Loss und feste Evaluation-Prompts,
- Streaming-Dataset fuer grosse Korpora,
- bessere Router-Metriken im Training,
- Expert Parallelism oder Offloading fuer sehr grosse Experten,
- effizientere MoE-Kernel fuer echte Hochleistung.
