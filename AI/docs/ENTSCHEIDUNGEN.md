# Entscheidungen nach der Recherche

- Das Projekt startet mit einem kleinen Decoder-only-Transformer statt mit einem grossen DeepSeek-Klon.
- Der Transformer nutzt sparse MoE im Feed-Forward-Teil, inklusive Shared Experts und Router-Regularisierung, aber klein und lokal testbar statt als riesige Produktionsarchitektur.
- CPU und GPU laufen ueber denselben PyTorch-Codepfad; `--device auto` bevorzugt CUDA, dann XPU und faellt auf CPU zurueck.
- CPU/GPU gemeinsam wird als Hybrid-Offload umgesetzt: `+cpu` legt definierte Modellteile auf CPU, ist aber kein voller Multi-GPU-/Tensor-Parallelismus.
- Die GUI nutzt PySide6/Qt, weil Qt fuer eine langfristig professionelle Desktop-App besser skalierbar ist. Das Modelltraining selbst laeuft in PyTorch auf CPU, CUDA oder XPU.
- Aion nutzt einen trainierten Hugging-Face-ByteLevel-BPE-Tokenizer als einzigen Standard. Neues Training erwartet `tokenizers/aion_bpe.json`, kopiert `tokenizer.json` neben die Checkpoints und setzt Resume/Prompting/OpenVINO nur mit passendem Tokenizer-Sidecar fort.
- Git trackt Code, Tests, Konfiguration und Recherche. Rohdaten und Checkpoints bleiben ausserhalb von Git.
- GRPO/RL wird erst eingeplant, wenn Pretraining, Evaluation und ein Reward-Signal stabil sind.
