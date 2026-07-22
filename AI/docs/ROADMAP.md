# Roadmap

## Phase 1: Stabiles Fundament

- Mini-GPT trainiert auf Beispieltext.
- CPU/GPU-Auswahl funktioniert.
- Checkpoints werden gespeichert.
- Prompting nutzt Temperatur, Top-k und Top-p.
- Sparse MoE mit konfigurierbarer Expertenanzahl ist im Modellkern vorhanden.
- Tests pruefen Tokenizer, Config und Modellformen.

## Phase 2: Bessere Datenpipeline

- BPE-Tokenizer trainieren, speichern und checkpointnah wieder laden ist als optionaler HF-ByteLevel-BPE-Pfad vorhanden; naechster Ausbau: Trainer-Profile und bessere Normalizer aus `ai24`.
- Grosse Textdateien streamen statt komplett in RAM laden.
- Trainings-/Validierungs-Split und Loss-Auswertung.
- TensorBoard- oder MLflow-Logging.

## Phase 3: Skalierung

- Laengerer Kontext.
- Groessere Modellprofile.
- Mixed Precision und optional `torch.compile`.
- Resume-Training und mehrere Checkpoint-Typen.
- Erweiterte Router-Metriken, Expert-Auslastung und spaeter Expert Parallelism.
- Speicherschonende Modi weiter ausbauen: Activation Checkpointing, Gradient Accumulation, Offloading.
- Hybrid-Offload messen und spaeter durch robustere Sharding-/Parallelismus-Strategien ergaenzen.
- Langkontext-Roadmap umsetzen: Retrieval, RoPE, effiziente Attention und KV-Cache-Management.
- Multi-Token Prediction auswerten und spaeter von Zusatz-Loss zu eigenem Modul weiterentwickeln.

## Phase 4: Chat-Verhalten

- Instruktionsdaten.
- Chat-Templates.
- Evaluation mit festen Prompts.
- Spaeter Distillation/RL/GRPO.
- Striktes Grounding, Nichtwissen-Antworten und Fairness-Evaluation als feste Tests.

## Phase 5: Multimodal

- Bild-Input ueber separaten Vision Encoder.
- Audio-Input zuerst ueber stabile Transkription, spaeter ueber Audio-Encoder.
- Video-Input ueber Frame-Sampling, Bildencoder und zeitliche Zusammenfassung.
- Output-Modalitaeten zuerst als Tool-Pipelines, nicht als ungetestete Monolithen.
