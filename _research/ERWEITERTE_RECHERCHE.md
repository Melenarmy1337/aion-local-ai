# Erweiterte Recherche: Firmen, Universitaeten, Frameworks

Stand: 2026-05-12

Zusatz zur ersten Quellenbasis. Es wurden 60 weitere Quellen vorbereitet und 55 lokal heruntergeladen.

## Abgedeckte Gruppen

- Google/DeepMind: JAX, Flax, MaxText, T5X, AI Principles, Gemini-Umfeld
- Microsoft: DeepSpeed, ONNX Runtime, Semantic Kernel, Responsible AI
- Meta: Llama, Llama Cookbook, torchtune, fairseq, FSDP
- Anthropic: Prompt Engineering, MCP, Transformer Circuits, Constitutional AI
- Mistral: Docs, Fine-Tuning, mistral-inference, Mixtral
- OpenAI: Triton, Cookbook, Evals, Spinning Up
- NVIDIA: CUDA, RTX 5070, NVML, NCCL, PyTorch Container, Windows CUDA Setup
- Universitaeten: Stanford CS336/CS224N/CS229, MIT 6.S191, CMU 11-785, Berkeley CS285, Cornell CS4782, Harvard Annotated Transformer
- Python-Frontends: Dear PyGui, PySide6/Qt, Streamlit, Gradio, NiceGUI, Textual, Flet, Dash, Panel, Taipy

Die maschinenlesbare Liste liegt in `_research/additional_sources_manifest.json`.
Die Downloads liegen in `_research/downloaded_sources_extra/`.

## Konsequenzen fuer Aion

- Gute Modelle brauchen saubere Datenpipeline, stabile Trainingsschleife, Evaluation und Skalierung.
- DeepSpeed/FSDP/Offloading sind spaetere Themen; fuer den Mini-GPT ist robuste Ein-Geraet-Steuerung wichtiger.
- Fine-Tuning sollte spaeter JSONL-Daten, Validierungsdaten, Job-Status und reproduzierbare Checkpoints nutzen.
- MCP und Tool-Kontext sind interessant, aber sicherheitskritisch und gehoeren erst spaeter in eine isolierte Tool-Schicht.
- NVIDIA/NVML/CUDA-Quellen sind wichtig fuer RTX-Setups, VRAM-Monitoring und spaetere GPU-Metriken.
- Dear PyGui bleibt kurzfristig passend; PySide6 ist der Kandidat fuer eine spaetere professionellere Desktop-App.

## Direkt umgesetzt

- Training kann pausieren, fortsetzen und sauber stoppen.
- Checkpoints werden bei Stop, Pause und `Ctrl+C` gespeichert.
- CPU/CUDA/XPU-Auswahl ist per CLI und GUI sichtbar.
- RAM-, VRAM- und Auslastungsregler sind dokumentiert und technisch eingebaut.
- Frontend-Frameworks sind separat verglichen.

## Technische Grenze

Ein echtes "GPU maximal 60 Prozent" gibt PyTorch nicht direkt her. Aion kann durchschnittliche Last drosseln, indem es zwischen Steps wartet oder Steps pro Minute begrenzt. VRAM kann fuer CUDA pro Prozess begrenzt werden.
