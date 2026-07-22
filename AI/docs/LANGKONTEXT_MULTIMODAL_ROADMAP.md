# Langkontext, Multimodalitaet und Halluzinationskontrolle

Stand: 2026-06-27

Diese Datei trennt das Zielbild vom aktuellen Prototyp. Aion kann heute ein kleines lokales Textmodell trainieren und prompten. Ein echtes 1-Million-Token-Fenster, Video/Bild/Audio und robuste Halluzinationskontrolle sind mehrstufige Forschungs- und Engineering-Aufgaben.

## Aktueller Stand

- Text-only Mini-GPT mit optionalem Sparse-MoE.
- Kontextlaenge im Training ist konfigurierbar, aber durch Attention-Speicher, Datenmenge und lokale Hardware praktisch begrenzt. Neue Modelle nutzen Rotary Position Embedding; alte Checkpoints mit gelernter Positions-Tabelle bleiben ladbar.
- Aion schaetzt jetzt klassische KV-Cache-Speicherlast nach Kontext, Batch und dtype. Das ist die Vergleichsbasis fuer spaetere MLA-, Paged-KV- oder Offload-Schritte.
- Prompting kann Kontextdateien einbinden und im strikten Modus fehlende Antworten mit `Ich weiss es nicht.` markieren.
- Reasoning-Modus ist umschaltbar und setzt R1-naehere Sampling-Defaults plus `<think>`-Prefix.

## Ziel: Bis zu 1 Mio. Tokens

Ein 1-Million-Token-Kontext ist mit normaler quadratischer Attention nicht realistisch auf einer einzelnen Consumer-GPU. Der Weg dorthin braucht mehrere Techniken:

- Retrieval-Augmented Generation: relevante Quellenstuecke suchen, statt alles voll in den Prompt zu packen.
- Chunking und Hierarchie: lange Dokumente in Abschnitte, Zusammenfassungen und Belegstellen zerlegen.
- RoPE/Positions-Strategie: Rotary Embeddings sind fuer neue Modelle aktiv; spaeter bleiben RoPE-Scaling, Interpolation oder andere Langkontext-Positionsmethoden zu pruefen.
- Effiziente Attention: FlashAttention, Sliding Window, Sparse/Block Attention oder lineare Attention-Varianten pruefen.
- KV-Cache-Management: klassische Cache-Kosten messen, danach Paged KV, KV-Offloading und MLA-aehnliche Kompression pruefen.
- Evaluation: Langkontext-Tests mit Needle-in-a-Haystack, Quellenzitaten und Widerspruchsfragen.
- Multi-Token Prediction: als Trainingsexperiment beobachten; fuer Inferenzbeschleunigung waere spaeter ein eigenes Modul oder spekulatives Decoding noetig.

## Ziel: Video, Bild und Audio

Multimodalitaet sollte modular entstehen, nicht direkt in das kleine Textmodell gepresst werden:

- Bild-Input: Vision Encoder mit Projektion in den Text-Tokenraum.
- Audio-Input: Speech Encoder oder Transkription als erster stabiler Schritt.
- Video-Input: Frame-Sampling plus Bildencoder und zeitliche Zusammenfassung.
- Bild/Audio/Video-Output: zunaechst Tool- oder Pipeline-Anbindung, spaeter eigene Decoder nur mit passender Daten- und Rechenbasis.
- Datenkontrolle: Lizenzen, Qualitaet, Duplikate und Bias bei Multimodal-Daten gesondert pruefen.

## Halluzination vermeiden

Das Projektziel ist: lieber `Ich weiss es nicht.` als erfundene Antworten.

- Striktes Grounding fuer quellenbasierte Antworten.
- Quellenreports und Fairness-Hinweise vor dem Training.
- Evaluationsfragen mit bekannter Antwort und bewussten Fallen.
- Unsicherheitsmodus: Antworten muessen zwischen belegten Aussagen, Schlussfolgerungen und Nichtwissen trennen.
- Keine blinde Uebernahme von diskriminierenden Mustern aus Trainingsdaten.

## Naechste technische Schritte

1. Retrieval-Index fuer vorbereitete Quellen bauen.
2. Trainierbaren BPE-Tokenizer einfuehren.
3. RoPE-Scaling oder Interpolation fuer groessere Kontexte experimentell pruefen.
4. Streaming-Dataset fuer grosse Korpora bauen.
5. Multimodal-Adapter als separates Experiment planen.
