# Trainingsdaten Guide

Stand: 2026-05-20

Diese Datei beantwortet die Grundfrage: Was darf in Aion trainiert werden, in
welcher Form, wie kommen Daten hinein und wie trainiert man nur einen Ausschnitt?

## Kurzantwort

Nicht einfach alles blind reinpacken. Ein Sprachmodell lernt Muster aus den
Daten. Schlechte, doppelte, kaputte, rassistische, personenbezogene oder
rechtlich problematische Daten machen das Modell schlechter und riskanter.

Der saubere Ablauf ist:

1. Rohdaten herunterladen oder lokal sammeln.
2. Rohdaten mit `aion prepare-sources` bereinigen, filtern und reporten.
3. Den erzeugten Korpus trainieren.
4. Checkpoints, Logs und Reports aufbewahren.

## Gute Daten

Gute Trainingsdaten sind fachlich richtig, UTF-8-lesbar, quellenklar,
thematisch passend, rechtlich nutzbar, nicht privat personenbezogen, nicht nur
Duplikate und breit genug, damit das Modell keine diskriminierenden Muster
lernt. Bei Code muessen Einrueckung, Syntax und Dateityp stimmen.

Fuer Aion sind besonders wertvoll:

- saubere technische Dokumentation,
- wissenschaftliche Paper und gute Buecher,
- gepruefte eigene Notizen,
- hochwertige Frage-Antwort-Paare,
- guter Python-/ML-/GUI-Code,
- Fairness-, Bias- und Evaluationsquellen,
- eigene Projektdateien, wenn das Modell beim Programmieren helfen soll.

## Schlechte Daten

Schlechte Trainingsdaten sind zufaellige Webseiten ohne Bereinigung,
Redirect-HTML, Login-Seiten, Cookie-Banner, kaputte PDFs, Forenmuell ohne
Qualitaetskontrolle, private Personeninformationen, Code mit Syntaxfehlern und
Daten mit unklarer Lizenz.

## Formate

`aion prepare-sources` akzeptiert lokale Dateien und Ordner. Unterstuetzt sind
unter anderem:

- Text: `.txt`, `.text`, `.md`, `.rst`
- Web: `.html`, `.htm`
- PDF: `.pdf`
- Code: `.py`, `.js`, `.ts`, `.tsx`, `.json`, `.toml`, `.yaml`, `.rs`, `.go`,
  `.java`, `.cpp`, `.c`, `.h`, `.sh`, `.sql`

Die Trainingsdatei selbst ist am Ende eine normale UTF-8-Textdatei, zum Beispiel
`data/research_corpus.txt`, `data/pdf_corpus.txt`, `data/code_corpus.txt` oder
`data/huggingface_dataset.txt`.

## Lokale Quellen vorbereiten

```powershell
cd AI
.\aion.bat prepare-sources --input ..\_research --output data/research_corpus.txt --min-quality-score 0.35 --report-output data/research_corpus_report.md
```

Nur PDFs:

```powershell
.\aion.bat prepare-sources --input "..\_research\pdf_quellen\pdfs" --output data/pdf_corpus.txt --report-output data/pdf_corpus_report.md
```

Nur Code mit Fill-in-the-Middle-Beispielen:

```powershell
.\aion.bat prepare-sources --input src --output data/code_corpus.txt --extensions .py --min-quality-score 0.20 --fim-rate 0.50 --report-output data/code_corpus_report.md
```

Nur die ersten 50 passenden Dateien:

```powershell
.\aion.bat prepare-sources --input ..\_research --output data/test_corpus.txt --max-files 50
```

## Hugging-Face-Datasets herunterladen

Ohne Token, fuer oeffentliche Datasets:

```powershell
.\aion.bat download-hf-dataset Salesforce/wikitext --config wikitext-2-raw-v1 --split train --text-columns text --max-rows 1000 --output data/hf_wikitext_sample.txt
```

Gute Beispielquellen fuer den Start:

| Zweck | Dataset | Config | Split | Spalten | Hinweis |
| --- | --- | --- | --- | --- | --- |
| schneller Smoke-Test | `Salesforce/wikitext` | `wikitext-2-raw-v1` | `train` | `text` | klein, sauber, gut zum Pruefen der Pipeline |
| einfache Sprache | `roneneldan/TinyStories` | leer | `train` | `text` | kurze Geschichten, gut fuer Mini-Modelle |
| allgemeiner Webtext | `HuggingFaceFW/fineweb-edu` | `sample-10BT` | `train` | `text` | Bildungsfokus, per Streaming und Zeilenlimit laden |
| Dialog/SFT | `HuggingFaceH4/ultrachat_200k` | leer | `train_sft` | `messages` | Dialogstruktur, danach immer bereinigen |
| Deutsch | `wikimedia/wikipedia` | `20231101.de` | `train` | `text` | deutsche Wikipedia, fuer groessere Tests begrenzen |

Die GUI enthaelt inzwischen mehr als 100 kuratierte Presets aus wichtigen
Hugging-Face-Bereichen: Pretraining, Wikipedia, Deutsch/Multilingual,
Instruction/Chat, Preference/Safety, Mathematik, QA, Summarization, Code,
GLUE/Klassifikation und Fairness-Benchmarks. Die Presets setzen Dataset-ID,
Config, Split, Textspalten, Streaming, Startlimit und Output-Datei automatisch.
Das ist eine Starthilfe, ersetzt aber keine Lizenz-, Qualitaets- und
Bias-Pruefung.

Mit Token ueber Umgebungsvariable:

```powershell
$env:HF_TOKEN="hf_..."
.\aion.bat download-hf-dataset owner/private-dataset --split train --text-columns text --max-rows 1000 --output data/private_sample.txt
```

Mit anderem Token-Namen:

```powershell
$env:MY_HF_TOKEN="hf_..."
.\aion.bat download-hf-dataset owner/private-dataset --split train --token-env MY_HF_TOKEN --output data/private_sample.txt
```

Fuer grosse Datasets kann Streaming genutzt werden:

```powershell
.\aion.bat download-hf-dataset HuggingFaceFW/fineweb-edu --split train --streaming --text-columns text --max-rows 10000 --output data/fineweb_edu_sample.txt
.\aion.bat download-hf-dataset HuggingFaceFW/fineweb-edu --config sample-10BT --split train --streaming --text-columns text --shuffle-buffer 10000 --shuffle-seed 2026 --skip-rows 1000 --max-rows 10000 --output data/fineweb_edu_sample.txt
.\aion.bat download-hf-dataset json --data-files "..\_research\raw\*.jsonl.gz" --split train --streaming --text-columns text --max-rows 10000 --output data/local_jsonl_stream_sample.txt
.\aion.bat download-hf-dataset json --data-files "train=train.jsonl;validation=valid.jsonl" --split train --field data --text-columns text --output data/json_field_train.txt
```

Bei Streaming iteriert Aion die Beispiele, statt das ganze Dataset zuerst lokal
zu materialisieren. Der Export schreibt direkt in die Output-Datei und sammelt
nicht alle Beispiele im RAM. `--shuffle-buffer` mischt mit begrenztem Puffer,
`--shuffle-seed` macht die Auswahl reproduzierbarer, `--skip-rows` springt an
einen spaeteren Abschnitt und `--max-rows` entspricht einem kleinen
`take(...)`-Ausschnitt fuer schnelle Tests. Mit `--data-files` koennen lokale
JSONL/JSONL.GZ-Sammlungen ueber den HF-`json`-Loader gestreamt werden, ohne sie
vorher in Arrow umzuwandeln. `--data-files` kann auch Split-Mappings wie
`train=train.jsonl;validation=valid.jsonl` oder JSON-Mappings aufnehmen.
`--data-dir` begrenzt Hub-Datasets auf einen Unterordner, `--revision` pinnt
Branch/Tag/Commit und `--field` liest JSON-Beispiele aus einem Top-Level-Feld
wie `data`.

Danach trotzdem bereinigen:

```powershell
.\aion.bat prepare-sources --input data/hf_wikitext_sample.txt --output data/hf_clean.txt --report-output data/hf_clean_report.md
```

## Standard-BPE-Tokenizer trainieren

Aion nutzt als Standard einen trainierten Hugging-Face-ByteLevel-BPE-Tokenizer.
Nach der Quellenbereinigung muss deshalb zuerst `tokenizers/aion_bpe.json`
erstellt werden:

```powershell
.\aion.bat train-tokenizer --input data/hf_clean.txt --output tokenizers/aion_bpe.json --vocab-size 32000 --min-frequency 2 --max-token-length 64
.\aion.bat inspect-tokenizer --tokenizer tokenizers/aion_bpe.json --input data/hf_clean.txt --max-chars-per-file 100000 --rare-segment-limit 10
.\aion.bat train --data data/hf_clean.txt --device auto --steps 1000
```

Aion nutzt dabei ByteLevel-BPE mit den Spezialtokens `[PAD]`, `[BOS]`, `[EOS]`
und `[UNK]`. Das vollstaendige ByteLevel-Alphabet deckt beliebigen UTF-8-Text
ab, und `--max-token-length` schuetzt das Vokabular vor langen
Wiederholungsmustern. `--limit-alphabet` sollte fuer Aion normalerweise bei
0 bleiben; ein gesetzter Wert unter 256 wird blockiert, weil ByteLevel-BPE sonst
nicht mehr alle Bytes abdeckt. Beim Training wird der Tokenizer in den Checkpointordner
kopiert, damit Resume, Prompting und OpenVINO-Export spaeter dasselbe
Vokabular nutzen.
Wichtig: Einen vorhandenen Checkpoint nicht heimlich mit einem anderen
Tokenizer fortsetzen. Aion prueft deshalb die Vokabulargroesse und bricht bei
Mismatch ab. Checkpoints ohne Standard-Tokenizer-Sidecar werden nicht mehr
automatisch fortgesetzt.

`inspect-tokenizer` analysiert rohe UTF-8-Textproben ohne sie zu veraendern. Es
meldet die Zahl der Zeichen und Tokens, Tokens pro Zeichen, UNK-Tokens und ob
die Probe nach Encode/Decode exakt wiederhergestellt wird. Der Standard von
100.000 Zeichen pro Datei ist eine RAM-schonende Stichprobe; mit `--output`
kannst du den Messwert als JSON speichern. Seit der ai40-Iteration meldet der
Report auch stark fragmentierte Segmente: seltene Woerter, Namen, Komposita,
Lehnwoerter oder Unicode-Faelle, die in besonders viele Subword-Tokens
zerfallen. `--rare-segment-limit 0` schaltet diese Liste aus,
`--rare-segment-max-chars` begrenzt die Vorschau. Ein UNK-freier Roundtrip
prueft nur die Tokenisierungsabdeckung, nicht die spaetere Antwortqualitaet des
Modells.

Hinweise zu Hugging Face auf Windows:

- Ohne `HF_TOKEN` sind oeffentliche Downloads erlaubt, aber langsamer und mit
  niedrigerem Rate-Limit. Das ist kein Fehler.
- Die Windows-Symlink-Warnung des HF-Caches ist nicht kritisch. Ohne Developer
  Mode oder Adminrechte nutzt Hugging Face mehr Speicher, aber der Download
  funktioniert weiter. Die GUI unterdrueckt diese Warnung in neu gestarteten
  Prozessen.

## Von anderen Webseiten herunterladen

```powershell
.\aion.bat download-url "https://example.com/page.html" --output ..\_research\downloaded_sources\manual\page.html
```

Mit Bearer Token aus einer Umgebungsvariable:

```powershell
$env:WEB_TOKEN="..."
.\aion.bat download-url "https://example.com/private.txt" --bearer-token-env WEB_TOKEN --output ..\_research\downloaded_sources\manual\private.txt
```

Danach wieder bereinigen:

```powershell
.\aion.bat prepare-sources --input ..\_research\downloaded_sources\manual --output data/manual_web_corpus.txt --report-output data/manual_web_report.md
```

## Training starten

CPU/XPU/CUDA automatisch:

```powershell
.\aion.bat train --data data/research_corpus.txt --device auto --steps 1000 --num-experts 4 --experts-per-token 2
```

Speichersparend:

```powershell
.\aion.bat train --data data/research_corpus.txt --device auto+cpu --cpu-offload-layers 1 --batch-size 1 --gradient-accumulation-steps 8 --steps 5000
```

Hinweis: `--gradient-checkpointing` wird bei Sparse MoE automatisch
deaktiviert, weil dynamisches Expert-Routing beim Recompute andere Tensorformen
erzeugen kann. Fuer Sparse MoE speicherst du stabiler mit kleinerer Batch Size,
kleinerer Kontextlaenge, CPU-Offload und Gradient Accumulation. Fuer dense
Modelle ohne MoE kann Activation Checkpointing weiter genutzt werden.

Mit Validierungsdatei:

```powershell
.\aion.bat train --data data/train.txt --eval-data data/validation.txt --eval-every 100 --eval-batches 4 --device auto --steps 5000
```

Die Validierungsdatei wird nicht zum Optimizer-Update benutzt. Aion setzt das
Modell fuer diese Batches auf `eval()`, nutzt `torch.no_grad()` und loggt
`eval_loss=... eval_ppl=...`. `eval_ppl` ist die Perplexity aus
`exp(eval_loss)` und macht Causal-LM-Fortschritt anschaulicher. So sieht man
frueher, ob das Modell nur die Trainingsdatei auswendig lernt oder ob der Loss
und die Perplexity auf getrennten Daten ebenfalls sinken.

HF-artige volle Kontext-Chunks statt maximal ueberlappender Sliding-Windows:

```powershell
.\aion.bat train --data data/research_corpus.txt --device auto --context-length 128 --data-stride 0 --steps 1000
```

`--data-stride` steuert den Token-Abstand zwischen zwei Trainingsfenstern.
Der Standard `1` nutzt jedes moegliche Fenster und erzeugt dadurch sehr viele
ueberlappende Bloecke. Das ist fuer kleine Testdateien datenreich. `0` bedeutet
Kontextlaenge: Bei `--context-length 128` startet das naechste Fenster 128
Tokens spaeter. Das passt zum Hugging-Face-Course-Muster mit vollen Chunks,
spart bei grossen Korpora viele Duplikate und verwirft zu kurze Rest-Chunks am
Dateiende. Positive Werte wie `64` erlauben bewusst teilweise Ueberlappung.

Nur einen Ausschnitt der Trainingsdatei nutzen:

```powershell
.\aion.bat train --data data/research_corpus.txt --data-start-char 0 --data-max-chars 200000 --device auto --steps 500
```

Einen spaeteren Ausschnitt nutzen:

```powershell
.\aion.bat train --data data/research_corpus.txt --data-start-char 200000 --data-max-chars 200000 --device auto --steps 500
```

Grosse `.txt`-Dateien muessen nicht mehr komplett in den RAM geladen werden,
wenn du ohne `--data-max-chars` bei Zeichen 0 startest. Aion nutzt dann einen
blockweisen Byte-Dataset-Modus und verteilt die Sequenzfenster ohne grosse
Shuffle-Liste. Fuer reproduzierbare kleinere Experimente bleibt ein
begrenzter Ausschnitt mit `--data-max-chars` trotzdem sinnvoll.

Nach Pause oder Neustart weitertrainieren:

```powershell
.\aion.bat train --resume checkpoints/latest.pt --data data/research_corpus.txt --device auto --steps 10000
```

## Wie viel Daten?

Fuer schnelle Tests reichen 10 KB bis 1 MB, wenige Steps, kleine Kontextlaenge
und `--max-files` oder `--data-max-chars`. Fuer ernstere Experimente: mehrere
MB bis GB nur nach Bereinigung, Reports pruefen, Deduplikation und
Qualitaetsfilter streng halten, kleine Laeufe zuerst.

Fuer ein gutes grosses Modell reichen lokale Laptop-Daten und ein kleines
From-Scratch-Modell nicht. Dafuer braucht man sehr grosse, kuratierte Korpora,
starke Evaluation, lange Trainingslaeufe und viel Rechenleistung. Aion ist
aktuell ein lokales Forschungs- und Lernsystem, das sauber ausgebaut wird.

## Fairness und Nichtwissen

Fuer offene Antworten ohne rassistische oder diskriminierende Muster gilt:

- Nicht jede kontroverse Quelle automatisch ausschliessen.
- Bias-, Straf-, Risiko-, Kredit-, Recruiting- und Stereotyp-Kontexte markieren.
- Grounding beim Prompting nutzen, wenn Fakten wichtig sind.
- Lieber `Ich weiss es nicht.` erzwingen, wenn Quellen fehlen.
- Nach jedem groesseren Datenmix Testprompts und Fairness-Evaluationen laufen lassen.

Die Quellenpipeline meldet Fairness-Hinweise im Report, entfernt solche Daten
aber nicht automatisch. Das ist Absicht: Manche Fairnessquellen enthalten genau
diese Woerter, sind aber wichtig, um Diskriminierung zu erkennen.
