# Aion Tokenizer

`aion_bpe.json` ist der Standard-Tokenizer fuer neue Aion-Modelle.

- Typ: Hugging-Face ByteLevel-BPE
- Vokabular: 32.000 Tokens inklusive Spezialtokens
- Spezialtokens: `[PAD]`, `[BOS]`, `[EOS]`, `[UNK]`
- Standardpfad: `tokenizers/aion_bpe.json`
- Kein Legacy-Fallback: Training, Resume, Prompting und OpenVINO erwarten einen passenden Tokenizer.

Erzeugt wurde die aktuelle Version aus den bereinigten lokalen Trainingsdateien:

```powershell
.\aion.bat train-tokenizer `
  --input data\research_quality_cycle.txt `
  --input data\pdf_corpus.txt `
  --input data\wikitext2_sample.txt `
  --output tokenizers\aion_bpe.json `
  --vocab-size 32000 `
  --min-frequency 2 `
  --max-token-length 64 `
  --limit-alphabet 0
```

`--limit-alphabet 0` bedeutet unbegrenzt. Fuer ByteLevel-BPE blockiert Aion
gesetzte Werte unter 256, weil sonst nicht mehr jedes Byte abgedeckt waere.

Wenn du den Tokenizer spaeter neu trainierst, muessen bestehende Modelle weiter
ihren eigenen `models\<id>\checkpoints\tokenizer.json` nutzen. Ein geaenderter
Standard-Tokenizer gilt nur fuer neue Modelle.
