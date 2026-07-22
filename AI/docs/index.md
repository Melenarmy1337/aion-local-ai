# Aion Local AI

Aion ist ein lokales KI-Lernprojekt mit MoE-Modellarchitektur, GPU-/NPU-naher
Diagnose, OpenVINO-Inferenz, GUI-Unterstuetzung und quellengestuetzter
Weiterentwicklung.

Diese MkDocs-Site ist der Markdown-orientierte Einstieg in die Projektdoku.
Sie nutzt Material for MkDocs als Standard-Theme mit Navigation, lokaler Suche,
Code-Copy-Schaltern und heller/dunkler Palette. API-nahe Autodoc-Seiten liegen
getrennt unter `docs/sphinx`.

## Wichtige Einstiege

- [Befehle](BEFEHLE.md): CLI- und GUI-nahe Arbeitsbefehle.
- [Roadmap](ROADMAP.md): aktuelle Projektplanung.
- [Trainingsdaten](TRAININGSDATEN_GUIDE.md): Datenquellen und Vorbereitung.
- [Quellenerkenntnisse](QUELLEN_ERKENNTNISSE.md): kompakte Quelle-zu-Code-Tabelle.
- [Arbeitsliste](QUELLEN_ARBEITSLISTE.md): Queue aller Quellen inklusive PDFs.

## Build

```powershell
.\python.bat -m mkdocs build --strict --config-file mkdocs.yml
```

Lokales Preview:

```powershell
.\python.bat -m mkdocs serve --config-file mkdocs.yml --dev-addr 127.0.0.1:8001
```
