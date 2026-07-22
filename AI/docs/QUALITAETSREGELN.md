# Qualitaetsregeln

Dieses Projekt soll langfristig lesbar, testbar und aufraeumbar bleiben. Jede groessere Aenderung folgt deshalb diesen Regeln.

## Vor jeder Code-Aenderung

- Relevante lokale Quellen in `_research` und die bestehende Dokumentation pruefen.
- Bestehende Module lesen, bevor neue Abstraktionen entstehen.
- Kleine, nachvollziehbare Aenderungen statt grosser Misch-Commits.
- Jede Quelleniteration dokumentiert Quelle, extrahierte Infos, Entscheidung,
  Umsetzung in Code/Modell/GUI, Checks und die naechste offene Quelle.

## Code-Stil

- Namen beschreiben die Aufgabe klar: Daten laden, Quellen bereinigen, Training steuern, Text generieren.
- Kommentare erklaeren nur wichtige Entscheidungen oder nicht offensichtliche Logik.
- GUI-Code startet lange Arbeit immer in einem separaten Prozess oder Thread, damit Qt bedienbar bleibt.
- Trainingscode muss Checkpoints, Resume, Pause und Stop respektieren.

## Quellen fuer Training

- Rohquellen werden nicht direkt trainiert.
- Quellen werden erst gesammelt, bereinigt, dedupliziert und in einen vorbereiteten Korpus geschrieben.
- Zu kurze oder offensichtliche Boilerplate-Quellen werden verworfen.
- Redirect-only-HTML wird verworfen und mit Ziel-URL im Report erklaert.
- Der vorbereitete Korpus bleibt reproduzierbar: Eingaben, Ausgabe und Report stehen im Log.

## Tests und Checks

Vor einem Commit sollten diese Befehle laufen:

```powershell
python -m black --check .
python -m ruff check .
python -m mypy
python -m pytest
```

Optional kann derselbe schnelle Vor-Commit-Vertrag aus dem Git-Root ueber
pre-commit laufen:

```powershell
$env:PRE_COMMIT_HOME = "$PWD\AI\.tmp\pre-commit-cache"
AI\python.bat -m pre_commit install
AI\python.bat -m pre_commit run --all-files
```

Bei Hardware-, GUI- oder Trainingsaenderungen zusaetzlich:

```powershell
aion doctor
python -c "from aion.gui import AionMainWindow; print('gui import ok')"
```

## Git

- Code, Tests, Konfiguration, Dokumentation und Recherche-Manifeste werden getrackt.
- `.runtime`, Caches, Backups, Checkpoints und grosse Trainingsdaten bleiben aus Git draussen.
- Jeder Commit beschreibt genau einen sinnvollen Fortschritt.
