# PySide6 / Qt Synthese

Recherche-Datum: 2026-05-12

Diese Notizen fassen die heruntergeladenen PySide6/Qt-Quellen fuer den Aion-Umbau zusammen. Die lokalen HTML-Quellen liegen in `_research/pyside6_qt_sources`, das Manifest in `_research/pyside6_qt_sources_manifest.json`.

## Zentrale Erkenntnisse

- `QMainWindow` ist die passende Basis fuer eine langfristige Desktop-Anwendung, weil es ein Hauptfenster mit zentralem Widget, Tabs, Menues, Toolbars und Statusbereichen sauber strukturiert.
- `QProcess` ist fuer Aion wichtiger als ein einfacher `subprocess`-Aufruf, weil Training, Quellenaufbereitung und Prompting als eigene Prozesse laufen und ihre Ausgaben live in die GUI gestreamt werden koennen.
- `QFileDialog` deckt die wichtigste Nutzerinteraktion ab: Dateien, Ordner, Checkpoints und Zielkorpora auswaehlen, ohne Pfade manuell tippen zu muessen.
- Signals/Slots bilden die Qt-Verbindungslogik. Buttons, Timer und Prozessereignisse werden darueber an Methoden im Hauptfenster gebunden.
- `QThread` bleibt die naechste Ausbaustufe fuer Aufgaben, die wirklich im GUI-Prozess bleiben muessen. Fuer Training ist `QProcess` aktuell besser, weil ein Absturz oder Stop das Fenster nicht mitreisst.
- `QComboBox`, `QTextEdit`, `QTabWidget`, `QSpinBox` und `QDoubleSpinBox` passen gut fuer Device-Auswahl, Prompting, getrennte Arbeitsbereiche und Ressourcenlimits.

## Umsetzung in Aion

- Die GUI wurde auf `AionMainWindow(QMainWindow)` umgestellt.
- Lange Aufgaben starten ueber `QProcess`.
- Die Oberflaeche hat eigene Tabs fuer Quellen, Training, Benutzung und Status/Logs.
- Quellen koennen in der GUI gesammelt und ueber `aion prepare-sources` bereinigt werden.
- Training respektiert weiterhin Device-Auswahl, CPU-Threads, RAM-Limit, VRAM-Anteil, Pausen und Steps/Minute.
- Logs und Hardwarestatus bleiben sichtbar, waehrend Prozesse laufen.

## Naechste sinnvolle Qt-Schritte

- Statusleiste mit aktivem Prozess, letztem Checkpoint und aktuellem Device.
- Projektdatei fuer wiederverwendbare Trainingskonfigurationen.
- Fortschrittsanzeige aus Trainingslogs.
- Menueeintraege fuer Git-Status, Tests und Quellenindex.
- Spaeter Packaging als Windows-App mit sauberem Icon und Installer.
