# Aktivitaets-Logs

Jede Aion-GUI-Sitzung und jeder direkte CLI-Aufruf schreibt eine JSONL-Datei nach
`AI/logs/`. Eine Zeile entspricht einem Ereignis mit UTC-Zeitstempel, Komponente
und Details. Der Ordner ist absichtlich in Git ignoriert.

Die GUI protokolliert Tabwechsel, Buttons, Checkboxen, endgueltig uebernommene
Feldwerte, gestartete Unterprozesse, deren sichtbare Konsolenausgabe sowie
Prozessende oder Fehler. Direkte CLI-Aufrufe protokollieren den gewaehlten
Befehl und spiegeln Standardausgabe und Standardfehler.

Dateien heissen `aion_gui_*.jsonl` oder `aion_cli_*.jsonl`. Beim Start einer
neuen Sitzung behaelt Aion hoechstens 100 eigene `aion_*.jsonl`-Dateien und
entfernt nur die aeltesten davon. Andere Dateien im Ordner bleiben unberuehrt.

Werte von Feldern oder Kommandooptionen mit Namen wie `token`, `password`,
`secret`, `api_key` oder `bearer` erscheinen als `[redacted]`. Pfade,
Konfigurationen, Prompts, Modellantworten und andere normale Eingaben werden
lokal protokolliert. Die Logs koennen daher vertrauliche Inhalte enthalten und
sollten nicht ungeprueft weitergegeben werden.
