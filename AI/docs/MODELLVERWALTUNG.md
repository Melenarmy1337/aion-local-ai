# Modellverwaltung

Stand: 2026-05-21

Aion verwaltet Modelle jetzt getrennt unter `AI/models/`. Dieser Ordner ist
absichtlich nicht in Git, weil dort Checkpoints und lokale Metadaten liegen.

## Grundidee

Jedes Modell bekommt einen eigenen Ordner:

```text
models/
  aion-1/
    checkpoints/latest.pt
    checkpoints/latest.json
    control/pause.flag
    control/stop.flag
  aion-2/
    checkpoints/latest.pt
    checkpoints/latest.json
    control/
  models.json
```

Dadurch ueberschreiben sich Aion 1, Aion 2 und Aion 3 nicht mehr. Jedes Modell
hat eigene Checkpoints und eigene Pause-/Stop-Dateien.

## GUI-Ablauf

1. Tab `Modelle` oeffnen.
2. `Neues Modell` klicken und z.B. `Aion 1` anlegen.
3. Im Tab `Training` im Feld `Modell` das Modell auswaehlen.
4. Training starten.
5. Im Tab `Benutzung` im Feld `Modell` dasselbe oder ein anderes Modell
   auswaehlen und prompten.
6. `Pause speichern` klicken, wenn du zu einem anderen Modell wechseln willst.

Der Tab `Modelle` ist Verwaltung: anlegen, umbenennen, Details ansehen und
archivieren. Die eigentliche Nutz-Auswahl passiert in `Training` und
`Benutzung`, damit man dort direkt sieht, welches Modell gerade trainiert oder
gepromptet wird.

Die GUI setzt aus der Modellwahl automatisch:

- Resume-Checkpoint auf `models/<id>/checkpoints/latest.pt`
- Prompt-Checkpoint auf denselben Pfad
- Control-Ordner auf `models/<id>/control`

`Pause speichern` bedeutet: Aion setzt das Stop-Flag fuer genau dieses Modell.
Der Trainingsprozess schreibt `latest.pt` und beendet sich sauber. Danach kann
ein anderes Modell gestartet werden. Nach PC-Neustart reicht es, im Tab
`Training` das Modell wieder auszuwaehlen und Training zu starten.

## Beispiel mit mehreren Modellen

```text
Aion 1 starten
Pause speichern
Aion 2 starten
Pause speichern
GUI schliessen oder PC neu starten
Aion 2 im Training-Tab auswaehlen und weitertrainieren
Aion 1 im Training-Tab auswaehlen und weitertrainieren
Aion 3 erstellen und starten
```

Beim Fortsetzen interpretiert die GUI `Steps` als Schritte fuer diesen Start.
Wenn Aion 1 bei Step 500 pausiert wurde und im Feld `Steps` 500 steht, startet
die GUI den Trainingsprozess mit Ziel-Step 1000.

## Metadaten

`models/models.json` speichert pro Modell:

- Name und ID
- Modellordner, Checkpoint-Ordner und Control-Ordner
- erstellt am
- erster Start
- letzter Start
- letzter Abschluss
- letzter Checkpoint
- letzter Step
- letzter Loss
- Anzahl Trainingslaeufe
- Status: `neu`, `training`, `pausiert`, `fertig`, `fehler` oder `archiviert`

`checkpoints/latest.json` ist eine leichte Sidecar-Datei neben dem grossen
`latest.pt`. Sie macht den letzten Step und Loss lesbar, ohne den grossen
PyTorch-Checkpoint in der GUI laden zu muessen.

## Archivieren

`Archivieren` entfernt ein Modell aus der aktiven Liste und verschiebt seinen
Ordner nach `models/_archiviert/<id>-<zeitstempel>`. Checkpoints bleiben
erhalten. Die aktive `models/models.json` enthaelt danach nur noch Modelle, die
in Training und Benutzung auswaehlbar sind; archivierte Metadaten stehen in
`models/_archiviert/models_archiv.json`.

## Verhalten beim Schliessen

Wenn die GUI geschlossen wird und noch ein Training laeuft, setzt sie fuer das
betroffene Modell das Stop-Flag. Der Prozess schreibt seinen Checkpoint und
beendet sich kontrolliert. Falls ein Prozess nicht reagiert, wird er nach einer
Wartezeit beendet.

## Git

`AI/models/` bleibt aus Git ausgeschlossen. Getrackt werden nur Code, Tests und
Dokumentation. Checkpoints sind lokale Arbeitsdaten.
