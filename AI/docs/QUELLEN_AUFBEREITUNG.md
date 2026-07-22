# Quellen fuer Training vorbereiten

Aion trainiert nicht direkt auf beliebigen heruntergeladenen HTML-Seiten. Zuerst werden Quellen bereinigt und zu einem Korpus zusammengefuehrt.

## CLI

```powershell
aion prepare-sources --input ..\_research --output data/research_corpus.txt --min-clean-chars 500
```

PDFs werden ebenfalls gefunden. Dafuer wird das Python-Paket `pypdf` genutzt. Wenn ein PDF beschaedigt ist oder `pypdf` in der Umgebung fehlt, wird die Quelle im Report verworfen statt den gesamten Lauf abzubrechen.

Mehrere Eingaben:

```powershell
aion prepare-sources --input docs --input ..\_research\pyside6_qt_sources --output data/qt_corpus.txt
```

Mit Qualitaetsscore und Report:

```powershell
aion prepare-sources --input ..\_research --output data/research_corpus.txt --min-quality-score 0.35 --report-output data/research_corpus_report.md
```

## Was bereinigt wird

- HTML-Tags, Scripts und Styles
- Cookie-/Login-/Navigationstexte
- sehr kurze oder fast leere Quellen
- Redirect-only-HTML mit `meta refresh`, `location.replace(...)` oder
  `location.href`
- exakte doppelte Paragraphen
- uneinheitliche Zeilenumbrueche und Whitespaces
- Quellen mit zu niedrigem Qualitaetsscore
- PDF-Lesefehler und noch nicht extrahierbare PDF-Dateien

## Qualitaetsscore

Der Score liegt zwischen `0.0` und `1.0`. Er bewertet grob:

- Wortvielfalt statt Wiederholung
- mehrere sinnvolle Abschnitte statt Einzeiler
- lesbaren Textanteil statt HTML-/Symbolrauschen
- Laenge mit begrenztem Bonus
- Abzug fuer typische Boilerplate wie Werbung, Navigation und Cookie-Texte

Der Score ersetzt keine menschliche Kontrolle, ist aber ein Schutz davor, schlechte Webreste direkt ins Training zu kippen.

## Fairness-Hinweise

Der Aufbereitungsreport zeigt jetzt `Fairness-Hinweise`. Dabei werden Zeilen markiert, in denen geschuetzte Merkmale wie Herkunft, Hautfarbe, Geschlecht, Religion oder Behinderung zusammen mit Entscheidungs- oder Risikobegriffen wie Strafe, Gericht, Recruiting, Kredit, Score oder Stereotypen vorkommen.

Diese Hinweise sind bewusst keine automatische Zensur. Sie helfen bei der Kuratierung: legitime Texte ueber Diskriminierung bleiben erhalten, aber riskante Trainingssignale werden sichtbar, bevor sie unkontrolliert in ein Modell eingehen.

## Warum das wichtig ist

Rohes Web-HTML ist voller Navigationsleisten, Cookie-Hinweise, Login-Text und Duplikate. Wenn solche Texte direkt ins Training gehen, lernt die KI Muell. Der Aufbereitungsschritt ist deshalb Pflicht, bevor wir groessere Trainingslaeufe starten.

## GUI

In der PySide6-GUI:

1. Tab `Quellen` oeffnen.
2. Dateien oder Ordner hinzufuegen.
3. Ausgabedatei setzen, z. B. `data/prepared_corpus.txt`.
4. Mindestzeichen und Qualitaetsscore setzen.
5. `Quellen aufraeumen und vorbereiten` klicken.
6. Danach im Tab `Training` auf dieser Datei trainieren.
