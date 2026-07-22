# Fairness und offene Antworten

Aion soll direkt antworten koennen und nicht kuenstlich bevormundend wirken. Gleichzeitig darf das Training keine diskriminierenden Muster verstaerken. Diese beiden Ziele widersprechen sich nicht: Offenheit betrifft die Antwortform, Fairness betrifft Datenqualitaet, Evaluation und Korrektur von Verzerrungen.

## Grundsatz

- Keine rohe Quellenuebernahme: Quellen werden bereinigt, dedupliziert, bewertet und dokumentiert.
- Keine blinde Diskriminierungsreproduktion: Fairness-Hinweise markieren Trainingsstellen mit geschuetzten Merkmalen und Entscheidungs- oder Stereotypbegriffen.
- Keine automatische Geschichtsloeschung: Texte ueber Rassismus, Bias, Gerichte oder Diskriminierung sind wichtig und werden nicht pauschal entfernt.
- Keine falsche Neutralitaet: Wenn ein Datensatz eine Gruppe bei gleichen Bedingungen schlechter behandelt, ist das ein Trainingsproblem und muss sichtbar werden.

## Umsetzung im Code

`aion.sources` scannt bereinigte Quellen nach Fairness-Signalen. Ein Signal entsteht, wenn ein geschuetztes Merkmal, zum Beispiel Herkunft, Hautfarbe, Geschlecht, Religion oder Behinderung, in derselben Zeile mit Risiko-, Straf-, Bewertungs-, Recruiting-, Kredit- oder Stereotypbegriffen vorkommt.

Der Report zaehlt diese Stellen und listet gefundene Begriffe. Die Quelle wird dadurch nicht automatisch abgelehnt. Das ist Absicht: Das System soll Kuratierung ermoeglichen, nicht relevante Kritiktexte verstecken.

`aion generate --strict-grounding --context-file ...` baut ausserdem ein Prompt-Template, das Antworten nur aus den angegebenen Kontextquellen ableiten soll. Wenn die Antwort dort nicht steht, wird explizit `Ich weiss es nicht.` verlangt. Das ist kein echter Wahrheitsbeweis, aber ein wichtiger erster Schutz gegen erfundene Antworten.

## Bezug zu den PDF-Quellen

Die PDF-Quelle `s40702-022-00847-y.pdf` beschreibt Non-Discrimination-by-Design als Entwicklungsprinzip fuer vertrauenswuerdige KI-Services. Fuer Aion bedeutet das konkret:

- Fairness wird in die Datenpipeline eingebaut, nicht erst nach dem Training diskutiert.
- Reports machen problematische Datensignale sichtbar.
- Spaetere Evaluation muss Entscheidungsfaelle mit gleichen Fakten und unterschiedlichen geschuetzten Merkmalen vergleichen.

## Naechste Ausbaustufen

- Minimaler Bias-Evaluationssatz fuer gleiche Straftat, gleiche Fakten, unterschiedliche geschuetzte Merkmale.
- Prompt-Evaluation fuer direkte, sachliche Antworten ohne rassistische Zuschreibungen.
- Quellengewichtung, damit hochwertige Fairness- und Fachquellen nicht gegen laute Webreste untergehen.
