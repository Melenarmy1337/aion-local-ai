# Python-Frontend-Frameworks im Vergleich

## Entscheidung

Aion nutzt ab jetzt PySide6/Qt. Die Entscheidung faellt zugunsten von Qt, weil die App langfristig eine echte Desktop-Steuerzentrale werden soll: Quellenverwaltung, Trainingskontrolle, Prompting, Statusanzeigen, Menues, spaetere Projektverwaltung und robuste Prozesssteuerung.

## Vergleich

| Framework | Typ | Staerken | Grenzen | Eignung fuer Aion |
|---|---|---|---|---|
| Dear PyGui | Desktop, GPU-rendered | Schnell, einfache Controls, gute Live-Tools | Weniger native Optik | Gut fuer Prototypen |
| PySide6 / Qt | Native Desktop-App | Professionell, viele Widgets, QProcess, QFileDialog, QThread | Mehr Code, komplexeres Packaging | Aktuelle Wahl fuer Aion |
| PyQt6 | Native Desktop-App | Aehnlich stark wie PySide6 | Lizenz-/Distributionsthemen | Gut, aber PySide6 ist sauberer |
| Streamlit | Web-App | Schnell fuer Dashboards und ML-Demos | Server-/Browser-Modell | Gut fuer Experiment-Dashboard |
| Gradio | Web-App | Sehr gut fuer Modell-Demos und Prompts | Weniger fuer komplexe Steuerzentralen | Gut fuer Prompt-Demo |
| NiceGUI | Web-App | Pythonisch, moderne UI | Browser/Server-Abhaengigkeit | Gut fuer lokales Web-Control-Panel |
| Textual | Terminal UI | Schnell, SSH-/Terminal-freundlich | Keine grafische GPU-GUI | Gut fuer Headless-Training |
| Flet | Desktop/Web/Mobile | Flutter-basiert, moderne UI | Extra Runtime | Interessant, aber weniger ML-standard |
| Dash | Web-Dashboard | Stark fuer Plotly-Charts | Mehr Web-App als Trainings-GUI | Gut fuer Metriken |
| Panel | Web-Dashboard | Wissenschaftliche Dashboards | Nicht Desktop-nativ | Gut fuer Analyse |
| Taipy | Data/AI-Web-App | Workflow- und Data-App-Fokus | Groesseres Framework | Spaetere Produktisierung |

## Warum PySide6 jetzt gewinnt

- `QMainWindow` eignet sich fuer eine strukturierte Desktop-App mit Tabs, Menues und Statusleisten.
- `QProcess` startet Training, Quellenaufbereitung und Prompting ohne die GUI zu blockieren.
- `QFileDialog` ist ideal fuer Datei- und Ordnerauswahl von Trainingsquellen.
- Signals/Slots und spaeter `QThread` geben eine saubere Grundlage fuer lange Hintergrundaufgaben.

Quellen:

- Dear PyGui: https://dearpygui.readthedocs.io/
- Qt for Python: https://www.qt.io/qt-for-python
- Streamlit: https://docs.streamlit.io/
- Gradio: https://www.gradio.app/docs
- NiceGUI: https://nicegui.io/documentation
- Textual: https://textual.textualize.io/
