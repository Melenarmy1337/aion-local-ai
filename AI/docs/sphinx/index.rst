Aion Local AI
=============

Aion ist ein lokales KI-Lernprojekt fuer ein kleines MoE-Sprachmodell,
GPU-bewusste GUI-Nutzung, OpenVINO-Inferenz und dokumentierte
Quellenarbeit.

Diese Sphinx-Dokumentation ist der strukturierte Build-Pfad fuer
entwicklungsnahe Referenzseiten. Die lange Forschungs- und Quellenhistorie
bleibt in den Markdown-Dateien unter ``AI/docs`` erhalten; Sphinx liefert
ergaenzend Toctrees, Autodoc aus Docstrings und reproduzierbare HTML-Builds.

.. toctree::
   :maxdepth: 2
   :caption: Inhalt

   operations
   api

Build
-----

Der strikte HTML-Build laeuft aus dem Projektordner ``AI``:

.. code-block:: powershell

   .\python.bat -m sphinx -b html -W --keep-going docs\sphinx docs\_build\html

Der Linkcheck kann separat laufen:

.. code-block:: powershell

   .\python.bat -m sphinx -b linkcheck docs\sphinx docs\_build\linkcheck
