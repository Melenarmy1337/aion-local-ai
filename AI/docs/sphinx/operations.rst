Betrieb und Dokumentationspflege
================================

Sphinx-Quelle
-------------

Die Sphinx-Quelle liegt unter ``AI/docs/sphinx``. Build-Ausgaben gehoeren nach
``AI/docs/_build`` und bleiben per ``.gitignore`` ausserhalb von Git.

Der Build soll bewusst streng laufen:

* ``-b html`` erzeugt die lokale HTML-Dokumentation.
* ``-W`` behandelt Warnungen als Fehler.
* ``--keep-going`` sammelt weitere Warnungen ein, bevor der Build fehlschlaegt.

Doctor und GUI
--------------

``aion doctor`` und der GUI-Status zeigen dieselben Sphinx-Diagnosen:

* installierte Sphinx-Version
* Deklaration der ``docs``-Dependency
* Vorhandensein von ``conf.py``, ``index.rst`` und ``api.rst``
* konkrete HTML- und Linkcheck-Kommandos

Regel fuer neue Seiten
----------------------

Neue Sphinx-Seiten sollen in den Toctree von ``index.rst`` aufgenommen werden.
API-Seiten sollen nur Module importieren, die beim Dokumentations-Build keine
teuren Hardware-, Modell- oder Netzwerkpfade ausloesen.
