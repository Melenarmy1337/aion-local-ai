---
name: aion-readiness-report
description: Add a source-backed Aion readiness report module and wire it into CLI, doctor, GUI status, tests, Sphinx API docs, and command documentation. Use when a local source describes a framework, backend, governance standard, toolchain, provider, or ecosystem that should become an explicit Aion readiness contract rather than immediate runtime behavior.
---

# Aion Readiness Report

## Workflow

1. Inspect the source and the nearest existing `AI/src/aion/*_support.py` modules before designing anything new.
2. Keep the report dependency-free unless the source specifically requires runtime detection of an optional package already declared in `AI/pyproject.toml`.
3. Create or update `AI/src/aion/<topic>_support.py` with constants for source URLs and output filenames, dataclasses for source signals, gates, and report payload, `build_<topic>_report()`, `format_<topic>_summary()`, and `write_<topic>_report()` for JSON and Markdown export.
4. Treat source capabilities as gates. Mark only already implemented Aion mechanisms as implemented; mark the rest as planned, blocked, or intentionally not active.
5. Wire the report through Aion: CLI subcommand in `AI/src/aion/cli.py`, `aion doctor` summary using the shared formatter, GUI status in `AI/src/aion/gui.py`, `AI/docs/sphinx/api.rst`, and `AI/docs/BEFEHLE.md` when a new command exists.
6. Add tests: a dedicated `AI/tests/test_<topic>_support.py`, CLI parser/report tests in `AI/tests/test_cli_parser.py`, and public API plus Sphinx tests when the module is public.
7. If this report is part of a source iteration, update `QUELLEN_ERKENNTNISSE.md`, `ITERATIVER_ARBEITSZYKLUS.md`, and `QUELLEN_ARBEITSLISTE.md`.
8. Run focused checks for the new module and tests, then run the standard Aion checks if the change touches shared CLI, GUI, docs, or public API.

## Report Rules

- Never present a source ecosystem as active runtime behavior until Aion has explicit code, tests, docs, and user-facing controls for it.
- Do not silently download model weights, install providers, call APIs, or change the active backend.
- Prefer JSON plus Markdown outputs named after the report topic.
- Keep Doctor, GUI, CLI output, and docs semantically consistent.
