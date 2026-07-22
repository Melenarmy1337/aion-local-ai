---
name: aion-source-iteration
description: Run the Aion source-review loop for locally downloaded research sources in _research. Use when the user asks to continue with the next source, process QUELLEN_ARBEITSLISTE.md, read PDF or HTML sources, refine Aion code from sources, or update QUELLEN_ERKENNTNISSE.md, ITERATIVER_ARBEITSZYKLUS.md, QUELLEN_ARBEITSLISTE.md, and PDF_QUELLEN.md.
---

# Aion Source Iteration

## Workflow

1. Start at the repository root and read `AGENTS.md` plus the current Git status. Preserve unrelated user changes.
2. Locate the next open source in `AI/docs/QUELLEN_ARBEITSLISTE.md`. Prefer the first `[ ]` item with a local file. Skip `[!]` entries until the user repairs or redownloads them.
3. Verify the source file exists under `_research`. For PDFs, update or verify `_research/pdf_quellen/PDF_QUELLEN.md`; for HTML, check whether the file is content, redirect-only HTML, or metadata.
4. Read enough of the source to extract concrete, source-backed engineering facts. Do not infer technical details from redirects, damaged PDFs, landing pages, or metadata-only pages.
5. Decide the smallest useful Aion change: implement scoped code with tests when the source affects architecture or tooling; add a report/gate for roadmap or governance signals; document honestly when no implementable signal exists.
6. Update source documentation together: `AI/docs/QUELLEN_ERKENNTNISSE.md`, `AI/docs/ITERATIVER_ARBEITSZYKLUS.md`, `AI/docs/QUELLEN_ARBEITSLISTE.md`, `_research/pdf_quellen/PDF_QUELLEN.md` when PDF inventory was checked or changed, and `AI/docs/BEFEHLE.md` when a command or user workflow changed.
7. From `AI`, run focused checks first, then broader checks when code changed: `.\python.bat -m ruff check .`, `.\python.bat -m ruff format --check .`, `.\python.bat -m mypy src`, and `.\python.bat -m pytest`.
8. From `AI`, run `.\aion.bat doctor` and the GUI import when CLI, runtime, hardware, report, or GUI status changed.
9. Do not commit unless the user explicitly asks for a commit. If committing, stage only files from this source iteration.

## Aion-Specific Guardrails

- Keep the active local PyTorch/MoE path unless a backend switch is explicitly requested and tested.
- Model capacity reports must distinguish total parameters from active MoE capacity per token.
- Do not create universal answer-bypass, safety-bypass, provider, API, or weight-download behavior from a source review.
- Preserve direct, grounded answering while keeping fairness, privacy, and high-risk decision gates visible.
