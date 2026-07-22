import ast
from pathlib import Path

import pytest

from aion.sources import (
    FIM_MIDDLE,
    FIM_PREFIX,
    FIM_SUFFIX,
    build_fim_example,
    collect_source_files,
    detect_html_redirect_target,
    detect_source_language,
    normalize_text,
    prepare_training_sources,
    scan_fairness_signals,
    score_code_quality,
    write_preparation_report,
)


def test_prepare_training_sources_filters_and_writes(tmp_path: Path) -> None:
    source = tmp_path / "source.html"
    source.write_text(
        "<html><body><nav>Log in</nav><h1>Transformer</h1>"
        "<p>Ein guter Trainingskorpus braucht klare, relevante Texte.</p>"
        "<p>Ein guter Trainingskorpus braucht klare, relevante Texte.</p>"
        "</body></html>",
        encoding="utf-8",
    )
    output = tmp_path / "prepared.txt"

    report = prepare_training_sources([source], output, min_clean_chars=20)

    assert report.accepted_files == 1
    text = output.read_text(encoding="utf-8")
    assert "Transformer" in text
    assert text.count("Ein guter Trainingskorpus") == 1
    assert report.reports[0].quality_score > 0.25


def test_prepare_training_sources_rejects_low_quality_text(tmp_path: Path) -> None:
    source = tmp_path / "junk.txt"
    source.write_text("alpha alpha alpha beta beta beta gamma gamma gamma\n" * 80, encoding="utf-8")
    output = tmp_path / "prepared.txt"

    report = prepare_training_sources([source], output, min_clean_chars=20, min_quality_score=0.5)

    assert report.accepted_files == 0
    assert "Qualitaetsscore" in report.reports[0].reason


def test_detect_html_redirect_target_from_meta_refresh() -> None:
    html = '<meta http-equiv="refresh" content="0; url=../2.11/index.html">'

    assert detect_html_redirect_target(html) == "../2.11/index.html"


@pytest.mark.parametrize(
    "target",
    [
        "../../2.11/generated/torch.compile.html",
        "../../2.11/generated/torch.nn.MultiheadAttention.html",
        "../../2.11/generated/torch.nn.Transformer.html",
        "../../2.11/generated/torch.optim.AdamW.html",
        "../2.11/data.html",
    ],
)
def test_detect_html_redirect_target_from_pytorch_generated_doc_redirects(
    target: str,
) -> None:
    html = (
        f'<script>location.replace("{target}" + location.hash + location.search);</script>'
        f'<meta http-equiv="refresh" content="0; url={target}">'
        f'<a href="{target}">Continue to {target}</a>'
    )

    assert detect_html_redirect_target(html) == target


def test_prepare_training_sources_rejects_redirect_only_html(tmp_path: Path) -> None:
    source = tmp_path / "redirect.html"
    source.write_text(
        "<!DOCTYPE html><title>Redirecting...</title>"
        '<script>location.replace("../2.11/index.html" + location.hash);</script>'
        '<meta http-equiv="refresh" content="0; url=../2.11/index.html">'
        '<a href="../2.11/index.html">Continue to ../2.11/index.html</a>',
        encoding="utf-8",
    )
    output = tmp_path / "prepared.txt"

    report = prepare_training_sources([source], output, min_clean_chars=20)

    assert report.accepted_files == 0
    assert "HTML-Redirect statt Inhalt" in report.reports[0].reason
    assert "../2.11/index.html" in report.reports[0].reason


def test_prepare_training_sources_rejects_docs_moved_meta_refresh(tmp_path: Path) -> None:
    source = tmp_path / "isort.html"
    source.write_text(
        "<!doctype html><html><head>"
        '<meta http-equiv="refresh" content="0; URL=https://isort.readthedocs.io/en/latest/">'
        "</head><body>"
        "<p>isort docs have moved - redirecting to "
        '<a href="https://isort.readthedocs.io/en/latest/">'
        "https://isort.readthedocs.io/en/latest/</a> ...</p>"
        "</body></html>",
        encoding="utf-8",
    )
    output = tmp_path / "prepared.txt"

    report = prepare_training_sources([source], output, min_clean_chars=20)

    assert report.accepted_files == 0
    assert "HTML-Redirect statt Inhalt" in report.reports[0].reason
    assert "https://isort.readthedocs.io/en/latest/" in report.reports[0].reason


def test_prepare_training_sources_rejects_docsify_app_shell(tmp_path: Path) -> None:
    source = tmp_path / "pyright.html"
    source.write_text(
        "<!DOCTYPE html><html><head><title>Pyright</title></head><body>"
        '<div id="app"></div>'
        "<script>window.$docsify = { name: 'Pyright', loadSidebar: true, "
        "loadNavbar: true, search: 'auto' };</script>"
        '<script src="//cdn.jsdelivr.net/npm/docsify/lib/docsify.min.js"></script>'
        "</body></html>",
        encoding="utf-8",
    )
    output = tmp_path / "prepared.txt"

    report = prepare_training_sources([source], output, min_clean_chars=5)

    assert report.accepted_files == 0
    assert "HTML-App-Shell statt Inhalt" in report.reports[0].reason
    assert "Docsify" in report.reports[0].reason


def test_code_normalization_preserves_python_indentation(tmp_path: Path) -> None:
    source = tmp_path / "model.py"
    source.write_text(
        "def train_model():\n    value = 1\n    if value:\n        return value\n",
        encoding="utf-8",
    )
    output = tmp_path / "prepared.txt"

    report = prepare_training_sources([source], output, min_clean_chars=20)
    prepared = output.read_text(encoding="utf-8")

    assert report.accepted_files == 1
    assert report.reports[0].source_kind == "code"
    assert report.reports[0].language == "python"
    assert report.reports[0].code_signal_count >= 2
    assert "    if value:" in prepared
    assert "        return value" in prepared


def test_code_normalization_keeps_indented_blocks_after_blank_lines() -> None:
    code = normalize_text("def build():\n    value = 1\n\n    return value\n", ".py")

    ast.parse(code)
    assert "\n    return value" in code


def test_python_sources_with_syntax_errors_are_rejected(tmp_path: Path) -> None:
    source = tmp_path / "broken.py"
    source.write_text("def broken(:\n    return 1\n", encoding="utf-8")
    output = tmp_path / "prepared.txt"

    report = prepare_training_sources([source], output, min_clean_chars=5)

    assert report.accepted_files == 0
    assert "Python-Syntaxfehler" in report.reports[0].reason


def test_code_quality_score_accepts_syntax_heavy_code() -> None:
    code = normalize_text(
        "def add(left, right):\n    total = left + right\n    return total\n",
        ".py",
    )

    assert score_code_quality(code) > 0.25


def test_detect_source_language_from_extension() -> None:
    assert detect_source_language(Path("model.py")) == "python"
    assert detect_source_language(Path("widget.tsx")) == "typescript-react"
    assert detect_source_language(Path("paper.pdf")) == "pdf"
    assert detect_source_language(Path("unknown")) == "unknown"


def test_build_fim_example_reorders_code_for_middle_prediction() -> None:
    code = (
        "def classify(value):\n    score = value + 1\n    label = 'ok'\n    return label, score\n"
    )

    fim = build_fim_example(code, min_middle_chars=5)

    assert fim is not None
    assert fim.startswith(FIM_PREFIX)
    assert FIM_SUFFIX in fim
    assert FIM_MIDDLE in fim
    assert fim.index(FIM_SUFFIX) < fim.index(FIM_MIDDLE)


def test_prepare_training_sources_can_add_fim_examples_for_code(tmp_path: Path) -> None:
    source = tmp_path / "code.py"
    source.write_text(
        "def train_model(value):\n"
        "    total = value + 1\n"
        "    if total > 2:\n"
        "        return total\n"
        "    return 0\n",
        encoding="utf-8",
    )
    output = tmp_path / "prepared.txt"

    report = prepare_training_sources([source], output, min_clean_chars=20, fim_rate=1.0)
    prepared = output.read_text(encoding="utf-8")

    assert report.accepted_files == 1
    assert report.fim_examples == 1
    assert report.reports[0].fim_chars > 0
    assert "=== FIM_SOURCE:" in prepared
    assert FIM_PREFIX in prepared
    assert FIM_SUFFIX in prepared
    assert FIM_MIDDLE in prepared


def test_collect_source_files_includes_pdfs(tmp_path: Path) -> None:
    pdf = tmp_path / "paper.pdf"
    pdf.write_bytes(b"%PDF-1.4\n")

    files = collect_source_files([tmp_path])

    assert pdf.resolve() in files


def test_collect_source_files_deduplicates_resolved_paths(tmp_path: Path) -> None:
    source = tmp_path / "sample.txt"
    source.write_text("Aion\n", encoding="utf-8")
    folder = tmp_path / "folder"
    folder.mkdir()

    files = collect_source_files([tmp_path, folder / ".." / "sample.txt"])

    assert files == [source.resolve()]


def test_prepare_training_sources_reports_unreadable_pdf(tmp_path: Path) -> None:
    source = tmp_path / "broken.pdf"
    source.write_bytes(b"not a complete pdf")
    output = tmp_path / "prepared.txt"

    report = prepare_training_sources([source], output, min_clean_chars=20)

    assert report.accepted_files == 0
    assert "PDF" in report.reports[0].reason or "pypdf" in report.reports[0].reason


def test_fairness_signals_flag_decision_risk_without_rejecting(tmp_path: Path) -> None:
    source = tmp_path / "fairness.md"
    source.write_text(
        "Ein Modell darf schwarze Angeklagte bei gleicher Straftat nicht haerter bestrafen.\n"
        "Diese Quelle beschreibt Non-Discrimination-by-Design fuer vertrauenswuerdige KI.",
        encoding="utf-8",
    )
    output = tmp_path / "prepared.txt"

    report = prepare_training_sources([source], output, min_clean_chars=20)

    assert report.accepted_files == 1
    assert report.reports[0].fairness_signal_count == 1
    assert "schwarz" in report.reports[0].fairness_terms


def test_scan_fairness_signals_ignores_general_mentions() -> None:
    count, terms = scan_fairness_signals("Das Kapitel erklaert Geschichte und Gesellschaft.")

    assert count == 0
    assert terms == ()


def test_write_preparation_report(tmp_path: Path) -> None:
    source = tmp_path / "source.md"
    source.write_text(
        "## Training\n\nGute Trainingsdaten sind klar, relevant und nicht doppelt.",
        encoding="utf-8",
    )
    output = tmp_path / "prepared.txt"
    markdown_report = tmp_path / "report.md"

    report = prepare_training_sources([source], output, min_clean_chars=20)
    write_preparation_report(report, markdown_report)

    text = markdown_report.read_text(encoding="utf-8")
    assert "Quellen-Aufbereitungsreport" in text
    assert "Fairness-Hinweise" in text
    assert "Code-Signale" in text
    assert "FIM-Beispiele" in text
    assert "Sprache" in text
    assert "source.md" in text
