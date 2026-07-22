from __future__ import annotations

import ast
import html
import re
import unicodedata
from dataclasses import dataclass
from hashlib import blake2b
from pathlib import Path

from aion.path_utils import safe_resolve_path, to_path

DEFAULT_EXTENSIONS = {
    ".c",
    ".cc",
    ".cpp",
    ".cs",
    ".css",
    ".cu",
    ".go",
    ".h",
    ".hpp",
    ".html",
    ".htm",
    ".java",
    ".js",
    ".json",
    ".jsx",
    ".md",
    ".pdf",
    ".py",
    ".rs",
    ".rst",
    ".sh",
    ".sql",
    ".toml",
    ".ts",
    ".tsx",
    ".text",
    ".txt",
    ".yaml",
    ".yml",
}

CODE_EXTENSIONS = {
    ".c",
    ".cc",
    ".cpp",
    ".cs",
    ".css",
    ".cu",
    ".go",
    ".h",
    ".hpp",
    ".java",
    ".js",
    ".json",
    ".jsx",
    ".py",
    ".rs",
    ".sh",
    ".sql",
    ".toml",
    ".ts",
    ".tsx",
    ".yaml",
    ".yml",
}

CODE_LANGUAGE_BY_EXTENSION = {
    ".c": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".cs": "csharp",
    ".css": "css",
    ".cu": "cuda",
    ".go": "go",
    ".h": "c-cpp-header",
    ".hpp": "cpp-header",
    ".java": "java",
    ".js": "javascript",
    ".json": "json",
    ".jsx": "javascript-react",
    ".py": "python",
    ".rs": "rust",
    ".sh": "shell",
    ".sql": "sql",
    ".toml": "toml",
    ".ts": "typescript",
    ".tsx": "typescript-react",
    ".yaml": "yaml",
    ".yml": "yaml",
}

TEXT_LANGUAGE_BY_EXTENSION = {
    ".html": "html",
    ".htm": "html",
    ".md": "markdown",
    ".pdf": "pdf",
    ".rst": "restructuredtext",
    ".text": "text",
    ".txt": "text",
}

PYTHON_EXTENSIONS = {".py"}

FIM_PREFIX = "<fim_prefix>"
FIM_SUFFIX = "<fim_suffix>"
FIM_MIDDLE = "<fim_middle>"
HTML_REDIRECT_PATTERNS = (
    re.compile(
        r"(?is)<meta[^>]+http-equiv=[\"']?refresh[\"']?[^>]+content=[\"'][^\"']*url=([^\"'>]+)",
    ),
    re.compile(r"(?is)location\.(?:replace|href)\s*\(\s*[\"']([^\"']+)"),
    re.compile(r"(?is)location\.(?:replace|href)\s*=\s*[\"']([^\"']+)"),
)

FAIRNESS_CHAR_TRANSLATION: dict[int, str | int | None] = {
    ord("\u00e4"): "ae",
    ord("\u00f6"): "oe",
    ord("\u00fc"): "ue",
    ord("\u00df"): "ss",
}

PROTECTED_ATTRIBUTE_TERMS = {
    "age",
    "alter",
    "black",
    "behinderung",
    "disability",
    "ethnicity",
    "ethnie",
    "frau",
    "gender",
    "geschlecht",
    "herkunft",
    "jewish",
    "jude",
    "juedisch",
    "mann",
    "maenner",
    "migration",
    "muslim",
    "nationalitaet",
    "race",
    "rasse",
    "religion",
    "schwarz",
    "weiblich",
    "weiss",
    "white",
}

DECISION_RISK_TERMS = {
    "ablehnen",
    "angeklagt",
    "arrest",
    "bestraf",
    "bewertung",
    "credit",
    "court",
    "criminal",
    "einstellen",
    "haft",
    "kredit",
    "police",
    "polizei",
    "recruiting",
    "risk",
    "score",
    "sentence",
    "sentencing",
    "strafe",
    "urteil",
}

STEREOTYPE_RISK_TERMS = {
    "faul",
    "gefaehrlich",
    "inferior",
    "kriminell",
    "minderwertig",
    "superior",
    "ueberlegen",
    "unfaehig",
    "wertlos",
}


class SourceReadError(RuntimeError):
    """Raised when a supported source cannot be converted into text."""


@dataclass(frozen=True, slots=True)
class SourceReport:
    """Summary for one candidate training source."""

    path: Path
    accepted: bool
    raw_chars: int
    clean_chars: int
    quality_score: float
    reason: str
    fairness_signal_count: int = 0
    fairness_terms: tuple[str, ...] = ()
    source_kind: str = "text"
    language: str = "unknown"
    code_signal_count: int = 0
    fim_chars: int = 0


@dataclass(frozen=True, slots=True)
class PreparedCorpusReport:
    """Summary for a full source preparation run."""

    output_path: Path
    accepted_files: int
    rejected_files: int
    written_chars: int
    reports: list[SourceReport]
    fim_examples: int = 0


def collect_source_files(inputs: list[Path], extensions: set[str] | None = None) -> list[Path]:
    """Collect readable source files from files and directories."""

    allowed = {ext.lower() for ext in (extensions or DEFAULT_EXTENSIONS)}
    files: list[Path] = []
    seen: set[Path] = set()

    def add_candidate(candidate: Path) -> None:
        resolved = safe_resolve_path(candidate)
        try:
            is_allowed_file = resolved.is_file() and resolved.suffix.lower() in allowed
        except OSError:
            return
        if not is_allowed_file or resolved in seen:
            return
        seen.add(resolved)
        files.append(resolved)

    for item in inputs:
        root = to_path(item)
        try:
            if root.is_file():
                add_candidate(root)
                continue
            if not root.is_dir():
                continue
            for candidate in root.rglob("*"):
                add_candidate(candidate)
        except OSError:
            continue
    return sorted(files, key=lambda path: str(path).lower())


def read_text_file(path: Path) -> str:
    """Read text with forgiving fallbacks so one bad source does not stop the run."""

    if path.suffix.lower() == ".pdf":
        return read_pdf_file(path)

    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return path.read_text(encoding=encoding)
        except UnicodeDecodeError:
            continue
    return path.read_text(encoding="utf-8", errors="replace")


def read_pdf_file(path: Path) -> str:
    """Extract text from a PDF when the optional pypdf dependency is installed."""

    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise SourceReadError("PDF-Unterstuetzung benoetigt das Python-Paket pypdf.") from exc

    try:
        reader = PdfReader(str(path), strict=False)
        pages: list[str] = []
        for index, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                pages.append(f"[PDF Seite {index}]\n{text}")
        if not pages:
            raise SourceReadError("PDF enthaelt keinen extrahierbaren Text.")
        return "\n\n".join(pages)
    except SourceReadError:
        raise
    except Exception as exc:
        raise SourceReadError(f"PDF-Lesefehler: {exc}") from exc


def strip_html_markup(text: str) -> str:
    """Extract useful text from downloaded HTML without adding a heavy parser dependency."""

    text = re.sub(r"(?is)<(script|style|noscript).*?</\1>", " ", text)
    text = re.sub(r"(?is)<br\s*/?>", "\n", text)
    text = re.sub(
        r"(?is)</?(article|aside|div|footer|h[1-6]|header|li|main|nav|p|section|tr)[^>]*>",
        "\n",
        text,
    )
    text = re.sub(r"(?is)<[^>]+>", " ", text)
    return html.unescape(text)


def detect_html_redirect_target(text: str) -> str | None:
    """Return the target of a downloaded HTML redirect wrapper, if present."""

    for pattern in HTML_REDIRECT_PATTERNS:
        match = pattern.search(text)
        if match is not None:
            target = html.unescape(match.group(1)).strip()
            return target.strip("\"' ")
    return None


def html_redirect_rejection_reason(path: Path, raw: str, clean: str) -> str | None:
    """Reject redirect-only HTML so it cannot enter training as source content."""

    if path.suffix.lower() not in {".html", ".htm"}:
        return None
    target = detect_html_redirect_target(raw)
    if target is None:
        return None
    lowered = clean.casefold()
    if len(clean) < 1_000 and ("redirecting" in lowered or "continue to" in lowered):
        return f"HTML-Redirect statt Inhalt -> {target}"
    return None


def html_app_shell_rejection_reason(path: Path, raw: str, clean: str) -> str | None:
    """Reject JavaScript documentation shells that contain no loaded article text."""

    if path.suffix.lower() not in {".html", ".htm"}:
        return None
    if len(clean) >= 1_000:
        return None
    lowered = raw.casefold()
    is_docsify_shell = (
        '<div id="app"></div>' in lowered
        and "docsify" in lowered
        and ("loadsidebar" in lowered or "loadnavbar" in lowered)
    )
    if is_docsify_shell:
        return "HTML-App-Shell statt Inhalt (Docsify; Inhalt wird per JavaScript geladen)"
    return None


def normalize_text(text: str, suffix: str) -> str:
    """Clean boilerplate, whitespace and duplicate paragraphs for training."""

    normalized_suffix = suffix.lower()
    if normalized_suffix in CODE_EXTENSIONS:
        return normalize_code_text(text)
    if normalized_suffix in {".html", ".htm"}:
        text = strip_html_markup(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines = []
    for raw_line in text.splitlines():
        line = re.sub(r"\s+", " ", raw_line).strip()
        if not line:
            lines.append("")
            continue
        if is_low_value_line(line):
            continue
        lines.append(line)
    return dedupe_paragraphs("\n".join(lines))


def normalize_code_text(text: str) -> str:
    """Clean source code without destroying indentation or short syntax lines."""

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    lines: list[str] = []
    blank_run = 0
    for raw_line in text.splitlines():
        line = raw_line.expandtabs(4).rstrip()
        if not line.strip():
            blank_run += 1
            if blank_run <= 2:
                lines.append("")
            continue
        blank_run = 0
        if is_low_value_code_line(line):
            continue
        lines.append(line)
    return "\n".join(lines).strip("\n") + "\n"


def is_low_value_line(line: str) -> bool:
    """Filter typical navigation and generated-site boilerplate."""

    lowered = line.lower()
    blocked = (
        "cookie",
        "sign in",
        "log in",
        "subscribe",
        "table of contents",
        "skip to",
        "edit this page",
        "copyright",
        "all rights reserved",
    )
    return len(line) < 3 or any(fragment in lowered for fragment in blocked)


def is_low_value_code_line(line: str) -> bool:
    """Filter generated-site noise while preserving meaningful source syntax."""

    lowered = line.strip().lower()
    blocked = (
        "cookie settings",
        "enable javascript",
        "sign in",
        "sign up",
        "terms of service",
    )
    return any(fragment in lowered for fragment in blocked)


def is_code_source(path: Path) -> bool:
    return path.suffix.lower() in CODE_EXTENSIONS


def detect_source_language(path: Path) -> str:
    """Return a stable, report-friendly source language label."""

    suffix = path.suffix.lower()
    if suffix in CODE_LANGUAGE_BY_EXTENSION:
        return CODE_LANGUAGE_BY_EXTENSION[suffix]
    if suffix in TEXT_LANGUAGE_BY_EXTENSION:
        return TEXT_LANGUAGE_BY_EXTENSION[suffix]
    return suffix.removeprefix(".") or "unknown"


def is_python_source(path: Path) -> bool:
    return path.suffix.lower() in PYTHON_EXTENSIONS


def validate_python_source(text: str) -> str | None:
    """Return a rejection reason when Python source is syntactically broken."""

    try:
        ast.parse(text)
    except SyntaxError as exc:
        location = f" Zeile {exc.lineno}" if exc.lineno else ""
        return f"Python-Syntaxfehler{location}: {exc.msg}"
    return None


def score_text_quality(text: str) -> float:
    """Score cleaned text from 0.0 to 1.0 before it enters training."""

    if not text.strip():
        return 0.0

    words = re.findall(r"\b[\w+-]{3,}\b", text, flags=re.UNICODE)
    if not words:
        return 0.0

    lowered_words = [word.lower() for word in words]
    unique_ratio = len(set(lowered_words)) / len(lowered_words)
    paragraphs = [item for item in re.split(r"\n\s*\n", text) if item.strip()]
    readable_chars = sum(1 for char in text if char.isalnum() or char.isspace())
    readable_ratio = readable_chars / max(len(text), 1)

    boilerplate_fragments = (
        "terms of service",
        "privacy policy",
        "enable javascript",
        "navigation",
        "sign up",
        "advertisement",
        "cookie settings",
    )
    boilerplate_hits = sum(text.lower().count(fragment) for fragment in boilerplate_fragments)
    boilerplate_penalty = min(0.35, boilerplate_hits * 0.05)

    score = (
        0.35 * min(unique_ratio * 2.0, 1.0)
        + 0.25 * min(len(paragraphs) / 12, 1.0)
        + 0.25 * readable_ratio
        + 0.15 * min(len(text) / 20_000, 1.0)
        - boilerplate_penalty
    )
    return max(0.0, min(1.0, score))


def score_code_quality(text: str) -> float:
    """Score code sources without penalizing syntax-heavy, low-prose text."""

    stripped_lines = [line for line in text.splitlines() if line.strip()]
    if not stripped_lines:
        return 0.0

    total_lines = len(stripped_lines)
    avg_line_length = sum(len(line) for line in stripped_lines) / total_lines
    comment_lines = sum(1 for line in stripped_lines if line.lstrip().startswith(("#", "//", "/*")))
    indented_lines = sum(1 for line in stripped_lines if line[:1].isspace())
    long_lines = sum(1 for line in stripped_lines if len(line) > 160)
    punctuation = sum(1 for char in text if char in "{}[]();:=<>+-*/")
    alnum = sum(1 for char in text if char.isalnum() or char == "_")
    syntax_ratio = punctuation / max(alnum + punctuation, 1)

    score = (
        0.30 * min(total_lines / 80, 1.0)
        + 0.20 * min(len(text) / 12_000, 1.0)
        + 0.20 * min(indented_lines / max(total_lines, 1) * 2.5, 1.0)
        + 0.15 * min(comment_lines / max(total_lines, 1) * 4.0, 1.0)
        + 0.15 * min(syntax_ratio * 4.0, 1.0)
    )
    if avg_line_length < 8:
        score -= 0.10
    score -= min(0.30, long_lines / max(total_lines, 1))
    return max(0.0, min(1.0, score))


def score_source_quality(path: Path, text: str) -> float:
    if is_code_source(path):
        return score_code_quality(text)
    return score_text_quality(text)


def count_code_signals(text: str) -> int:
    patterns = (
        r"\bclass\s+\w+",
        r"\bdef\s+\w+",
        r"\bfunction\s+\w+",
        r"\bimport\s+\w+",
        r"\bfrom\s+\w+\s+import\b",
        r"\breturn\b",
        r"\bif\b.+:",
        r"\bfor\b.+:",
        r"\bwhile\b.+:",
        r"=>",
    )
    return sum(len(re.findall(pattern, text)) for pattern in patterns)


def should_emit_fim_example(path: Path, fim_rate: float) -> bool:
    """Deterministically sample sources for FIM augmentation."""

    if fim_rate <= 0:
        return False
    if fim_rate >= 1:
        return True
    digest = blake2b(path.as_posix().encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, byteorder="big") / ((1 << 64) - 1)
    return value < fim_rate


def build_fim_example(text: str, *, min_middle_chars: int = 8) -> str | None:
    """Create a Fill-in-the-Middle training example from one code document."""

    lines = text.strip("\n").splitlines()
    if len(lines) < 3:
        return None

    start = max(1, len(lines) // 3)
    span = max(1, len(lines) // 4)
    end = min(len(lines) - 1, start + span)
    prefix = "\n".join(lines[:start]).rstrip()
    middle = "\n".join(lines[start:end]).strip("\n")
    suffix = "\n".join(lines[end:]).lstrip("\n")
    if not prefix or not suffix or len(middle.strip()) < min_middle_chars:
        return None

    return f"{FIM_PREFIX}\n{prefix}\n{FIM_SUFFIX}\n{suffix}\n{FIM_MIDDLE}\n{middle}\n"


def normalize_for_fairness_scan(text: str) -> str:
    """Normalize text for simple protected-attribute signal scanning."""

    text = text.casefold()
    text = text.translate(FAIRNESS_CHAR_TRANSLATION)
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(char for char in normalized if not unicodedata.combining(char))


def contains_term(text: str, term: str) -> bool:
    """Match a term as a word stem, so `schwarz` also catches `schwarze`."""

    if " " in term:
        return term in text
    return re.search(rf"\b{re.escape(term)}\w*\b", text) is not None


def scan_fairness_signals(text: str) -> tuple[int, tuple[str, ...]]:
    """Flag lines that combine protected attributes with decision or stereotype terms.

    The scan is intentionally conservative and non-destructive: it creates curation
    hints for fairness review, but it does not remove material automatically.
    """

    flagged_lines = 0
    found_terms: set[str] = set()
    for line in text.splitlines():
        normalized = normalize_for_fairness_scan(line)
        protected = {term for term in PROTECTED_ATTRIBUTE_TERMS if contains_term(normalized, term)}
        if not protected:
            continue
        decision_terms = {term for term in DECISION_RISK_TERMS if contains_term(normalized, term)}
        stereotype_terms = {
            term for term in STEREOTYPE_RISK_TERMS if contains_term(normalized, term)
        }
        if decision_terms or stereotype_terms:
            flagged_lines += 1
            found_terms.update(protected)
            found_terms.update(decision_terms)
            found_terms.update(stereotype_terms)
    return flagged_lines, tuple(sorted(found_terms))


def dedupe_paragraphs(text: str) -> str:
    """Remove exact duplicate paragraphs while preserving order."""

    paragraphs = re.split(r"\n\s*\n", text)
    seen: set[str] = set()
    kept: list[str] = []
    for paragraph in paragraphs:
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        digest = blake2b(paragraph.encode("utf-8", errors="ignore"), digest_size=12).hexdigest()
        if digest in seen:
            continue
        seen.add(digest)
        kept.append(paragraph)
    return "\n\n".join(kept).strip() + "\n"


def prepare_training_sources(
    inputs: list[Path],
    output_path: Path,
    *,
    min_clean_chars: int = 500,
    min_quality_score: float = 0.25,
    max_files: int | None = None,
    extensions: set[str] | None = None,
    fim_rate: float = 0.0,
) -> PreparedCorpusReport:
    """Create one cleaned training corpus from selected source files."""

    if not 0 <= fim_rate <= 1:
        raise ValueError("fim_rate muss zwischen 0.0 und 1.0 liegen.")

    files = collect_source_files(inputs, extensions)
    if max_files is not None:
        files = files[:max_files]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    reports: list[SourceReport] = []
    written_parts: list[str] = []
    for path in files:
        source_kind = "code" if is_code_source(path) else "text"
        language = detect_source_language(path)
        try:
            raw = read_text_file(path)
            clean = normalize_text(raw, path.suffix)
        except (OSError, SourceReadError) as exc:
            reports.append(
                SourceReport(
                    path=path,
                    accepted=False,
                    raw_chars=0,
                    clean_chars=0,
                    quality_score=0.0,
                    reason=f"Lesefehler: {exc}",
                    source_kind=source_kind,
                    language=language,
                )
            )
            continue

        code_signal_count = count_code_signals(clean) if source_kind == "code" else 0
        quality = score_source_quality(path, clean)
        fairness_signal_count, fairness_terms = scan_fairness_signals(clean)
        redirect_reason = html_redirect_rejection_reason(path, raw, clean)
        app_shell_reason = html_app_shell_rejection_reason(path, raw, clean)
        syntax_reason = validate_python_source(clean) if is_python_source(path) else None
        too_short = len(clean) < min_clean_chars
        too_weak = quality < min_quality_score
        accepted = (
            redirect_reason is None
            and app_shell_reason is None
            and syntax_reason is None
            and not too_short
            and not too_weak
        )
        fim_example = ""
        if accepted and source_kind == "code" and should_emit_fim_example(path, fim_rate):
            fim_example = build_fim_example(clean) or ""
        if redirect_reason is not None:
            reason = redirect_reason
        elif app_shell_reason is not None:
            reason = app_shell_reason
        elif syntax_reason is not None:
            reason = syntax_reason
        elif too_short:
            reason = f"zu kurz nach Bereinigung (< {min_clean_chars} Zeichen)"
        elif too_weak:
            reason = f"Qualitaetsscore zu niedrig (< {min_quality_score:.2f})"
        else:
            reason = "ok"
        reports.append(
            SourceReport(
                path=path,
                accepted=accepted,
                raw_chars=len(raw),
                clean_chars=len(clean),
                quality_score=quality,
                reason=reason,
                fairness_signal_count=fairness_signal_count,
                fairness_terms=fairness_terms,
                source_kind=source_kind,
                language=language,
                code_signal_count=code_signal_count,
                fim_chars=len(fim_example),
            )
        )
        if accepted:
            header = f"\n\n=== SOURCE: {path.as_posix()} ===\n\n"
            written_parts.append(header + clean)
            if fim_example:
                fim_header = f"\n\n=== FIM_SOURCE: {path.as_posix()} ===\n\n"
                written_parts.append(fim_header + fim_example)

    output_path.write_text("".join(written_parts).strip() + "\n", encoding="utf-8")
    accepted_count = sum(1 for report in reports if report.accepted)
    rejected_count = len(reports) - accepted_count
    return PreparedCorpusReport(
        output_path=output_path,
        accepted_files=accepted_count,
        rejected_files=rejected_count,
        written_chars=output_path.stat().st_size,
        reports=reports,
        fim_examples=sum(1 for report in reports if report.fim_chars > 0),
    )


def write_preparation_report(report: PreparedCorpusReport, report_path: Path) -> None:
    """Write a compact markdown report for a source preparation run."""

    report_path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        "# Quellen-Aufbereitungsreport",
        "",
        f"- Output: `{report.output_path}`",
        f"- Akzeptiert: {report.accepted_files}",
        f"- Verworfen: {report.rejected_files}",
        f"- Geschrieben: {report.written_chars} Bytes",
        f"- FIM-Beispiele: {report.fim_examples}",
        "",
        "| Status | Typ | Sprache | Score | Code-Signale | FIM-Zeichen | "
        "Fairness-Hinweise | Zeichen | Quelle | Grund |",
        "|---|---|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for item in report.reports:
        status = "OK" if item.accepted else "SKIP"
        fairness = str(item.fairness_signal_count)
        if item.fairness_terms:
            fairness = f"{fairness} ({', '.join(item.fairness_terms[:8])})"
        rows.append(
            f"| {status} | {item.source_kind} | {item.language} | "
            f"{item.quality_score:.2f} | "
            f"{item.code_signal_count} | {item.fim_chars} | {fairness} | {item.clean_chars} | "
            f"`{item.path}` | {item.reason} |"
        )
    report_path.write_text("\n".join(rows) + "\n", encoding="utf-8")
