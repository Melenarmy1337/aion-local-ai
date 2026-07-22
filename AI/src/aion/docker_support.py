"""Report Docker Python workflow readiness and export containerization plans."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from aion.runtime import project_root

__all__ = [
    "DOCKERFILE_REFERENCE_INSTRUCTIONS",
    "DOCKERFILE_REFERENCE_URL",
    "DOCKERFILE_TEMPLATE_FILE",
    "DOCKER_GUIDE_STAGES",
    "DOCKERIGNORE_TEMPLATE_FILE",
    "DockerfileTemplate",
    "DOCKER_PLAN_FILE",
    "DOCKER_PLAN_MARKDOWN_FILE",
    "DockerRuntimeInfo",
    "DockerWorkflowPlan",
    "DockerWorkflowStage",
    "build_aion_dockerfile_template",
    "build_docker_python_plan",
    "dockerfile_template_path",
    "dockerignore_template_path",
    "docker_plan_markdown_path",
    "docker_plan_path",
    "docker_runtime_info",
    "format_docker_runtime_summary",
    "render_docker_python_plan_markdown",
    "write_aion_dockerfile_template",
    "write_docker_python_plan",
]

DOCKERFILE_REFERENCE_URL = "https://docs.docker.com/reference/dockerfile/"
DOCKERFILE_TEMPLATE_FILE = "Dockerfile"
DOCKERIGNORE_TEMPLATE_FILE = ".dockerignore"
DOCKER_PLAN_FILE = "docker_python_plan.json"
DOCKER_PLAN_MARKDOWN_FILE = "docker_python_plan.md"
DOCKER_GUIDE_STAGES = (
    "containerize and run a Python application",
    "develop a Python application locally using containers",
    "lint, format, typing and best practices",
    "configure CI/CD with GitHub Actions",
    "deploy locally to Kubernetes for testing and debugging",
)
DOCKERFILE_REFERENCE_INSTRUCTIONS = (
    "# syntax=docker/dockerfile:1 parser directive",
    "FROM ... AS build stage",
    "LABEL image metadata",
    "ENV runtime environment defaults",
    "WORKDIR stable working directory",
    "COPY build context files",
    "RUN --mount=type=cache for package-manager cache",
    "EXPOSE documented application port",
    "USER non-root runtime user",
    "HEALTHCHECK runtime readiness probe",
    "ENTRYPOINT exec form",
    "CMD exec form defaults",
)
_BASE_IMAGE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@+-]*$")
_APP_USER_RE = re.compile(r"^[a-z_][a-z0-9_-]*[$]?$")


@dataclass(frozen=True, slots=True)
class DockerfileTemplate:
    """Represent a source-derived Dockerfile and .dockerignore scaffold."""

    project_name: str
    base_image: str
    workdir: str
    port: int
    app_user: str
    app_uid: int
    app_gid: int
    entrypoint: tuple[str, ...]
    cmd: tuple[str, ...]
    include_healthcheck: bool
    dockerfile: str
    dockerignore: str
    source_url: str
    instructions_used: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible Dockerfile scaffold description."""

        return {
            "format": "aion-dockerfile-template",
            "schema_version": 1,
            "project_name": self.project_name,
            "base_image": self.base_image,
            "workdir": self.workdir,
            "port": self.port,
            "app_user": self.app_user,
            "app_uid": self.app_uid,
            "app_gid": self.app_gid,
            "entrypoint": list(self.entrypoint),
            "cmd": list(self.cmd),
            "include_healthcheck": self.include_healthcheck,
            "source_url": self.source_url,
            "instructions_used": list(self.instructions_used),
        }


@dataclass(frozen=True, slots=True)
class DockerRuntimeInfo:
    """Describe Docker availability and Aion container workflow files."""

    executable: str | None
    version: str | None
    compose_version: str | None
    project_root: Path
    dockerfile_path: Path
    compose_path: Path
    dockerignore_path: Path
    github_actions_path: Path
    dockerfile_exists: bool
    compose_exists: bool
    dockerignore_exists: bool
    github_actions_exists: bool


@dataclass(frozen=True, slots=True)
class DockerWorkflowStage:
    """Represent one source-derived Docker Python guide stage."""

    name: str
    purpose: str
    commands: tuple[str, ...]
    aion_status: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible stage description."""

        return {
            "name": self.name,
            "purpose": self.purpose,
            "commands": list(self.commands),
            "aion_status": self.aion_status,
        }


@dataclass(frozen=True, slots=True)
class DockerWorkflowPlan:
    """Represent Aion's Docker Python guide workflow plan."""

    project_name: str
    image_name: str
    project_root: Path
    stages: tuple[DockerWorkflowStage, ...]
    source_url: str

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible Docker Python workflow plan."""

        return {
            "format": "aion-docker-python-plan",
            "schema_version": 1,
            "project_name": self.project_name,
            "image_name": self.image_name,
            "project_root": str(self.project_root),
            "source_url": self.source_url,
            "guide_stages": list(DOCKER_GUIDE_STAGES),
            "stages": [stage.to_dict() for stage in self.stages],
        }


def docker_runtime_info(
    *,
    root: Path | None = None,
    executable: str | None = None,
) -> DockerRuntimeInfo:
    """Return Docker executable and workflow-file diagnostics."""

    current_root = (root or project_root()).resolve()
    docker_executable = executable or shutil.which("docker")
    dockerfile_path = current_root / "Dockerfile"
    compose_path = current_root / "compose.yaml"
    dockerignore_path = current_root / ".dockerignore"
    github_actions_path = current_root.parent / ".github" / "workflows" / "python.yml"
    return DockerRuntimeInfo(
        executable=docker_executable,
        version=(
            _run_version_command([docker_executable, "--version"])
            if docker_executable is not None
            else None
        ),
        compose_version=(
            _run_version_command([docker_executable, "compose", "version"])
            if docker_executable is not None
            else None
        ),
        project_root=current_root,
        dockerfile_path=dockerfile_path,
        compose_path=compose_path,
        dockerignore_path=dockerignore_path,
        github_actions_path=github_actions_path,
        dockerfile_exists=dockerfile_path.exists(),
        compose_exists=compose_path.exists(),
        dockerignore_exists=dockerignore_path.exists(),
        github_actions_exists=github_actions_path.exists(),
    )


def format_docker_runtime_summary(info: DockerRuntimeInfo | None = None) -> str:
    """Format Docker Python workflow readiness for doctor and GUI."""

    current = info or docker_runtime_info()
    lines = [
        "Docker Python Workflow:",
        f"Docker verfuegbar: {'ja' if current.executable is not None else 'nein'}",
        f"Docker-Version: {current.version or 'nicht gefunden'}",
        f"Compose-Version: {current.compose_version or 'nicht gefunden'}",
        f"Projektroot: {current.project_root}",
        f"Dockerfile: {current.dockerfile_path} ({_yes_no(current.dockerfile_exists)})",
        f"compose.yaml: {current.compose_path} ({_yes_no(current.compose_exists)})",
        f".dockerignore: {current.dockerignore_path} ({_yes_no(current.dockerignore_exists)})",
        f"GitHub Actions Python CI: {current.github_actions_path} "
        f"({_yes_no(current.github_actions_exists)})",
        "Guide-Stufen: " + "; ".join(DOCKER_GUIDE_STAGES),
        "Aion-Plan: aion docker-plan --output-dir reports/docker",
        "Dockerfile-Scaffold: aion docker-scaffold --output-dir .",
    ]
    if current.executable is None:
        lines.append("Hinweis: Docker ist nicht im PATH; Container-Builds bleiben geplant.")
    if not current.dockerfile_exists:
        lines.append(
            "Hinweis: Dockerfile fehlt; `aion docker-scaffold --output-dir .` erzeugt "
            "ein quellenbasiertes Template aus `se49`."
        )
    if not current.dockerignore_exists:
        lines.append(
            "Hinweis: .dockerignore fehlt; der Scaffold erzeugt eine Build-Kontext-"
            "Ausschlussliste fuer Caches, Artefakte, Modelle und Forschungsdaten."
        )
    return "\n".join(lines)


def build_aion_dockerfile_template(
    *,
    project_name: str = "aion-local-ai",
    base_image: str = "python:3.14-slim",
    workdir: str = "/app",
    port: int = 8000,
    app_user: str = "aion",
    app_uid: int = 10001,
    app_gid: int | None = None,
    entrypoint: Sequence[str] = ("python", "-m", "aion.cli"),
    cmd: Sequence[str] = ("doctor",),
    include_healthcheck: bool = True,
) -> DockerfileTemplate:
    """Build Aion's Dockerfile and .dockerignore scaffold from the reference."""

    current_gid = app_uid if app_gid is None else app_gid
    _validate_dockerfile_template_inputs(
        project_name=project_name,
        base_image=base_image,
        workdir=workdir,
        port=port,
        app_user=app_user,
        app_uid=app_uid,
        app_gid=current_gid,
        entrypoint=entrypoint,
        cmd=cmd,
    )
    entrypoint_tuple = tuple(entrypoint)
    cmd_tuple = tuple(cmd)
    dockerfile = _render_aion_dockerfile(
        project_name=project_name,
        base_image=base_image,
        workdir=workdir,
        port=port,
        app_user=app_user,
        app_uid=app_uid,
        app_gid=current_gid,
        entrypoint=entrypoint_tuple,
        cmd=cmd_tuple,
        include_healthcheck=include_healthcheck,
    )
    dockerignore = _render_aion_dockerignore()
    return DockerfileTemplate(
        project_name=project_name,
        base_image=base_image,
        workdir=workdir,
        port=port,
        app_user=app_user,
        app_uid=app_uid,
        app_gid=current_gid,
        entrypoint=entrypoint_tuple,
        cmd=cmd_tuple,
        include_healthcheck=include_healthcheck,
        dockerfile=dockerfile,
        dockerignore=dockerignore,
        source_url=DOCKERFILE_REFERENCE_URL,
        instructions_used=DOCKERFILE_REFERENCE_INSTRUCTIONS,
    )


def dockerfile_template_path(output_dir: Path) -> Path:
    """Return the default Dockerfile scaffold path for an output directory."""

    return output_dir / DOCKERFILE_TEMPLATE_FILE


def dockerignore_template_path(output_dir: Path) -> Path:
    """Return the default .dockerignore scaffold path for an output directory."""

    return output_dir / DOCKERIGNORE_TEMPLATE_FILE


def write_aion_dockerfile_template(
    template: DockerfileTemplate,
    output_dir: Path,
    *,
    dockerfile_output: Path | None = None,
    dockerignore_output: Path | None = None,
    overwrite: bool = False,
) -> tuple[Path, Path]:
    """Write a Dockerfile template and .dockerignore file."""

    output_dir.mkdir(parents=True, exist_ok=True)
    dockerfile_path = dockerfile_output or dockerfile_template_path(output_dir)
    dockerignore_path = dockerignore_output or dockerignore_template_path(output_dir)
    dockerfile_path.parent.mkdir(parents=True, exist_ok=True)
    dockerignore_path.parent.mkdir(parents=True, exist_ok=True)
    if not overwrite:
        existing = [path for path in (dockerfile_path, dockerignore_path) if path.exists()]
        if existing:
            names = ", ".join(str(path) for path in existing)
            raise FileExistsError(f"Scaffold-Zieldatei existiert bereits: {names}")
    dockerfile_path.write_text(template.dockerfile, encoding="utf-8")
    dockerignore_path.write_text(template.dockerignore, encoding="utf-8")
    return dockerfile_path, dockerignore_path


def build_docker_python_plan(
    *,
    root: Path | None = None,
    project_name: str = "aion-local-ai",
    image_name: str | None = None,
) -> DockerWorkflowPlan:
    """Build a Docker Python guide workflow plan for Aion."""

    current_root = (root or project_root()).resolve()
    image = image_name or f"{project_name}:local"
    quality_commands = (
        "python -m ruff format --check .",
        "python -m ruff check .",
        "python -m mypy src",
        "python -m pytest",
    )
    stages = (
        DockerWorkflowStage(
            name="containerize",
            purpose="Python-App als Container-Image bauen und den Aion-Doctor darin starten.",
            commands=(
                _command_text(["aion", "docker-scaffold", "--output-dir", "."]),
                _command_text(["docker", "build", "--pull", "-t", image, "."]),
                _command_text(
                    [
                        "docker",
                        "run",
                        "--rm",
                        image,
                        "python",
                        "-m",
                        "aion.cli",
                        "doctor",
                    ]
                ),
            ),
            aion_status=(
                "umgesetzt als quellenbasierter Dockerfile-/.dockerignore-Scaffold; "
                "Build und Run bleiben nutzergesteuert"
            ),
        ),
        DockerWorkflowStage(
            name="develop",
            purpose="Lokale Entwicklung ueber Container/Compose reproduzierbar starten.",
            commands=(
                _command_text(["docker", "compose", "up", "--build"]),
                _command_text(
                    [
                        "docker",
                        "compose",
                        "run",
                        "--rm",
                        "aion",
                        "python",
                        "-m",
                        "pytest",
                    ]
                ),
            ),
            aion_status="geplant; compose.yaml existiert erst nach dem Dockerfile-/Compose-Schritt",
        ),
        DockerWorkflowStage(
            name="quality",
            purpose="Linting, Formatierung, Typpruefung und Tests als Container-Checks spiegeln.",
            commands=quality_commands,
            aion_status="bereits lokal aktiv ueber ruff, mypy, pytest und pre-commit",
        ),
        DockerWorkflowStage(
            name="ci_cd",
            purpose="Containerisierte Python-App in GitHub Actions reproduzierbar pruefen.",
            commands=(
                _command_text(["aion", "docker-scaffold", "--output-dir", "."]),
                "GitHub Actions Python CI pruefen: .github/workflows/python.yml",
                _command_text(["docker", "build", "--pull", "-t", f"{project_name}:ci", "."]),
            ),
            aion_status="Python-CI existiert; Docker-Build kann den Scaffold als Basis nutzen",
        ),
        DockerWorkflowStage(
            name="local_kubernetes",
            purpose="Container lokal in Kubernetes testen und debuggen.",
            commands=(
                _command_text(["kubectl", "apply", "-f", "deploy/k8s"]),
                _command_text(["kubectl", "rollout", "status", "deployment/aion"]),
            ),
            aion_status="geplant; Kubernetes-Manifeste werden erst nach Container-Basis erstellt",
        ),
    )
    return DockerWorkflowPlan(
        project_name=project_name,
        image_name=image,
        project_root=current_root,
        stages=stages,
        source_url="https://docs.docker.com/guides/python/",
    )


def docker_plan_path(output_dir: Path) -> Path:
    """Return the default JSON path for a Docker Python workflow plan."""

    return output_dir / DOCKER_PLAN_FILE


def docker_plan_markdown_path(output_dir: Path) -> Path:
    """Return the default Markdown path for a Docker Python workflow plan."""

    return output_dir / DOCKER_PLAN_MARKDOWN_FILE


def write_docker_python_plan(
    plan: DockerWorkflowPlan,
    output_dir: Path,
    *,
    json_output: Path | None = None,
    markdown_output: Path | None = None,
) -> tuple[Path, Path]:
    """Write a Docker Python workflow plan as JSON and Markdown."""

    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = json_output or docker_plan_path(output_dir)
    markdown_path = markdown_output or docker_plan_markdown_path(output_dir)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(plan.to_dict(), indent=2, ensure_ascii=True, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    markdown_path.write_text(render_docker_python_plan_markdown(plan), encoding="utf-8")
    return json_path, markdown_path


def render_docker_python_plan_markdown(plan: DockerWorkflowPlan) -> str:
    """Render a compact Markdown summary for the Docker Python workflow plan."""

    lines = [
        "# Docker Python Workflow Plan",
        "",
        f"- Project: `{plan.project_name}`",
        f"- Image: `{plan.image_name}`",
        f"- Source: {plan.source_url}",
        f"- Project root: `{plan.project_root}`",
        "",
        "## Stages",
        "",
    ]
    for stage in plan.stages:
        lines.extend(
            [
                f"### {stage.name}",
                "",
                stage.purpose,
                "",
                f"Aion-Status: {stage.aion_status}",
                "",
                "Commands:",
                "",
            ]
        )
        lines.extend(f"- `{command}`" for command in stage.commands)
        lines.append("")
    return "\n".join(lines)


def _run_version_command(args: Sequence[str | None]) -> str | None:
    if any(arg is None for arg in args):
        return None
    command = [arg for arg in args if arg is not None]
    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except OSError, subprocess.SubprocessError:
        return None
    output = (completed.stdout or completed.stderr).strip()
    if completed.returncode != 0 or not output:
        return None
    return output


def _command_text(args: Sequence[str]) -> str:
    return subprocess.list2cmdline(list(args))


def _render_aion_dockerfile(
    *,
    project_name: str,
    base_image: str,
    workdir: str,
    port: int,
    app_user: str,
    app_uid: int,
    app_gid: int,
    entrypoint: tuple[str, ...],
    cmd: tuple[str, ...],
    include_healthcheck: bool,
) -> str:
    lines = [
        "# syntax=docker/dockerfile:1",
        f"FROM {base_image} AS runtime",
        "",
        f"LABEL org.opencontainers.image.title={json.dumps(project_name)}",
        'LABEL org.opencontainers.image.description="Aion local AI CLI runtime"',
        "ENV PYTHONDONTWRITEBYTECODE=1 \\",
        "    PYTHONUNBUFFERED=1 \\",
        "    PIP_DISABLE_PIP_VERSION_CHECK=1",
        f"WORKDIR {workdir}",
        "",
        "COPY pyproject.toml README.md ./",
        "COPY src ./src",
        "RUN --mount=type=cache,target=/root/.cache/pip \\",
        "    python -m pip install --upgrade pip && \\",
        "    python -m pip install .",
        "",
        f"RUN groupadd --system --gid {app_gid} {app_user} && \\",
        "    useradd --system \\",
        f"      --uid {app_uid} \\",
        f"      --gid {app_gid} \\",
        f"      --home-dir {workdir} \\",
        "      --shell /usr/sbin/nologin \\",
        f"      {app_user} && \\",
        f"    chown -R {app_uid}:{app_gid} {workdir}",
        f"EXPOSE {port}",
    ]
    if include_healthcheck:
        lines.extend(
            [
                "HEALTHCHECK --interval=5m --timeout=30s --start-period=30s --retries=3 \\",
                "    CMD python -m aion.cli doctor || exit 1",
            ]
        )
    lines.extend(
        [
            f"USER {app_user}",
            f"ENTRYPOINT {json.dumps(list(entrypoint))}",
            f"CMD {json.dumps(list(cmd))}",
            "",
        ]
    )
    return "\n".join(lines)


def _render_aion_dockerignore() -> str:
    ignored = [
        ".git/",
        ".github/",
        ".agents/",
        ".codex/",
        ".runtime/",
        ".tmp/",
        "__pycache__/",
        "*.py[cod]",
        ".pytest_cache/",
        ".mypy_cache/",
        ".ruff_cache/",
        ".coverage",
        "htmlcov/",
        "build/",
        "dist/",
        "*.egg-info/",
        "models/",
        "checkpoints/",
        "data/",
        "logs/",
        "runs/",
        "reports/",
        "docs/_build/",
        "_research/",
        "*.pt",
        "*.safetensors",
        "*.onnx",
        "*.bin",
        "",
    ]
    return "\n".join(ignored)


def _validate_dockerfile_template_inputs(
    *,
    project_name: str,
    base_image: str,
    workdir: str,
    port: int,
    app_user: str,
    app_uid: int,
    app_gid: int,
    entrypoint: Sequence[str],
    cmd: Sequence[str],
) -> None:
    if not project_name.strip() or _has_line_break(project_name):
        raise ValueError("project_name muss nichtleer und einzeilig sein.")
    if not _BASE_IMAGE_RE.fullmatch(base_image):
        raise ValueError("base_image enthaelt ungueltige Zeichen fuer eine Docker-Referenz.")
    if not workdir.startswith("/") or _has_line_break(workdir):
        raise ValueError("workdir muss ein absoluter, einzeiliger Containerpfad sein.")
    if not 1 <= port <= 65535:
        raise ValueError("port muss zwischen 1 und 65535 liegen.")
    if not _APP_USER_RE.fullmatch(app_user):
        raise ValueError("app_user muss ein gueltiger Linux-Systemnutzername sein.")
    if app_uid <= 0 or app_gid <= 0:
        raise ValueError("app_uid und app_gid muessen positiv sein.")
    if not entrypoint or any(not value or _has_line_break(value) for value in entrypoint):
        raise ValueError("entrypoint muss aus nichtleeren, einzeiligen Argumenten bestehen.")
    if not cmd or any(not value or _has_line_break(value) for value in cmd):
        raise ValueError("cmd muss aus nichtleeren, einzeiligen Argumenten bestehen.")


def _has_line_break(value: str) -> bool:
    return "\n" in value or "\r" in value


def _yes_no(value: bool) -> str:
    return "vorhanden" if value else "fehlt"
