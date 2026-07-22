from pathlib import Path
from subprocess import CompletedProcess, TimeoutExpired

import pytest

import aion.docker_support as docker_support


def test_docker_runtime_info_reports_missing_executable(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(docker_support.shutil, "which", lambda name: None)

    info = docker_support.docker_runtime_info(root=tmp_path)

    assert info.executable is None
    assert info.version is None
    assert info.compose_version is None
    assert info.dockerfile_path == tmp_path / "Dockerfile"
    assert info.dockerfile_exists is False


def test_docker_runtime_info_reads_versions_and_workflow_files(
    monkeypatch,
    tmp_path: Path,
) -> None:
    project = tmp_path / "AI"
    project.mkdir()
    (project / "Dockerfile").write_text("FROM python:3.14-slim\n", encoding="utf-8")
    (project / "compose.yaml").write_text("services: {}\n", encoding="utf-8")
    (project / ".dockerignore").write_text(".git\n", encoding="utf-8")
    workflow_dir = tmp_path / ".github" / "workflows"
    workflow_dir.mkdir(parents=True)
    (workflow_dir / "python.yml").write_text("name: Python\n", encoding="utf-8")

    def fake_run(args, **kwargs):
        output = "Docker version 29.0.0\n"
        if args[1:3] == ["compose", "version"]:
            output = "Docker Compose version v2.40.0\n"
        return CompletedProcess(args=args, returncode=0, stdout=output, stderr="")

    monkeypatch.setattr(docker_support.subprocess, "run", fake_run)

    info = docker_support.docker_runtime_info(root=project, executable="docker")

    assert info.executable == "docker"
    assert info.version == "Docker version 29.0.0"
    assert info.compose_version == "Docker Compose version v2.40.0"
    assert info.dockerfile_exists is True
    assert info.compose_exists is True
    assert info.dockerignore_exists is True
    assert info.github_actions_exists is True


def test_docker_runtime_info_tolerates_version_probe_failure(
    monkeypatch,
    tmp_path: Path,
) -> None:
    def fake_run(args, **kwargs):
        raise TimeoutExpired(cmd=args, timeout=5)

    monkeypatch.setattr(docker_support.subprocess, "run", fake_run)

    info = docker_support.docker_runtime_info(root=tmp_path, executable="docker")

    assert info.version is None
    assert info.compose_version is None


def test_format_docker_runtime_summary_reports_missing_files(tmp_path: Path) -> None:
    summary = docker_support.format_docker_runtime_summary(
        docker_support.DockerRuntimeInfo(
            executable=None,
            version=None,
            compose_version=None,
            project_root=tmp_path,
            dockerfile_path=tmp_path / "Dockerfile",
            compose_path=tmp_path / "compose.yaml",
            dockerignore_path=tmp_path / ".dockerignore",
            github_actions_path=tmp_path / ".github" / "workflows" / "python.yml",
            dockerfile_exists=False,
            compose_exists=False,
            dockerignore_exists=False,
            github_actions_exists=False,
        )
    )

    assert "Docker Python Workflow:" in summary
    assert "Docker verfuegbar: nein" in summary
    assert "Guide-Stufen:" in summary
    assert "docker-scaffold" in summary
    assert "se49" in summary


def test_build_aion_dockerfile_template_uses_reference_patterns() -> None:
    template = docker_support.build_aion_dockerfile_template(project_name="aion-test")

    assert template.source_url == docker_support.DOCKERFILE_REFERENCE_URL
    assert "# syntax=docker/dockerfile:1" in template.dockerfile
    assert "FROM python:3.14-slim AS runtime" in template.dockerfile
    assert "RUN --mount=type=cache,target=/root/.cache/pip" in template.dockerfile
    assert 'ENTRYPOINT ["python", "-m", "aion.cli"]' in template.dockerfile
    assert 'CMD ["doctor"]' in template.dockerfile
    assert "USER aion" in template.dockerfile
    assert "HEALTHCHECK" in template.dockerfile
    assert ".git/" in template.dockerignore
    assert "_research/" in template.dockerignore
    payload = template.to_dict()
    assert payload["format"] == "aion-dockerfile-template"
    assert "ENTRYPOINT exec form" in payload["instructions_used"]


def test_build_aion_dockerfile_template_validates_injected_values() -> None:
    with pytest.raises(ValueError, match="base_image"):
        docker_support.build_aion_dockerfile_template(base_image="python:3.14-slim\nRUN echo x")


def test_write_aion_dockerfile_template_writes_files_and_refuses_overwrite(
    tmp_path: Path,
) -> None:
    template = docker_support.build_aion_dockerfile_template(project_name="aion-test")

    dockerfile_path, dockerignore_path = docker_support.write_aion_dockerfile_template(
        template,
        tmp_path,
    )

    assert dockerfile_path == tmp_path / "Dockerfile"
    assert dockerignore_path == tmp_path / ".dockerignore"
    assert "FROM python:3.14-slim AS runtime" in dockerfile_path.read_text(encoding="utf-8")
    assert "models/" in dockerignore_path.read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        docker_support.write_aion_dockerfile_template(template, tmp_path)


def test_build_docker_python_plan_maps_guide_stages(tmp_path: Path) -> None:
    plan = docker_support.build_docker_python_plan(
        root=tmp_path,
        project_name="aion-test",
        image_name="aion:test",
    )

    assert plan.project_name == "aion-test"
    assert plan.image_name == "aion:test"
    assert [stage.name for stage in plan.stages] == [
        "containerize",
        "develop",
        "quality",
        "ci_cd",
        "local_kubernetes",
    ]
    quality_stage = plan.stages[2]
    assert "python -m ruff check ." in quality_stage.commands
    payload = plan.to_dict()
    assert payload["format"] == "aion-docker-python-plan"
    assert len(payload["guide_stages"]) == len(docker_support.DOCKER_GUIDE_STAGES)


def test_write_docker_python_plan_writes_json_and_markdown(tmp_path: Path) -> None:
    plan = docker_support.build_docker_python_plan(root=tmp_path, project_name="aion-test")

    json_path, markdown_path = docker_support.write_docker_python_plan(plan, tmp_path)

    assert json_path == tmp_path / "docker_python_plan.json"
    assert markdown_path == tmp_path / "docker_python_plan.md"
    assert "aion-docker-python-plan" in json_path.read_text(encoding="utf-8")
    markdown = markdown_path.read_text(encoding="utf-8")
    assert "# Docker Python Workflow Plan" in markdown
    assert "### containerize" in markdown
