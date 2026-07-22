from pathlib import Path
from subprocess import CompletedProcess, TimeoutExpired

from aion import uv_support


def test_uv_runtime_info_reports_missing_executable(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(uv_support.shutil, "which", lambda name: None)

    info = uv_support.uv_runtime_info(project_root_path=tmp_path)

    assert info.executable is None
    assert info.version is None
    assert info.lockfile == tmp_path / "uv.lock"
    assert info.lockfile_exists is False


def test_uv_runtime_info_reads_version_and_lockfile(monkeypatch, tmp_path: Path) -> None:
    (tmp_path / "uv.lock").write_text("# lock", encoding="utf-8")

    def fake_run(*args, **kwargs):
        return CompletedProcess(args=args, returncode=0, stdout="uv 0.9.1\n", stderr="")

    monkeypatch.setattr(uv_support.subprocess, "run", fake_run)

    info = uv_support.uv_runtime_info(project_root_path=tmp_path, executable="uv")

    assert info.executable == "uv"
    assert info.version == "uv 0.9.1"
    assert info.lockfile_exists is True


def test_uv_runtime_info_tolerates_version_probe_failure(
    monkeypatch,
    tmp_path: Path,
) -> None:
    def fake_run(*args, **kwargs):
        raise TimeoutExpired(cmd=["uv", "--version"], timeout=5)

    monkeypatch.setattr(uv_support.subprocess, "run", fake_run)

    info = uv_support.uv_runtime_info(project_root_path=tmp_path, executable="uv")

    assert info.executable == "uv"
    assert info.version is None


def test_uv_runtime_summary_reports_missing_executable(tmp_path: Path) -> None:
    summary = uv_support.format_uv_runtime_summary(
        uv_support.UvRuntimeInfo(
            executable=None,
            version=None,
            lockfile=tmp_path / "uv.lock",
            lockfile_exists=False,
        )
    )

    assert "uv Projektmanager:" in summary
    assert "uv verfuegbar: nein" in summary
    assert "Lockfile: nicht vorhanden" in summary
    assert "Install-Hinweis:" in summary
    assert "pip bleibt aktiv" in summary


def test_uv_runtime_summary_reports_available_executable(tmp_path: Path) -> None:
    summary = uv_support.format_uv_runtime_summary(
        uv_support.UvRuntimeInfo(
            executable=r"C:\Tools\uv.exe",
            version="uv 0.9.1",
            lockfile=tmp_path / "uv.lock",
            lockfile_exists=True,
        )
    )

    assert "uv verfuegbar: ja" in summary
    assert "Version: uv 0.9.1" in summary
    assert "Lockfile: vorhanden" in summary
    assert r"C:\Tools\uv.exe lock" in summary
    assert r"C:\Tools\uv.exe sync" in summary
    assert r"C:\Tools\uv.exe run aion doctor" in summary
