from __future__ import annotations

import types
from pathlib import Path

import aion.jax_support as jax_support


def test_jax_runtime_info_reads_fake_runtime(monkeypatch) -> None:
    fake_jax = types.SimpleNamespace(
        __version__="0.9.0",
        default_backend=lambda: "cpu",
        devices=lambda: ["CpuDevice(id=0)"],
        local_device_count=lambda: 1,
        process_count=lambda: 1,
    )

    def fake_version(distribution_name: str) -> str:
        if distribution_name == "jaxlib":
            return "0.9.1"
        raise jax_support.metadata.PackageNotFoundError(distribution_name)

    monkeypatch.setattr(jax_support.metadata, "version", fake_version)

    info = jax_support.jax_runtime_info(fake_jax)

    assert info.is_installed is True
    assert info.jax_version == "0.9.0"
    assert info.jaxlib_version == "0.9.1"
    assert info.default_backend == "cpu"
    assert info.devices == ("CpuDevice(id=0)",)
    assert info.local_device_count == 1
    assert info.process_count == 1


def test_jax_runtime_info_handles_missing_runtime(monkeypatch) -> None:
    def missing_version(distribution_name: str) -> str:
        raise jax_support.metadata.PackageNotFoundError(distribution_name)

    monkeypatch.setattr(jax_support.metadata, "version", missing_version)
    monkeypatch.setattr(jax_support.importlib.util, "find_spec", lambda name: None)

    info = jax_support.jax_runtime_info()

    assert info.is_installed is False
    assert info.jax_version is None
    assert info.jaxlib_version is None
    assert info.devices == ()


def test_format_jax_runtime_summary_maps_source_transformations() -> None:
    report = jax_support.build_jax_readiness_report(
        jax_support.JaxRuntimeInfo(
            is_installed=False,
            jax_version=None,
            jaxlib_version=None,
            default_backend=None,
            devices=(),
            local_device_count=None,
            process_count=None,
        )
    )

    summary = jax_support.format_jax_runtime_summary(report)

    assert "JAX Runtime:" in summary
    assert "jit" in summary
    assert "vmap" in summary
    assert "grad" in summary
    assert "PyTorch bleibt" in summary
    assert "jax-report" in summary


def test_write_jax_readiness_report_writes_json_and_markdown(tmp_path: Path) -> None:
    report = jax_support.build_jax_readiness_report(
        jax_support.JaxRuntimeInfo(
            is_installed=True,
            jax_version="0.9.0",
            jaxlib_version="0.9.1",
            default_backend="cpu",
            devices=("CpuDevice(id=0)",),
            local_device_count=1,
            process_count=1,
        )
    )

    json_path, markdown_path = jax_support.write_jax_readiness_report(
        report,
        tmp_path / "reports",
    )

    assert json_path == tmp_path / "reports" / "jax_readiness_report.json"
    assert markdown_path == tmp_path / "reports" / "jax_readiness_report.md"
    assert "aion-jax-readiness-report" in json_path.read_text(encoding="utf-8")
    markdown = markdown_path.read_text(encoding="utf-8")
    assert "# JAX Readiness Report" in markdown
    assert "| Name | Source topic | Aion use |" in markdown
