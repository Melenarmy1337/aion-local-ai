from __future__ import annotations

import types
from pathlib import Path

import aion.flax_support as flax_support


def test_flax_runtime_info_reads_fake_nnx_runtime(monkeypatch) -> None:
    fake_flax = types.SimpleNamespace(__version__="1.2.3", __file__="flax/__init__.py")
    fake_nnx = types.SimpleNamespace(Module=object)

    def fake_version(distribution_name: str) -> str:
        versions = {
            "jax": "0.9.0",
            "optax": "0.3.0",
            "orbax-checkpoint": "0.11.0",
        }
        if distribution_name in versions:
            return versions[distribution_name]
        raise flax_support.metadata.PackageNotFoundError(distribution_name)

    monkeypatch.setattr(flax_support.metadata, "version", fake_version)

    info = flax_support.flax_runtime_info(fake_flax, fake_nnx)

    assert info.is_installed is True
    assert info.flax_version == "1.2.3"
    assert info.has_nnx is True
    assert info.jax_version == "0.9.0"
    assert info.optax_version == "0.3.0"
    assert info.orbax_checkpoint_version == "0.11.0"
    assert info.import_path == "flax/__init__.py"


def test_flax_runtime_info_handles_missing_runtime(monkeypatch) -> None:
    def missing_version(distribution_name: str) -> str:
        raise flax_support.metadata.PackageNotFoundError(distribution_name)

    monkeypatch.setattr(flax_support.metadata, "version", missing_version)
    monkeypatch.setattr(flax_support.importlib.util, "find_spec", lambda name: None)

    info = flax_support.flax_runtime_info()

    assert info.is_installed is False
    assert info.flax_version is None
    assert info.has_nnx is False


def test_format_flax_runtime_summary_maps_nnx_concepts() -> None:
    report = flax_support.build_flax_readiness_report(
        flax_support.FlaxRuntimeInfo(
            is_installed=False,
            flax_version=None,
            has_nnx=False,
            jax_version=None,
            optax_version=None,
            orbax_checkpoint_version=None,
            import_path=None,
        )
    )

    summary = flax_support.format_flax_runtime_summary(report)

    assert "Flax NNX Runtime:" in summary
    assert "nnx.Module" in summary
    assert "nnx.Rngs" in summary
    assert "nnx.jit" in summary
    assert "PyTorch bleibt" in summary
    assert "flax-report" in summary


def test_write_flax_readiness_report_writes_json_and_markdown(tmp_path: Path) -> None:
    report = flax_support.build_flax_readiness_report(
        flax_support.FlaxRuntimeInfo(
            is_installed=True,
            flax_version="1.2.3",
            has_nnx=True,
            jax_version="0.9.0",
            optax_version="0.3.0",
            orbax_checkpoint_version="0.11.0",
            import_path="flax/__init__.py",
        )
    )

    json_path, markdown_path = flax_support.write_flax_readiness_report(
        report,
        tmp_path / "reports",
    )

    assert json_path == tmp_path / "reports" / "flax_readiness_report.json"
    assert markdown_path == tmp_path / "reports" / "flax_readiness_report.md"
    assert "aion-flax-readiness-report" in json_path.read_text(encoding="utf-8")
    markdown = markdown_path.read_text(encoding="utf-8")
    assert "# Flax NNX Readiness Report" in markdown
    assert "| Name | Source topic | Aion use |" in markdown
