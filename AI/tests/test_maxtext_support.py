from __future__ import annotations

from pathlib import Path

import aion.maxtext_support as maxtext_support


def test_maxtext_runtime_info_reads_distribution_versions(monkeypatch) -> None:
    def fake_version(distribution_name: str) -> str:
        versions = {
            "maxtext": "1.2.3",
            "jax": "0.9.0",
            "flax": "0.11.0",
            "optax": "0.3.0",
            "orbax-checkpoint": "0.12.0",
            "grain": "0.2.0",
            "tunix": "0.1.0",
            "vllm": "0.8.0",
        }
        if distribution_name in versions:
            return versions[distribution_name]
        raise maxtext_support.metadata.PackageNotFoundError(distribution_name)

    monkeypatch.setattr(maxtext_support.metadata, "version", fake_version)

    info = maxtext_support.maxtext_runtime_info()

    assert info.is_installed is True
    assert info.maxtext_version == "1.2.3"
    assert info.jax_version == "0.9.0"
    assert info.flax_version == "0.11.0"
    assert info.optax_version == "0.3.0"
    assert info.orbax_checkpoint_version == "0.12.0"
    assert info.grain_version == "0.2.0"
    assert info.tunix_version == "0.1.0"
    assert info.vllm_version == "0.8.0"


def test_maxtext_runtime_info_handles_missing_runtime(monkeypatch) -> None:
    def missing_version(distribution_name: str) -> str:
        raise maxtext_support.metadata.PackageNotFoundError(distribution_name)

    monkeypatch.setattr(maxtext_support.metadata, "version", missing_version)

    info = maxtext_support.maxtext_runtime_info()

    assert info.is_installed is False
    assert info.maxtext_version is None
    assert info.jax_version is None
    assert info.grain_version is None


def test_format_maxtext_runtime_summary_maps_scaling_capabilities() -> None:
    report = maxtext_support.build_maxtext_readiness_report(
        maxtext_support.MaxTextRuntimeInfo(
            is_installed=False,
            maxtext_version=None,
            jax_version=None,
            flax_version=None,
            optax_version=None,
            orbax_checkpoint_version=None,
            grain_version=None,
            tunix_version=None,
            vllm_version=None,
        )
    )

    summary = maxtext_support.format_maxtext_runtime_summary(report)

    assert "MaxText Scaling Reference:" in summary
    assert "large MoE" in summary
    assert "vocabulary tiling" in summary
    assert "multi-token prediction" in summary
    assert "PyTorch bleibt" in summary
    assert "maxtext-report" in summary


def test_write_maxtext_readiness_report_writes_json_and_markdown(tmp_path: Path) -> None:
    report = maxtext_support.build_maxtext_readiness_report(
        maxtext_support.MaxTextRuntimeInfo(
            is_installed=True,
            maxtext_version="1.2.3",
            jax_version="0.9.0",
            flax_version="0.11.0",
            optax_version="0.3.0",
            orbax_checkpoint_version="0.12.0",
            grain_version="0.2.0",
            tunix_version="0.1.0",
            vllm_version="0.8.0",
        )
    )

    json_path, markdown_path = maxtext_support.write_maxtext_readiness_report(
        report,
        tmp_path / "reports",
    )

    assert json_path == tmp_path / "reports" / "maxtext_scaling_report.json"
    assert markdown_path == tmp_path / "reports" / "maxtext_scaling_report.md"
    assert "aion-maxtext-scaling-report" in json_path.read_text(encoding="utf-8")
    markdown = markdown_path.read_text(encoding="utf-8")
    assert "# MaxText Scaling Readiness Report" in markdown
    assert "| Name | Source topic | Aion use |" in markdown
