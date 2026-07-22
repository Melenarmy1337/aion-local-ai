from __future__ import annotations

from pathlib import Path

import aion.t5x_support as t5x_support


def test_t5x_runtime_info_reads_distribution_versions(monkeypatch) -> None:
    def fake_version(distribution_name: str) -> str:
        versions = {
            "t5x": "0.9.0",
            "seqio": "0.0.20",
            "jax": "0.9.0",
            "flax": "0.11.0",
            "gin-config": "0.5.0",
            "tensorflow-datasets": "4.9.0",
            "tensorflow": "2.16.0",
            "tensorboard": "2.16.0",
            "xmanager": "0.5.0",
        }
        if distribution_name in versions:
            return versions[distribution_name]
        raise t5x_support.metadata.PackageNotFoundError(distribution_name)

    monkeypatch.setattr(t5x_support.metadata, "version", fake_version)

    info = t5x_support.t5x_runtime_info()

    assert info.is_installed is True
    assert info.t5x_version == "0.9.0"
    assert info.seqio_version == "0.0.20"
    assert info.jax_version == "0.9.0"
    assert info.flax_version == "0.11.0"
    assert info.gin_config_version == "0.5.0"
    assert info.tensorflow_datasets_version == "4.9.0"
    assert info.tensorflow_version == "2.16.0"
    assert info.tensorboard_version == "2.16.0"
    assert info.xmanager_version == "0.5.0"


def test_t5x_runtime_info_handles_missing_runtime(monkeypatch) -> None:
    def missing_version(distribution_name: str) -> str:
        raise t5x_support.metadata.PackageNotFoundError(distribution_name)

    monkeypatch.setattr(t5x_support.metadata, "version", missing_version)

    info = t5x_support.t5x_runtime_info()

    assert info.is_installed is False
    assert info.t5x_version is None
    assert info.seqio_version is None
    assert info.tensorflow_datasets_version is None


def test_format_t5x_runtime_summary_maps_seqio_and_partitioning() -> None:
    report = t5x_support.build_t5x_readiness_report(
        t5x_support.T5XRuntimeInfo(
            is_installed=False,
            t5x_version=None,
            seqio_version=None,
            jax_version=None,
            flax_version=None,
            gin_config_version=None,
            tensorflow_datasets_version=None,
            tensorflow_version=None,
            tensorboard_version=None,
            xmanager_version=None,
        )
    )

    summary = t5x_support.format_t5x_runtime_summary(report)

    assert "T5X/SeqIO Runtime:" in summary
    assert "SeqIO" in summary
    assert "Gin" in summary
    assert "PjitPartitioner" in summary
    assert "native T5X" in summary
    assert "PyTorch bleibt" in summary
    assert "t5x-report" in summary


def test_write_t5x_readiness_report_writes_json_and_markdown(tmp_path: Path) -> None:
    report = t5x_support.build_t5x_readiness_report(
        t5x_support.T5XRuntimeInfo(
            is_installed=True,
            t5x_version="0.9.0",
            seqio_version="0.0.20",
            jax_version="0.9.0",
            flax_version="0.11.0",
            gin_config_version="0.5.0",
            tensorflow_datasets_version="4.9.0",
            tensorflow_version="2.16.0",
            tensorboard_version="2.16.0",
            xmanager_version="0.5.0",
        )
    )

    json_path, markdown_path = t5x_support.write_t5x_readiness_report(
        report,
        tmp_path / "reports",
    )

    assert json_path == tmp_path / "reports" / "t5x_readiness_report.json"
    assert markdown_path == tmp_path / "reports" / "t5x_readiness_report.md"
    assert "aion-t5x-readiness-report" in json_path.read_text(encoding="utf-8")
    markdown = markdown_path.read_text(encoding="utf-8")
    assert "# T5X/SeqIO Readiness Report" in markdown
    assert "| Name | Source topic | Aion use |" in markdown
