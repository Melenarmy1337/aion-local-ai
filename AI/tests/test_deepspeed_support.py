from __future__ import annotations

from pathlib import Path

import aion.deepspeed_support as deepspeed_support


def test_deepspeed_runtime_info_reads_distribution_versions(monkeypatch) -> None:
    def fake_version(distribution_name: str) -> str:
        versions = {
            "deepspeed": "0.16.0",
            "torch": "2.11.0",
            "triton": "3.5.0",
            "accelerate": "1.11.0",
        }
        if distribution_name in versions:
            return versions[distribution_name]
        raise deepspeed_support.metadata.PackageNotFoundError(distribution_name)

    monkeypatch.setattr(deepspeed_support.metadata, "version", fake_version)

    info = deepspeed_support.deepspeed_runtime_info()

    assert info.is_installed is True
    assert info.deepspeed_version == "0.16.0"
    assert info.torch_version == "2.11.0"
    assert info.triton_version == "3.5.0"
    assert info.accelerate_version == "1.11.0"


def test_deepspeed_runtime_info_handles_missing_runtime(monkeypatch) -> None:
    def missing_version(distribution_name: str) -> str:
        raise deepspeed_support.metadata.PackageNotFoundError(distribution_name)

    monkeypatch.setattr(deepspeed_support.metadata, "version", missing_version)

    info = deepspeed_support.deepspeed_runtime_info()

    assert info.is_installed is False
    assert info.deepspeed_version is None
    assert info.torch_version is None
    assert info.triton_version is None
    assert info.accelerate_version is None


def test_format_deepspeed_runtime_summary_maps_scaling_capabilities() -> None:
    report = deepspeed_support.build_deepspeed_readiness_report(
        deepspeed_support.DeepSpeedRuntimeInfo(
            is_installed=False,
            deepspeed_version=None,
            torch_version="2.11.0",
            triton_version=None,
            accelerate_version=None,
        )
    )

    summary = deepspeed_support.format_deepspeed_runtime_summary(report)

    assert "DeepSpeed Distributed Scaling Reference:" in summary
    assert "ZeRO" in summary
    assert "ZeRO-Infinity" in summary
    assert "DeepSpeed-MoE" in summary
    assert "NVMe" in summary
    assert "Sparse attention" in summary
    assert "1-bit Adam" in summary
    assert "13B" in summary
    assert "PyTorch bleibt" in summary
    assert "deepspeed-report" in summary


def test_estimate_deepspeed_scale_requirements_maps_lab08_reference_points() -> None:
    billion = deepspeed_support.estimate_deepspeed_scale_requirements(1_000_000_000)
    offload = deepspeed_support.estimate_deepspeed_scale_requirements(
        deepspeed_support.ZERO_OFFLOAD_SINGLE_GPU_REFERENCE_PARAMETERS
    )
    trillion = deepspeed_support.estimate_deepspeed_scale_requirements(
        deepspeed_support.TRILLION_PARAMETER_REFERENCE
    )

    assert billion.adam_mixed_precision_state_bytes == 16_000_000_000
    assert offload.adam_mixed_precision_state_bytes == 208_000_000_000
    assert offload.offload_required_for_single_accelerator is True
    assert trillion.adam_mixed_precision_state_bytes == 16_000_000_000_000
    assert trillion.parallelism_required_for_trillion_scale is True


def test_estimate_deepspeed_scale_requirements_rejects_invalid_parameter_count() -> None:
    try:
        deepspeed_support.estimate_deepspeed_scale_requirements(0)
    except ValueError as exc:
        assert "parameters must be positive" in str(exc)
    else:
        raise AssertionError("expected ValueError for non-positive parameter count")


def test_deepspeed_report_to_dict_is_stable() -> None:
    payload = deepspeed_support.build_deepspeed_readiness_report(
        deepspeed_support.DeepSpeedRuntimeInfo(
            is_installed=True,
            deepspeed_version="0.16.0",
            torch_version="2.11.0",
            triton_version="3.5.0",
            accelerate_version="1.11.0",
        )
    ).to_dict()

    assert payload["format"] == "aion-deepspeed-readiness-report"
    assert payload["source_url"] == deepspeed_support.DEEPSPEED_SOURCE_URL
    assert "DeepSpeed-MoE" in payload["source_topics"]
    assert len(payload["capabilities"]) == 12
    assert payload["research_url"] == deepspeed_support.DEEPSPEED_RESEARCH_URL
    assert len(payload["research_findings"]) == 5
    assert len(payload["scale_estimates"]) == 3
    assert payload["scale_estimates"][2]["parallelism_required_for_trillion_scale"] is True


def test_write_deepspeed_readiness_report_writes_json_and_markdown(tmp_path: Path) -> None:
    report = deepspeed_support.build_deepspeed_readiness_report(
        deepspeed_support.DeepSpeedRuntimeInfo(
            is_installed=True,
            deepspeed_version="0.16.0",
            torch_version="2.11.0",
            triton_version="3.5.0",
            accelerate_version="1.11.0",
        )
    )

    json_path, markdown_path = deepspeed_support.write_deepspeed_readiness_report(
        report,
        tmp_path / "reports",
    )

    assert json_path == tmp_path / "reports" / "deepspeed_readiness_report.json"
    assert markdown_path == tmp_path / "reports" / "deepspeed_readiness_report.md"
    assert "aion-deepspeed-readiness-report" in json_path.read_text(encoding="utf-8")
    markdown = markdown_path.read_text(encoding="utf-8")
    assert "# DeepSpeed Readiness Report" in markdown
    assert "| Name | Source topic | Aion use |" in markdown
    assert "## Research Gates" in markdown
    assert "Sparse attention" in markdown
    assert "## Scale Estimates" in markdown
