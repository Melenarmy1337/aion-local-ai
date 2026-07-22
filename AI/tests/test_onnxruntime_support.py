from __future__ import annotations

import json
from pathlib import Path

import pytest

import aion.onnxruntime_support as ort_support


class FakeOnnxRuntime:
    __version__ = "1.26.0"
    __file__ = r"C:\fake\onnxruntime\__init__.py"

    @staticmethod
    def get_available_providers() -> list[str]:
        return ["CPUExecutionProvider", "QNNExecutionProvider"]


class FakeTorchOrt:
    __version__ = "1.19.0"
    __file__ = r"C:\fake\torch_ort\__init__.py"
    ORTModule = object


def test_onnxruntime_runtime_info_reads_versions_and_providers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_version(distribution_name: str) -> str:
        versions = {
            "onnxruntime": "1.26.0",
            "onnxruntime-training": "1.26.0",
            "torch-ort": "1.19.0",
            "onnx": "1.20.0",
            "torch": "2.12.0",
        }
        if distribution_name in versions:
            return versions[distribution_name]
        raise ort_support.metadata.PackageNotFoundError(distribution_name)

    monkeypatch.setattr(ort_support.metadata, "version", fake_version)

    info = ort_support.onnxruntime_runtime_info(FakeOnnxRuntime(), FakeTorchOrt())

    assert info.is_installed is True
    assert info.is_importable is True
    assert info.onnxruntime_version == "1.26.0"
    assert info.onnxruntime_training_version == "1.26.0"
    assert info.torch_ort_version == "1.19.0"
    assert info.torch_ort_is_importable is True
    assert info.ortmodule_available is True
    assert info.onnx_version == "1.20.0"
    assert info.torch_version == "2.12.0"
    assert info.available_providers == ("CPUExecutionProvider", "QNNExecutionProvider")
    assert info.error is None


def test_onnxruntime_runtime_info_reports_missing_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing_distribution(distribution_name: str) -> str:
        raise ort_support.metadata.PackageNotFoundError(distribution_name)

    monkeypatch.setattr(ort_support.metadata, "version", missing_distribution)
    monkeypatch.setattr(ort_support.importlib.util, "find_spec", lambda name: None)

    info = ort_support.onnxruntime_runtime_info()

    assert info.is_installed is False
    assert info.is_importable is False
    assert info.available_providers == ()
    assert info.import_path is None


def test_build_onnxruntime_readiness_report_maps_lab09_source_topics() -> None:
    runtime = ort_support.OnnxRuntimeRuntimeInfo(
        is_installed=False,
        is_importable=False,
        onnxruntime_version=None,
        onnxruntime_gpu_version=None,
        onnxruntime_directml_version=None,
        onnxruntime_openvino_version=None,
        onnxruntime_training_version=None,
        torch_ort_version=None,
        onnx_version=None,
        torch_version="2.12.0",
        available_providers=(),
        import_path=None,
    )

    report = ort_support.build_onnxruntime_readiness_report(runtime)
    payload = report.to_dict()

    assert payload["format"] == "aion-onnxruntime-readiness-report"
    assert report.source_url == "https://github.com/microsoft/onnxruntime"
    assert report.docs_url == "https://onnxruntime.ai/docs"
    assert report.qnn_plugin_url == "https://github.com/onnxruntime/onnxruntime-qnn"
    assert "hardware accelerators" in report.source_topics
    assert "graph optimizations and transforms" in report.source_topics
    assert "single-line ORTModule model wrap" in report.source_topics
    assert len(report.capabilities) == 8
    assert len(report.training_contracts) == 6
    assert report.training_docs_url.endswith("/training-pytorch.html")
    assert report.torch_ort_install_command == ("pip", "install", "torch-ort")
    assert report.torch_ort_configure_command == ("python", "-m", "torch_ort.configure")


def test_format_onnxruntime_summary_includes_export_and_training_contract() -> None:
    runtime = ort_support.OnnxRuntimeRuntimeInfo(
        is_installed=True,
        is_importable=True,
        onnxruntime_version="1.26.0",
        onnxruntime_gpu_version=None,
        onnxruntime_directml_version=None,
        onnxruntime_openvino_version=None,
        onnxruntime_training_version=None,
        torch_ort_version="1.19.0",
        onnx_version="1.20.0",
        torch_version="2.12.0",
        available_providers=("CPUExecutionProvider",),
        import_path=r"C:\fake\onnxruntime\__init__.py",
        torch_ort_is_importable=True,
        ortmodule_available=True,
        torch_ort_import_path=r"C:\fake\torch_ort\__init__.py",
    )

    summary = ort_support.format_onnxruntime_summary(
        ort_support.build_onnxruntime_readiness_report(runtime)
    )

    assert "ONNX Runtime Readiness:" in summary
    assert "Execution Providers: CPUExecutionProvider" in summary
    assert "Graph optimizations" in summary
    assert "torch-ort: 1.19.0" in summary
    assert "ORTModule verfuegbar: ja" in summary
    assert "torch-ort Configure: python -m torch_ort.configure" in summary
    assert "Privacy:" in summary
    assert "PyTorch bleibt" in summary
    assert "Regressionstests" in summary
    assert "aion onnxruntime-report --output-dir reports/onnxruntime" in summary


def test_write_onnxruntime_readiness_report_writes_json_and_markdown(tmp_path: Path) -> None:
    runtime = ort_support.OnnxRuntimeRuntimeInfo(
        is_installed=True,
        is_importable=True,
        onnxruntime_version="1.26.0",
        onnxruntime_gpu_version=None,
        onnxruntime_directml_version=None,
        onnxruntime_openvino_version=None,
        onnxruntime_training_version=None,
        torch_ort_version="1.19.0",
        onnx_version="1.20.0",
        torch_version=None,
        available_providers=("CPUExecutionProvider", "QNNExecutionProvider"),
        import_path=r"C:\fake\onnxruntime\__init__.py",
        torch_ort_is_importable=True,
        ortmodule_available=True,
        torch_ort_import_path=r"C:\fake\torch_ort\__init__.py",
    )
    report = ort_support.build_onnxruntime_readiness_report(runtime)

    json_path, markdown_path = ort_support.write_onnxruntime_readiness_report(report, tmp_path)

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    markdown = markdown_path.read_text(encoding="utf-8")
    assert payload["runtime"]["available_providers"] == [
        "CPUExecutionProvider",
        "QNNExecutionProvider",
    ]
    assert payload["schema_version"] == 2
    assert payload["runtime"]["ortmodule_available"] is True
    assert payload["training_contracts"][0]["name"] == "Install torch-ort"
    assert payload["torch_ort_configure_command"] == ["python", "-m", "torch_ort.configure"]
    assert "# ONNX Runtime Readiness Report" in markdown
    assert "| Name | Source topic | Aion use |" in markdown
    assert "## ORTModule Training Contracts" in markdown
