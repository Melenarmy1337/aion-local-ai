import pytest
import torch

from aion import hardware


def test_select_device_cpu() -> None:
    assert hardware.select_device("cpu").type == "cpu"


def test_select_device_cuda_requires_available_runtime(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(RuntimeError, match="CUDA wurde angefordert"):
        hardware.select_device("cuda")


def test_select_device_auto_prefers_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)

    assert str(hardware.select_device("auto")) == "cuda:0"


def test_select_device_accepts_concrete_cuda_index(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)

    assert str(hardware.select_device("cuda:1")) == "cuda:1"


def test_select_device_hybrid_uses_accelerator_part(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)

    assert hardware.select_device("cuda+cpu").type == "cuda"


def test_select_device_auto_hybrid_falls_back_to_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(hardware, "xpu_available", lambda: False)

    assert hardware.select_device("auto+cpu").type == "cpu"


def test_select_device_auto_falls_back_to_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(hardware, "xpu_available", lambda: False)

    assert hardware.select_device("auto").type == "cpu"


def test_system_hardware_summary_returns_text() -> None:
    assert hardware.system_hardware_summary().strip()


def test_pytorch_python_supported_matches_documented_range() -> None:
    assert hardware.pytorch_python_supported((3, 14))
    assert not hardware.pytorch_python_supported((3, 9))
    assert not hardware.pytorch_python_supported((3, 15))


def test_recommended_pytorch_pip_command_uses_backend_index() -> None:
    cuda_command = hardware.recommended_pytorch_pip_command("cuda")
    xpu_command = hardware.recommended_pytorch_pip_command("xpu")

    assert "python -m pip" in cuda_command
    assert "cu130" in cuda_command
    assert "https://download.pytorch.org/whl/xpu" in xpu_command


def test_runtime_device_options_include_concrete_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: "NVIDIA Test GPU")

    options = hardware.runtime_device_options()

    assert any(option.choice == "cuda:0" for option in options)
    assert any("NVIDIA Test GPU" in option.label for option in options)


def test_resolve_hardware_selection_cpu_only() -> None:
    resolved = hardware.resolve_hardware_selection(["cpu"])

    assert resolved.device_choice == "cpu"
    assert resolved.ignored_choices == ()
    assert resolved.note is None


def test_resolve_hardware_selection_accelerator_plus_cpu() -> None:
    resolved = hardware.resolve_hardware_selection(["cpu", "xpu:0"])

    assert resolved.device_choice == "xpu:0+cpu"
    assert resolved.selected_choices == ("cpu", "xpu:0")


def test_resolve_hardware_selection_multiple_accelerators_warns() -> None:
    resolved = hardware.resolve_hardware_selection(["cpu", "cuda:0", "xpu:0"])

    assert resolved.device_choice == "cuda:0+cpu"
    assert resolved.ignored_choices == ("xpu:0",)
    assert resolved.note is not None
    assert "Mehrere Accelerator" in resolved.note


def test_resolve_hardware_selection_npu_is_not_training_backend_yet() -> None:
    resolved = hardware.resolve_hardware_selection(["npu:0"])

    assert resolved.device_choice == "cpu"
    assert resolved.ignored_choices == ("npu:0",)
    assert resolved.note is not None
    assert "NPU" in resolved.note


def test_recommended_pytorch_pip_command_rejects_unknown_backend() -> None:
    with pytest.raises(ValueError, match="Unbekanntes Backend"):
        hardware.recommended_pytorch_pip_command("legacy")


def test_torch_tensor_probe_cpu() -> None:
    result = hardware.torch_tensor_probe(torch.device("cpu"))

    assert result.ok
    assert result.device == "cpu"
    assert "torch.rand(5, 3)" in result.detail


def test_pytorch_runtime_summary_contains_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(hardware, "xpu_available", lambda: False)

    summary = hardware.pytorch_runtime_summary("auto")

    assert "PyTorch Runtime Probe" in summary
    assert "Python Environment:" in summary
    assert "Projektlokal:" in summary
    assert "Distributed: single process" in summary
    assert "Tensor-Probe cpu: ok" in summary


def test_pytorch_runtime_summary_reports_invalid_distributed_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(hardware, "xpu_available", lambda: False)
    monkeypatch.setenv("WORLD_SIZE", "zwei")

    summary = hardware.pytorch_runtime_summary("auto")

    assert "Distributed: ungueltig" in summary


def test_format_cuda_memory_summary_reports_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    assert hardware.format_cuda_memory_summary(torch.device("cpu")) == "cuda_mem=unavailable"


def test_synchronize_if_cuda_only_synchronizes_cuda(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: calls.append(str(device)))

    hardware.synchronize_if_cuda(torch.device("cpu"))
    hardware.synchronize_if_cuda(torch.device("cuda:0"))

    assert calls == ["cuda:0"]
