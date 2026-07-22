from pathlib import Path

from aion.openvino_backend import (
    OpenVINOCompileError,
    _device_is_available,
    _format_compile_error,
    _openvino_device_root,
    generate_text_openvino,
)


def test_openvino_device_root_handles_indexed_devices() -> None:
    assert _openvino_device_root("GPU.0") == "GPU"
    assert _openvino_device_root("AUTO:NPU,CPU") == "AUTO"


def test_openvino_device_is_available_accepts_device_family() -> None:
    assert _device_is_available("GPU", ["CPU", "GPU.0"])
    assert _device_is_available("NPU", ["CPU", "NPU"])
    assert _device_is_available("AUTO", [])
    assert not _device_is_available("NPU", ["CPU", "GPU.0"])


def test_openvino_npu_compile_error_explains_moe_limit() -> None:
    message = _format_compile_error("NPU", RuntimeError("SwapOperationWithGather failed"))

    assert "NPU" in message
    assert "Sparse-MoE" in message
    assert "CPU/GPU" in message


def test_openvino_npu_rejects_sparse_moe_before_compile(monkeypatch) -> None:
    class FakeTokenizer:
        vocab_size = 64

        def encode(self, text: str, *, add_bos: bool = False, add_eos: bool = False) -> list[int]:
            return [1, 2, 3]

        def decode(self, ids: list[int]) -> str:
            return "Hallo"

    class FakeConfig:
        context_length = 8
        use_moe = True
        vocab_size = FakeTokenizer.vocab_size

    class FakeModel:
        config = FakeConfig()

    monkeypatch.setattr("aion.openvino_backend._import_openvino", lambda: object())
    monkeypatch.setattr(
        "aion.openvino_backend.export_checkpoint_to_openvino",
        lambda checkpoint, openvino_model_path: None,
    )
    monkeypatch.setattr(
        "aion.openvino_backend.load_model_from_checkpoint",
        lambda checkpoint, map_location: (FakeModel(), {}),
    )
    monkeypatch.setattr(
        "aion.openvino_backend.load_tokenizer_for_checkpoint",
        lambda checkpoint, payload: FakeTokenizer(),
    )

    try:
        generate_text_openvino(
            checkpoint=Path("checkpoint.pt"),
            prepared_prompt="Hallo",
            openvino_device="NPU",
            max_new_tokens=1,
        )
    except OpenVINOCompileError as exc:
        assert "Sparse-MoE" in str(exc)
        assert "OpenVINO CPU/GPU" in str(exc)
    else:
        raise AssertionError("OpenVINOCompileError erwartet")
