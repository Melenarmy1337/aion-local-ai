from pathlib import Path

from aion import accelerate_support


def test_accelerate_config_path_prefers_explicit_env(monkeypatch) -> None:
    expected = Path("C:/tmp/custom_accelerate.yaml")
    monkeypatch.setenv("ACCELERATE_CONFIG_FILE", str(expected))
    monkeypatch.setenv("HF_HOME", "C:/tmp/hf_home")

    assert accelerate_support.accelerate_default_config_path() == expected


def test_accelerate_config_path_uses_hf_home(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.delenv("ACCELERATE_CONFIG_FILE", raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path))

    assert (
        accelerate_support.accelerate_default_config_path()
        == tmp_path / "accelerate" / "default_config.yaml"
    )


def test_parse_accelerate_config_text_extracts_relevant_keys() -> None:
    config = """
    compute_environment: LOCAL_MACHINE
    distributed_type: MULTI_GPU
    mixed_precision: fp16
    use_cpu: false
    unknown_key: ignored
    """

    values = accelerate_support.parse_accelerate_config_text(config)

    assert values == {
        "compute_environment": "LOCAL_MACHINE",
        "distributed_type": "MULTI_GPU",
        "mixed_precision": "fp16",
        "use_cpu": "false",
    }


def test_accelerate_runtime_summary_reports_missing_package(monkeypatch) -> None:
    monkeypatch.setattr(
        accelerate_support.importlib.util,
        "find_spec",
        lambda name: None if name == "accelerate" else object(),
    )

    summary = accelerate_support.accelerate_runtime_summary()

    assert "Accelerate installiert: nein" in summary
    assert "pip install accelerate" in summary
    assert "write_basic_config" in summary
    assert "Accelerate-Launch-Training" in summary


def test_accelerate_runtime_summary_reports_config_values(monkeypatch, tmp_path: Path) -> None:
    config_path = tmp_path / "default_config.yaml"
    config_path.write_text(
        "\n".join(
            [
                "compute_environment: LOCAL_MACHINE",
                "distributed_type: MULTI_GPU",
                "mixed_precision: bf16",
                "gpu_ids: all",
            ]
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(accelerate_support, "accelerate_available", lambda: True)
    monkeypatch.setattr(accelerate_support, "accelerate_version", lambda: "9.9.9")
    monkeypatch.setenv("ACCELERATE_CONFIG_FILE", str(config_path))

    summary = accelerate_support.accelerate_runtime_summary()

    assert "Accelerate installiert: ja (9.9.9)" in summary
    assert f"Config-Datei: {config_path}" in summary
    assert "distributed_type: MULTI_GPU" in summary
    assert "mixed_precision: bf16" in summary
    assert "Single-Process-Pfad" in summary
