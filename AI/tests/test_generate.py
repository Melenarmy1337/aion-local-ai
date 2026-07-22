import json
from pathlib import Path

import pytest

from aion.generate import (
    DEFAULT_TEMPERATURE,
    REASONING_TEMPERATURE,
    REASONING_TOP_P,
    UNKNOWN_ANSWER,
    build_few_shot_prompt,
    build_generation_prompt,
    build_grounded_prompt,
    build_json_output_prompt,
    clean_generated_text,
    coerce_json_output,
    generate_text,
    read_few_shot_examples,
    read_grounding_context_files,
    resolve_decoding_settings,
    resolve_generation_settings,
)


def test_reasoning_generation_defaults() -> None:
    temperature, top_p = resolve_generation_settings(
        temperature=None,
        top_p=None,
        reasoning_mode=True,
    )

    assert temperature == REASONING_TEMPERATURE
    assert top_p == REASONING_TOP_P


def test_standard_generation_defaults() -> None:
    temperature, top_p = resolve_generation_settings(
        temperature=None,
        top_p=None,
        reasoning_mode=False,
    )

    assert temperature == DEFAULT_TEMPERATURE
    assert top_p is None


def test_auto_decoding_prefers_beam_when_num_beams_gt_one() -> None:
    settings = resolve_decoding_settings(
        decoding_strategy="auto",
        temperature=0.8,
        num_beams=3,
    )

    assert settings.strategy == "beam"
    assert settings.num_beams == 3


def test_auto_decoding_uses_greedy_for_zero_temperature() -> None:
    settings = resolve_decoding_settings(
        decoding_strategy="auto",
        temperature=0.0,
        num_beams=1,
    )

    assert settings.strategy == "greedy"
    assert settings.num_beams == 1


def test_decoding_rejects_invalid_combinations() -> None:
    with pytest.raises(ValueError, match="Beam Search"):
        resolve_decoding_settings(
            decoding_strategy="beam",
            temperature=0.8,
            num_beams=1,
        )

    with pytest.raises(ValueError, match="num_beams"):
        resolve_decoding_settings(
            decoding_strategy="sample",
            temperature=0.8,
            num_beams=2,
        )

    with pytest.raises(ValueError, match="Temperatur"):
        resolve_decoding_settings(
            decoding_strategy="sample",
            temperature=0.0,
            num_beams=1,
        )


def test_build_generation_prompt_adds_think_prefix_once() -> None:
    prompt = build_generation_prompt("Loese die Aufgabe", reasoning_mode=True)

    assert prompt.endswith("<think>\n")
    assert build_generation_prompt(prompt, reasoning_mode=True) == prompt


def test_few_shot_examples_are_loaded_in_order_and_prefixed(tmp_path: Path) -> None:
    examples_file = tmp_path / "examples.jsonl"
    examples_file.write_text(
        '{"prompt":"Deutsch: Haus\\nEnglisch: ","completion":"house"}\n'
        '{"prompt":"Deutsch: Baum\\nEnglisch: ","completion":"tree"}\n',
        encoding="utf-8",
    )

    examples = read_few_shot_examples(examples_file, max_examples=1)

    assert examples == [("Deutsch: Haus\nEnglisch: ", "house")]
    assert build_few_shot_prompt("Deutsch: Wasser\nEnglisch: ", examples) == (
        "Deutsch: Haus\nEnglisch: house\n\nDeutsch: Wasser\nEnglisch: "
    )


def test_read_grounding_context_files_respects_total_budget(tmp_path: Path) -> None:
    first = tmp_path / "first.md"
    second = tmp_path / "second.md"
    first.write_text("abcde", encoding="utf-8")
    second.write_text("fghij", encoding="utf-8")

    contexts = read_grounding_context_files([first, second], max_chars=7)

    assert contexts == [(first, "abcde"), (second, "fg")]


def test_build_grounded_prompt_can_force_unknown_answer() -> None:
    prompt = build_grounded_prompt(
        "Was ist die Antwort?",
        [(Path("quelle.md"), "Nur diese Fakten.")],
        strict_grounding=True,
    )

    assert UNKNOWN_ANSWER in prompt
    assert "quelle.md" in prompt
    assert "Nur diese Fakten." in prompt


def test_build_json_output_prompt_requests_api_fields() -> None:
    prompt = build_json_output_prompt("Was steht in den Quellen?")

    assert '"answer"' in prompt
    assert '"confidence"' in prompt
    assert '"unknown"' in prompt
    assert "Was steht in den Quellen?" in prompt


def test_coerce_json_output_keeps_valid_json_object() -> None:
    output = coerce_json_output('{"answer":"ok","unknown":false}')

    assert json.loads(output) == {
        "answer": "ok",
        "unknown": False,
        "confidence": None,
    }


def test_coerce_json_output_wraps_plain_text() -> None:
    output = coerce_json_output("Belegte Antwort.")

    assert json.loads(output) == {
        "answer": "Belegte Antwort.",
        "confidence": None,
        "unknown": False,
    }


def test_strict_grounding_without_context_returns_unknown_without_checkpoint() -> None:
    text = generate_text(
        Path("checkpoints/does-not-exist.pt"),
        "Was steht in den Quellen?",
        strict_grounding=True,
        context_files=[],
    )

    assert text == UNKNOWN_ANSWER


def test_strict_grounding_json_without_context_returns_unknown_without_checkpoint() -> None:
    text = generate_text(
        Path("checkpoints/does-not-exist.pt"),
        "Was steht in den Quellen?",
        strict_grounding=True,
        context_files=[],
        json_output=True,
    )

    assert json.loads(text) == {
        "answer": UNKNOWN_ANSWER,
        "confidence": None,
        "unknown": True,
    }


def test_generate_rejects_unknown_backend() -> None:
    try:
        generate_text(
            Path("checkpoints/does-not-exist.pt"),
            "Hallo",
            inference_backend="fantasie",
        )
    except ValueError as exc:
        assert "inference_backend" in str(exc)
    else:
        raise AssertionError("ValueError erwartet")


def test_openvino_backend_uses_prepared_prompt(monkeypatch, tmp_path: Path) -> None:
    calls = {}

    def fake_generate_text_openvino(checkpoint, prepared_prompt, **kwargs):
        calls["checkpoint"] = checkpoint
        calls["prompt"] = prepared_prompt
        calls["kwargs"] = kwargs
        return "Antwort"

    monkeypatch.setattr(
        "aion.generate.generate_text_openvino",
        fake_generate_text_openvino,
    )
    examples_file = tmp_path / "examples.jsonl"
    examples_file.write_text(
        '{"prompt":"Frage: 1 + 1 = ","completion":"2"}\n',
        encoding="utf-8",
    )

    text = generate_text(
        Path("checkpoints/does-not-exist.pt"),
        "Hallo",
        inference_backend="openvino",
        openvino_device="CPU",
        max_new_tokens=3,
        temperature=0.0,
        few_shot_file=examples_file,
    )

    assert text == "Antwort"
    assert calls["prompt"].startswith("Frage: 1 + 1 = 2\n\nHallo")
    assert calls["kwargs"]["openvino_device"] == "CPU"
    assert calls["kwargs"]["max_new_tokens"] == 3
    assert calls["kwargs"]["decoding_strategy"] == "greedy"
    assert calls["kwargs"]["num_beams"] == 1


def test_clean_generated_text_removes_artifacts_but_keeps_unicode() -> None:
    text = clean_generated_text("Hallo\x00  Welt\ufffd\nKI 😊\x1f")

    assert text == "Hallo Welt\nKI 😊"
