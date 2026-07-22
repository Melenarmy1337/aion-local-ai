import json
from pathlib import Path

import pytest

from aion.grpo import (
    GrpoExample,
    build_grpo_reward_report,
    extract_boxed_answer,
    group_relative_advantages,
    load_grpo_jsonl_examples,
    parse_reward_weights,
    reward_boxed_answer,
    reward_think_answer_format,
)


def test_think_answer_format_reward_matches_required_blocks() -> None:
    examples = [
        GrpoExample(prompt="p", completion="<think>kurz</think><answer>42</answer>"),
        GrpoExample(prompt="p", completion="42"),
    ]

    assert reward_think_answer_format(examples) == [1.0, 0.0]


def test_boxed_answer_reward_compares_reference_answer() -> None:
    examples = [
        GrpoExample(prompt="p", completion="Antwort: \\boxed{4}", ground_truth="4"),
        GrpoExample(prompt="p", completion="Antwort: \\boxed{5}", ground_truth="4"),
        GrpoExample(prompt="p", completion="keine Box", ground_truth="4"),
    ]

    assert extract_boxed_answer(examples[0].completion) == "4"
    assert reward_boxed_answer(examples) == [1.0, 0.0, 0.0]


def test_group_relative_advantages_are_normalized_per_prompt_group() -> None:
    advantages = group_relative_advantages([1.0, 3.0, 10.0, 10.0], num_generations=2)

    assert advantages == [-1.0, 1.0, 0.0, 0.0]


def test_group_relative_advantages_requires_complete_groups() -> None:
    with pytest.raises(ValueError, match="num_generations"):
        group_relative_advantages([1.0, 2.0, 3.0], num_generations=2)


def test_reward_report_combines_weighted_rewards() -> None:
    examples = [
        GrpoExample(
            prompt="p",
            completion="<think>a</think><answer>\\boxed{4}</answer>",
            ground_truth="4",
            completion_ids=(1, 2, 3),
        ),
        GrpoExample(
            prompt="p",
            completion="<answer>\\boxed{5}</answer>",
            ground_truth="4",
            completion_ids=(1,),
        ),
    ]

    report = build_grpo_reward_report(
        examples,
        reward_names=("think-answer-format", "boxed-answer", "length-tokens"),
        reward_weights=(2.0, 3.0, 0.5),
        num_generations=2,
    )

    assert report.rewards == [6.5, 0.5]
    assert report.advantages == [1.0, -1.0]
    assert report.metrics["reward_think_answer_format_mean"] == 0.5
    assert report.metrics["reward_boxed_answer_mean"] == 0.5


def test_load_grpo_jsonl_examples_accepts_chat_shapes(tmp_path: Path) -> None:
    path = tmp_path / "grpo.jsonl"
    rows = [
        {
            "prompt": [{"role": "user", "content": "Was ist 2+2?"}],
            "completion": [{"role": "assistant", "content": "\\boxed{4}"}],
            "ground_truth": "4",
            "completion_ids": [1, 2, 3],
        }
    ]
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")

    examples = load_grpo_jsonl_examples(path)

    assert examples == [
        GrpoExample(
            prompt="Was ist 2+2?",
            completion="\\boxed{4}",
            ground_truth="4",
            completion_ids=(1, 2, 3),
        )
    ]


def test_parse_reward_weights_requires_matching_length() -> None:
    assert parse_reward_weights("1,0.5", ("a", "b")) == (1.0, 0.5)
    with pytest.raises(ValueError, match="genau so viele"):
        parse_reward_weights("1,0.5", ("a",))
