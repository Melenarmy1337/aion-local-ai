from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

GRPO_REWARD_NAMES = (
    "length-chars",
    "length-tokens",
    "think-answer-format",
    "boxed-answer",
)
GRPO_SCALE_REWARDS = ("group", "none")

ScaleRewards = Literal["group", "none"]

_THINK_ANSWER_RE = re.compile(
    r"^\s*<think>.*?</think>\s*<answer>.*?</answer>\s*$",
    re.DOTALL,
)
_BOXED_RE = re.compile(r"\\boxed\{([^{}]*)\}")


@dataclass(frozen=True, slots=True)
class GrpoExample:
    prompt: str
    completion: str
    ground_truth: str | None = None
    completion_ids: tuple[int, ...] = ()


@dataclass(frozen=True, slots=True)
class GrpoRewardReport:
    reward_names: tuple[str, ...]
    reward_weights: tuple[float, ...]
    rewards: list[float]
    advantages: list[float]
    reward_columns: dict[str, list[float]]
    metrics: dict[str, float | int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "reward_names": list(self.reward_names),
            "reward_weights": list(self.reward_weights),
            "rewards": self.rewards,
            "advantages": self.advantages,
            "reward_columns": self.reward_columns,
            "metrics": self.metrics,
        }


def _mean(values: list[float]) -> float:
    if not values:
        return 0.0
    return sum(values) / len(values)


def _std(values: list[float]) -> float:
    if not values:
        return 0.0
    mean = _mean(values)
    return math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))


def _coerce_text(value: Any, field_name: str) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        pieces: list[str] = []
        for item in value:
            if isinstance(item, str):
                pieces.append(item)
            elif isinstance(item, dict):
                content = item.get("content")
                if isinstance(content, str):
                    pieces.append(content)
        if pieces:
            return "\n".join(pieces)
    raise ValueError(f"JSONL-Feld '{field_name}' muss Text oder Chat-Nachrichten enthalten.")


def _coerce_optional_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    return str(value)


def _coerce_completion_ids(value: Any) -> tuple[int, ...]:
    if value is None:
        return ()
    if not isinstance(value, list):
        raise ValueError("JSONL-Feld 'completion_ids' muss eine Integer-Liste sein.")
    ids: list[int] = []
    for item in value:
        if type(item) is not int:
            raise ValueError("JSONL-Feld 'completion_ids' muss nur Integer enthalten.")
        ids.append(item)
    return tuple(ids)


def load_grpo_jsonl_examples(path: Path, *, max_rows: int | None = None) -> list[GrpoExample]:
    if max_rows is not None and max_rows < 1:
        raise ValueError("max_rows muss mindestens 1 sein.")

    examples: list[GrpoExample] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            if max_rows is not None and len(examples) >= max_rows:
                break
            line = raw_line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Ungueltiges JSONL in Zeile {line_number}: {exc}") from exc
            if not isinstance(item, dict):
                raise ValueError(f"JSONL-Zeile {line_number} muss ein Objekt sein.")
            if "prompt" not in item or "completion" not in item:
                raise ValueError(f"JSONL-Zeile {line_number} braucht 'prompt' und 'completion'.")
            examples.append(
                GrpoExample(
                    prompt=_coerce_text(item["prompt"], "prompt"),
                    completion=_coerce_text(item["completion"], "completion"),
                    ground_truth=_coerce_optional_text(item.get("ground_truth")),
                    completion_ids=_coerce_completion_ids(item.get("completion_ids")),
                )
            )
    return examples


def parse_reward_weights(weights: str | None, reward_names: tuple[str, ...]) -> tuple[float, ...]:
    if weights is None or not weights.strip():
        return tuple(1.0 for _ in reward_names)
    parsed = tuple(float(item.strip()) for item in weights.split(",") if item.strip())
    if len(parsed) != len(reward_names):
        raise ValueError(
            "reward-weights muss genau so viele Werte enthalten wie --reward gesetzt wurde."
        )
    return parsed


def reward_length_chars(examples: list[GrpoExample]) -> list[float]:
    return [float(len(example.completion)) for example in examples]


def reward_length_tokens(examples: list[GrpoExample]) -> list[float]:
    values: list[float] = []
    for example in examples:
        if example.completion_ids:
            values.append(float(len(example.completion_ids)))
        else:
            values.append(float(len(example.completion.split())))
    return values


def reward_think_answer_format(examples: list[GrpoExample]) -> list[float]:
    return [1.0 if _THINK_ANSWER_RE.match(example.completion) else 0.0 for example in examples]


def extract_boxed_answer(text: str) -> str | None:
    match = _BOXED_RE.search(text)
    if not match:
        return None
    return match.group(1).strip()


def _normalize_answer(text: str | None) -> str | None:
    if text is None:
        return None
    return "".join(text.strip().split())


def reward_boxed_answer(examples: list[GrpoExample]) -> list[float]:
    values: list[float] = []
    for example in examples:
        prediction = _normalize_answer(extract_boxed_answer(example.completion))
        target = _normalize_answer(example.ground_truth)
        values.append(1.0 if prediction is not None and prediction == target else 0.0)
    return values


def compute_reward_columns(
    examples: list[GrpoExample],
    reward_names: tuple[str, ...],
) -> dict[str, list[float]]:
    columns: dict[str, list[float]] = {}
    for reward_name in reward_names:
        if reward_name not in GRPO_REWARD_NAMES:
            raise ValueError(f"Unbekannte GRPO-Reward-Funktion: {reward_name}")
        if reward_name == "length-chars":
            columns[reward_name] = reward_length_chars(examples)
        elif reward_name == "length-tokens":
            columns[reward_name] = reward_length_tokens(examples)
        elif reward_name == "think-answer-format":
            columns[reward_name] = reward_think_answer_format(examples)
        elif reward_name == "boxed-answer":
            columns[reward_name] = reward_boxed_answer(examples)
    return columns


def combine_weighted_rewards(
    reward_columns: dict[str, list[float]],
    reward_names: tuple[str, ...],
    reward_weights: tuple[float, ...],
) -> list[float]:
    if not reward_names:
        raise ValueError("Mindestens eine Reward-Funktion muss ausgewaehlt werden.")
    if len(reward_names) != len(reward_weights):
        raise ValueError("Reward-Namen und Reward-Gewichte passen nicht zusammen.")
    if not reward_columns[reward_names[0]]:
        return []

    rewards: list[float] = []
    for index in range(len(reward_columns[reward_names[0]])):
        value = 0.0
        for reward_name, weight in zip(reward_names, reward_weights, strict=True):
            value += reward_columns[reward_name][index] * weight
        rewards.append(value)
    return rewards


def group_relative_advantages(
    rewards: list[float],
    *,
    num_generations: int,
    scale_rewards: ScaleRewards = "group",
) -> list[float]:
    if num_generations < 1:
        raise ValueError("num_generations muss mindestens 1 sein.")
    if scale_rewards not in GRPO_SCALE_REWARDS:
        raise ValueError(f"scale_rewards muss eines von {GRPO_SCALE_REWARDS} sein.")
    if not rewards:
        return []
    if len(rewards) % num_generations != 0:
        raise ValueError(
            "Die Anzahl Beispiele muss durch num_generations teilbar sein, "
            "damit GRPO Gruppen pro Prompt bilden kann."
        )

    advantages: list[float] = []
    for offset in range(0, len(rewards), num_generations):
        group = rewards[offset : offset + num_generations]
        mean = _mean(group)
        std = _std(group)
        for reward in group:
            centered = reward - mean
            if scale_rewards == "none":
                advantages.append(centered)
            elif std <= 1e-12:
                advantages.append(0.0)
            else:
                advantages.append(centered / std)
    return advantages


def build_grpo_reward_report(
    examples: list[GrpoExample],
    *,
    reward_names: tuple[str, ...],
    reward_weights: tuple[float, ...],
    num_generations: int,
    scale_rewards: ScaleRewards = "group",
) -> GrpoRewardReport:
    reward_columns = compute_reward_columns(examples, reward_names)
    rewards = combine_weighted_rewards(reward_columns, reward_names, reward_weights)
    advantages = group_relative_advantages(
        rewards,
        num_generations=num_generations,
        scale_rewards=scale_rewards,
    )

    completion_chars = reward_length_chars(examples)
    completion_tokens = reward_length_tokens(examples)
    metrics: dict[str, float | int] = {
        "examples": len(examples),
        "num_generations": num_generations,
        "groups": len(rewards) // num_generations if num_generations else 0,
        "reward_mean": _mean(rewards),
        "reward_std": _std(rewards),
        "reward_min": min(rewards) if rewards else 0.0,
        "reward_max": max(rewards) if rewards else 0.0,
        "advantage_mean": _mean(advantages),
        "advantage_std": _std(advantages),
        "completion_chars_mean": _mean(completion_chars),
        "completion_tokens_mean": _mean(completion_tokens),
    }
    for reward_name, weight in zip(reward_names, reward_weights, strict=True):
        key = reward_name.replace("-", "_")
        metrics[f"reward_{key}_mean"] = _mean(reward_columns[reward_name])
        metrics[f"reward_{key}_weight"] = weight
    return GrpoRewardReport(
        reward_names=reward_names,
        reward_weights=reward_weights,
        rewards=rewards,
        advantages=advantages,
        reward_columns=reward_columns,
        metrics=metrics,
    )


def write_grpo_reward_report(report: GrpoRewardReport, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report.to_dict(), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
