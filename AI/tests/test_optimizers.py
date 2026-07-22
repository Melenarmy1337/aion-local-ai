from types import SimpleNamespace

import pytest
import torch

from aion.optimizers import (
    build_optimizer_regularization_report,
    create_optimizer,
    format_optimizer_regularization,
    optimizer_display_name,
)


def test_create_optimizer_uses_torch_adamw() -> None:
    parameter = torch.nn.Parameter(torch.tensor([1.0]))

    optimizer = create_optimizer(
        [parameter],
        optimizer_choice="adamw",
        learning_rate=0.001,
        weight_decay=0.1,
    )

    assert isinstance(optimizer, torch.optim.AdamW)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.001)
    assert optimizer.param_groups[0]["weight_decay"] == pytest.approx(0.1)


def test_optimizer_regularization_report_marks_adamw_as_decoupled() -> None:
    parameter = torch.nn.Parameter(torch.ones(3, 2))
    optimizer = create_optimizer(
        [parameter],
        optimizer_choice="adamw",
        learning_rate=0.001,
        weight_decay=0.1,
    )

    report = build_optimizer_regularization_report(optimizer, "adamw")

    assert report.decoupled_weight_decay is True
    assert report.parameters_total == 6
    assert report.parameters_with_weight_decay == 6
    assert report.parameters_without_weight_decay == 0
    assert report.learning_rates == pytest.approx((0.001,))
    assert report.weight_decays == pytest.approx((0.1,))
    assert report.as_dict()["decoupled_weight_decay"] is True
    assert "decoupled_weight_decay=ja" in format_optimizer_regularization(report)


def test_optimizer_regularization_report_counts_zero_weight_decay() -> None:
    parameter = torch.nn.Parameter(torch.ones(4))
    optimizer = create_optimizer(
        [parameter],
        optimizer_choice="adamw",
        learning_rate=0.001,
        weight_decay=0.0,
    )

    report = build_optimizer_regularization_report(optimizer, "adamw")

    assert report.parameters_total == 4
    assert report.parameters_with_weight_decay == 0
    assert report.parameters_without_weight_decay == 4
    assert "params_no_decay=4" in format_optimizer_regularization(report)


def test_create_optimizer_rejects_unknown_choice() -> None:
    parameter = torch.nn.Parameter(torch.tensor([1.0]))

    with pytest.raises(ValueError, match="optimizer"):
        create_optimizer(
            [parameter],
            optimizer_choice="sgd",  # type: ignore[arg-type]
            learning_rate=0.001,
            weight_decay=0.1,
        )


def test_create_optimizer_reports_missing_bitsandbytes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parameter = torch.nn.Parameter(torch.tensor([1.0]))

    def raise_import_error(_name: str) -> object:
        raise ImportError("missing")

    monkeypatch.setattr("aion.optimizers.importlib.import_module", raise_import_error)

    with pytest.raises(RuntimeError, match="bitsandbytes"):
        create_optimizer(
            [parameter],
            optimizer_choice="adamw8bit",
            learning_rate=0.001,
            weight_decay=0.1,
        )


def test_create_optimizer_uses_bitsandbytes_adamw8bit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, object]] = []

    class FakeAdamW8bit(torch.optim.SGD):
        def __init__(
            self,
            params: list[torch.nn.Parameter],
            *,
            lr: float,
            weight_decay: float,
            betas: tuple[float, float],
        ) -> None:
            calls.append({"lr": lr, "weight_decay": weight_decay, "betas": betas})
            super().__init__(params, lr=lr, weight_decay=weight_decay)

    fake_bnb = SimpleNamespace(optim=SimpleNamespace(AdamW8bit=FakeAdamW8bit))
    monkeypatch.setattr(
        "aion.optimizers.importlib.import_module",
        lambda _name: fake_bnb,
    )
    parameter = torch.nn.Parameter(torch.tensor([1.0]))

    optimizer = create_optimizer(
        [parameter],
        optimizer_choice="adamw8bit",
        learning_rate=0.002,
        weight_decay=0.03,
    )

    assert isinstance(optimizer, FakeAdamW8bit)
    assert calls == [{"lr": 0.002, "weight_decay": 0.03, "betas": (0.9, 0.95)}]


def test_optimizer_display_name() -> None:
    assert optimizer_display_name("adamw") == "AdamW (torch)"
    assert optimizer_display_name("adamw8bit") == "AdamW 8-bit (bitsandbytes)"
