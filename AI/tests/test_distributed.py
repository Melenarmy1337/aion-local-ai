import pytest

from aion.distributed import (
    DistributedEnvironment,
    ddp_readiness_summary,
    distributed_environment_as_dict,
    distributed_environment_from_env,
    require_single_process_training,
)


def test_distributed_environment_defaults_to_single_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for name in ("RANK", "LOCAL_RANK", "WORLD_SIZE"):
        monkeypatch.delenv(name, raising=False)

    environment = distributed_environment_from_env()

    assert environment.rank == 0
    assert environment.local_rank == 0
    assert environment.world_size == 1
    assert not environment.enabled
    assert environment.is_main_process


def test_distributed_environment_reads_torchrun_variables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RANK", "2")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "4")

    environment = distributed_environment_from_env()

    assert environment.enabled
    assert environment.rank == 2
    assert environment.local_rank == 0
    assert environment.world_size == 4
    assert "world_size=4" in environment.describe()
    assert distributed_environment_as_dict(environment)["enabled"] is True


def test_single_process_guard_blocks_accidental_torchrun_training() -> None:
    environment = DistributedEnvironment(rank=1, local_rank=0, world_size=2)

    with pytest.raises(RuntimeError, match="Torchrun/DDP"):
        require_single_process_training(environment)


def test_distributed_environment_rejects_invalid_rank(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("RANK", "4")
    monkeypatch.setenv("LOCAL_RANK", "0")
    monkeypatch.setenv("WORLD_SIZE", "4")

    with pytest.raises(ValueError, match="RANK muss kleiner"):
        distributed_environment_from_env()


def test_ddp_readiness_summary_names_sampler_rule() -> None:
    summary = ddp_readiness_summary(DistributedEnvironment(rank=0, local_rank=0, world_size=1))

    assert "Single-Process" in summary
    assert "DistributedSampler" in summary
