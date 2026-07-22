from pathlib import Path

from aion.path_utils import is_relative_to_path, relative_to_or_self, to_path


def test_to_path_expands_relative_paths_against_base(tmp_path: Path) -> None:
    assert to_path("data/train.txt", base=tmp_path) == tmp_path / "data" / "train.txt"


def test_relative_to_or_self_resolves_dot_dot_before_relative_display(
    tmp_path: Path,
) -> None:
    data = tmp_path / "data"
    data.mkdir()
    file_path = data / "sample.txt"
    file_path.write_text("Aion\n", encoding="utf-8")
    messy_path = data / ".." / "data" / "sample.txt"

    assert relative_to_or_self(messy_path, tmp_path) == Path("data/sample.txt")


def test_is_relative_to_path_uses_resolved_paths(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir()
    messy_path = data / ".." / "data"

    assert is_relative_to_path(messy_path, tmp_path)
    assert not is_relative_to_path(tmp_path.parent, data)
