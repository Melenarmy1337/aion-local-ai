from pathlib import Path

from aion.control import get_control_paths, set_control


def test_control_files_pause_resume_stop(tmp_path: Path) -> None:
    control_dir = tmp_path / "control"
    paths = get_control_paths(control_dir)

    assert "nein" in set_control("status", control_dir)
    set_control("pause", control_dir)
    assert paths.pause_file.exists()
    set_control("resume", control_dir)
    assert not paths.pause_file.exists()
    set_control("stop", control_dir)
    assert paths.stop_file.exists()
    set_control("clear-stop", control_dir)
    assert not paths.stop_file.exists()
