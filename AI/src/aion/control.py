from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class ControlPaths:
    control_dir: Path
    pause_file: Path
    stop_file: Path


def get_control_paths(
    control_dir: Path = Path("control"),
    pause_file: Path | None = None,
    stop_file: Path | None = None,
) -> ControlPaths:
    return ControlPaths(
        control_dir=control_dir,
        pause_file=pause_file or control_dir / "pause.flag",
        stop_file=stop_file or control_dir / "stop.flag",
    )


def set_control(action: str, control_dir: Path = Path("control")) -> str:
    paths = get_control_paths(control_dir)
    paths.control_dir.mkdir(parents=True, exist_ok=True)

    if action == "pause":
        paths.pause_file.write_text("pause\n", encoding="utf-8")
        return f"Pause angefordert: {paths.pause_file}"
    if action == "resume":
        if paths.pause_file.exists():
            paths.pause_file.unlink()
            return f"Training fortsetzen: Pause-Flag entfernt ({paths.pause_file})"
        return "Training fortsetzen: Pause war nicht aktiv."
    if action == "stop":
        paths.stop_file.write_text("stop\n", encoding="utf-8")
        return f"Stop angefordert: {paths.stop_file}"
    if action == "clear-stop":
        if paths.stop_file.exists():
            paths.stop_file.unlink()
            return f"Stop-Flag entfernt: {paths.stop_file}"
        return "Stop-Flag war nicht aktiv."
    if action == "status":
        pause = "ja" if paths.pause_file.exists() else "nein"
        stop = "ja" if paths.stop_file.exists() else "nein"
        return (
            f"Pause aktiv: {pause} | Stop aktiv: {stop} "
            "(nein bedeutet: es gibt kein Pause-/Stop-Flag im Control-Ordner.)"
        )
    raise ValueError(f"Unbekannte Control-Aktion: {action}")
