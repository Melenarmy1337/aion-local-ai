import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))


def main() -> None:
    from aion.runtime import ensure_existing_base_executable

    ensure_existing_base_executable()

    from aion.gui import run_gui

    run_gui()


if __name__ == "__main__":
    main()
