from aion.runtime import (
    format_python_environment_summary,
    local_python_executable,
    project_path,
    project_root,
    python_environment_info,
)


def test_project_root_points_to_ai_folder() -> None:
    assert project_root().name == "AI"


def test_project_path_joins_inside_project_root() -> None:
    assert project_path("logs") == project_root() / "logs"
    assert project_path("models", "test") == project_root() / "models" / "test"


def test_local_python_executable_is_inside_project_runtime() -> None:
    executable = local_python_executable()

    assert ".runtime" in executable.parts
    assert executable.name in {"python.exe", "python"}


def test_python_environment_info_reports_current_interpreter() -> None:
    info = python_environment_info()

    assert info.executable.name in {"python.exe", "python"}
    assert info.prefix
    assert info.base_prefix
    assert isinstance(info.is_virtual_environment, bool)
    assert isinstance(info.is_project_local, bool)


def test_format_python_environment_summary_contains_venv_contract() -> None:
    summary = format_python_environment_summary()

    assert "Python Environment:" in summary
    assert "Executable:" in summary
    assert "Projektlokal:" in summary
    assert "Virtuelle Umgebung:" in summary
    assert "sys.prefix:" in summary
    assert "sys.base_prefix:" in summary
    assert "pyvenv.cfg:" in summary
