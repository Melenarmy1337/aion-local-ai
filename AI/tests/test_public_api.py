import inspect

import aion.ai_principles_support as ai_principles_support
import aion.changelog as changelog
import aion.deepspeed_support as deepspeed_support
import aion.docker_support as docker_support
import aion.dvc_support as dvc_support
import aion.flax_support as flax_support
import aion.git_support as git_support
import aion.hydra_support as hydra_support
import aion.jax_support as jax_support
import aion.json_types as json_types
import aion.maxtext_support as maxtext_support
import aion.meta_llama_support as meta_llama_support
import aion.microsoft_responsible_ai_support as microsoft_responsible_ai_support
import aion.mkdocs_support as mkdocs_support
import aion.mlflow_support as mlflow_support
import aion.omegaconf_support as omegaconf_support
import aion.onnxruntime_support as onnxruntime_support
import aion.package_info as package_info
import aion.path_utils as path_utils
import aion.pip_audit_support as pip_audit_support
import aion.python_devguide_support as python_devguide_support
import aion.rich_support as rich_support
import aion.runtime as runtime
import aion.secrets_support as secrets_support
import aion.semantic_kernel_support as semantic_kernel_support
import aion.sphinx_support as sphinx_support
import aion.t5x_support as t5x_support
import aion.twelve_factor as twelve_factor
import aion.typer_support as typer_support


def _assert_pep257_summary_docstring(obj: object) -> None:
    docstring = inspect.getdoc(obj)
    assert docstring
    assert docstring.splitlines()[0].endswith(".")


def test_json_types_public_api_is_explicit() -> None:
    assert json_types.__all__ == ["JsonObject", "JsonPrimitive", "JsonValue"]


def test_path_utils_public_api_excludes_internal_helpers() -> None:
    assert path_utils.__all__ == [
        "PathInput",
        "is_relative_to_path",
        "relative_to_or_self",
        "resolve_path",
        "safe_resolve_path",
        "to_path",
    ]
    assert all(not name.startswith("_") for name in path_utils.__all__)


def test_runtime_public_api_excludes_internal_helpers() -> None:
    assert "project_root" in runtime.__all__
    assert "_find_pyvenv_cfg" not in runtime.__all__
    assert "_read_pyvenv_bool" not in runtime.__all__
    assert all(not name.startswith("_") for name in runtime.__all__)


def test_public_modules_have_pep257_summary_docstrings() -> None:
    for module in (
        changelog,
        ai_principles_support,
        deepspeed_support,
        docker_support,
        dvc_support,
        flax_support,
        git_support,
        hydra_support,
        jax_support,
        json_types,
        maxtext_support,
        meta_llama_support,
        mkdocs_support,
        microsoft_responsible_ai_support,
        mlflow_support,
        omegaconf_support,
        onnxruntime_support,
        package_info,
        path_utils,
        pip_audit_support,
        python_devguide_support,
        rich_support,
        runtime,
        secrets_support,
        semantic_kernel_support,
        sphinx_support,
        t5x_support,
        twelve_factor,
        typer_support,
    ):
        _assert_pep257_summary_docstring(module)


def test_exported_public_callables_have_pep257_summary_docstrings() -> None:
    for module in (
        changelog,
        ai_principles_support,
        deepspeed_support,
        docker_support,
        dvc_support,
        flax_support,
        git_support,
        hydra_support,
        jax_support,
        maxtext_support,
        meta_llama_support,
        mkdocs_support,
        microsoft_responsible_ai_support,
        mlflow_support,
        omegaconf_support,
        onnxruntime_support,
        package_info,
        path_utils,
        pip_audit_support,
        python_devguide_support,
        rich_support,
        runtime,
        secrets_support,
        semantic_kernel_support,
        sphinx_support,
        t5x_support,
        twelve_factor,
        typer_support,
    ):
        for name in module.__all__:
            obj = getattr(module, name)
            if inspect.isfunction(obj) or inspect.isclass(obj):
                _assert_pep257_summary_docstring(obj)
