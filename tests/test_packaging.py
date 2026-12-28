"""Binary wheel and editable install packaging contract tests for lap-surf."""

from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
import sysconfig

from Cython import Build
import pytest
import setuptools

from vie_plugin_lap_surf.config import LapSurfConfig


def _compile_module(source: Path, tmp_path: Path, module_name: str):
    target = tmp_path / f"{module_name}.py"
    shutil.copyfile(source, target)
    subprocess.run(
        [
            sys.executable,
            "-c",
            f"""
from setuptools import setup
from Cython.Build import cythonize
setup(ext_modules=cythonize("{target.name}", compiler_directives={{
    "language_level": "3", "annotation_typing": False,
}}))
""",
            "build_ext",
            "--inplace",
        ],
        cwd=tmp_path,
        check=True,
    )
    (extension,) = tmp_path.glob(f"{module_name}*.so")
    spec = spec_from_file_location(module_name, extension)
    assert spec is not None and spec.loader is not None
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pydantic_models_declare_method_ignored_types_for_cython():
    assert isinstance(
        LapSurfConfig.runner_models,
        LapSurfConfig.model_config["ignored_types"],
    )


def test_compiled_config_keeps_methods_under_cython(tmp_path):
    include_dir = sysconfig.get_path("include")
    if not include_dir or not (Path(include_dir) / "Python.h").is_file():
        pytest.skip("当前 Python 环境缺少 Python.h，跳过 Cython 编译测试")
    plugin_root = Path(__file__).resolve().parents[1]

    config_mod = _compile_module(
        plugin_root / "vie_plugin_lap_surf/config.py",
        tmp_path,
        "compiled_lap_surf_v2_config",
    )
    cfg = config_mod.LapSurfConfig(_env_file=None)
    assert cfg.runner_models() == {
        "detector": "./weights/lap_surf/rec_yolo_v2.onnx",
    }
    assert "runner_models" not in cfg.model_dump()


def test_plugin_uses_binary_wheel_build_contract(monkeypatch):
    plugin_root = Path(__file__).resolve().parents[1]
    setup_kwargs = {}
    cython_kwargs = {}

    def fake_setup(**kwargs):
        setup_kwargs.update(kwargs)

    def fake_cythonize(sources, **kwargs):
        cython_kwargs.update(kwargs)
        return sources

    monkeypatch.setattr(setuptools, "setup", fake_setup)
    monkeypatch.setattr(Build, "cythonize", fake_cythonize)
    monkeypatch.chdir(plugin_root)

    setup_globals = runpy.run_path(
        str(plugin_root / "setup.py"), run_name="__build_contract__"
    )

    sources = {Path(source).name for source in setup_kwargs["ext_modules"]}
    expected = {
        source.name
        for source in (plugin_root / "vie_plugin_lap_surf").glob("*.py")
        if source.name != "__init__.py"
    }
    assert sources == expected
    assert cython_kwargs == {
        "build_dir": "build",
        "compiler_directives": {
            "language_level": "3",
            "annotation_typing": False,
        },
    }
    assert setup_kwargs["cmdclass"]["build_py"] is setup_globals["BuildPyInitOnly"]


def test_editable_install_does_not_build_source_extensions(monkeypatch):
    plugin_root = Path(__file__).resolve().parents[1]
    setup_kwargs = {}

    monkeypatch.setattr(setuptools, "setup", lambda **kwargs: setup_kwargs.update(kwargs))
    monkeypatch.setattr(
        Build,
        "cythonize",
        lambda *_args, **_kwargs: pytest.fail(
            "editable install must not cythonize source files"
        ),
    )
    monkeypatch.setattr("sys.argv", ["setup.py", "editable_wheel"])
    monkeypatch.chdir(plugin_root)

    runpy.run_path(str(plugin_root / "setup.py"), run_name="__build_contract__")

    assert setup_kwargs["ext_modules"] == []
