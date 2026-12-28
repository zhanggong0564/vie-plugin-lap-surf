"""Cython Pydantic method compatibility contract tests for lap-surf."""

from vie_plugin_lap_surf.config import LapSurfConfig


def test_pydantic_models_declare_method_ignored_types_for_cython():
    assert isinstance(
        LapSurfConfig.runner_models,
        LapSurfConfig.model_config["ignored_types"],
    )
