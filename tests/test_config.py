import pytest
from pydantic import ValidationError

from vie_plugin_lap_surf.config import LapSurfConfig


def test_config_reads_prefixed_environment(monkeypatch):
    monkeypatch.setenv("LAP_SURF_CONF_THRESHOLD", "0.55")
    assert LapSurfConfig().conf_threshold == 0.55


def test_config_rejects_invalid_threshold(monkeypatch):
    monkeypatch.setenv("LAP_SURF_CONF_THRESHOLD", "-0.1")
    with pytest.raises(ValidationError):
        LapSurfConfig()
