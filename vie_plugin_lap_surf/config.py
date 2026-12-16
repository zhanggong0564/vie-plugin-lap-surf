from pydantic import Field
from pydantic_settings import SettingsConfigDict

from services.base import SceneSettings


class LapSurfConfig(SceneSettings):
    """搭接面场景配置（原 config/lap_surf_conf.py，迁入插件自描述）。"""

    model_config = SettingsConfigDict(
        env_prefix="LAP_SURF_",
        env_file=".env",
        extra="ignore",
    )

    model_path: str = "./weights/lap_surf/rec_yolo_v2.onnx"
    conf_threshold: float = Field(default=0.4, ge=0, le=1)

    @property
    def confThreshold(self) -> float:
        """Compatibility alias for the legacy scene configuration."""

        return self.conf_threshold


def get_weight_paths() -> list[str]:
    """列出当前场景部署需要的模型及元数据文件。"""
    settings = LapSurfConfig()
    return [
        settings.model_path,
    ]
