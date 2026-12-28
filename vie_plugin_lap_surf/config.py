"""Typed lap-surf runtime configuration for the 2.0 ONNX Runtime plugin."""

from pydantic import Field
from pydantic_settings import SettingsConfigDict

from services.base import SceneSettings


class LapSurfConfig(SceneSettings):
    """搭接面场景配置。"""

    model_path: str = Field(
        default="./weights/lap_surf/rec_yolo_v2.onnx",
        min_length=1,
    )
    conf_threshold: float = Field(default=0.4, ge=0, le=1)
    nms_threshold: float = Field(default=0.5, ge=0, le=1)

    def runner_models(self) -> dict[str, str]:
        """Return role-to-ONNX path mapping for ``ScenarioBase.load_runners``."""
        return {"detector": self.model_path}

    # 在方法定义后取实际类型，兼容源码 function 和二进制 wheel 的 cyfunction。
    model_config = SettingsConfigDict(
        env_prefix="LAP_SURF_",
        env_file=".env",
        extra="ignore",
        ignored_types=(type(runner_models),),
    )


def get_weight_paths() -> list[str]:
    """列出当前场景部署需要的模型及元数据文件。"""
    return [LapSurfConfig().model_path]
