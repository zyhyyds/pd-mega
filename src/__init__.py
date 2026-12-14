"""v3 推理方案代码骨架（从零设计）。

所有 kernel 相关实现均为接口骨架，需按目标硬件填充。
"""

from .config import H_CARD, L_CARD, MODEL_A, MODEL_B, SystemConfig
from .server import InferenceServer
from .types import Request

__all__ = ["H_CARD", "L_CARD", "MODEL_A", "MODEL_B", "SystemConfig", "InferenceServer", "Request"]
