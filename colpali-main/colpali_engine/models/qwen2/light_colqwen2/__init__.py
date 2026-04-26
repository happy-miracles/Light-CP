"""
Light-ColQwen2 模块
在 ColQwen2 基础上添加语义聚类功能，实现 768→64 的 token 压缩
"""

from .modeling_light_colqwen2 import LightColQwen2
from .processing_light_colqwen2 import LightColQwen2Processor

__all__ = [
    "LightColQwen2",
    "LightColQwen2Processor",
]
