"""第一阶段：静态杀伤网合成实例生成与核验。"""

from .config import load_config
from .generator import generate_case
from .validator import validate_case

__all__ = ["load_config", "generate_case", "validate_case"]
