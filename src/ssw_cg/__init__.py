"""静态杀伤网实例生成、可行性核验和方案评价。"""

from .config import load_config
from .generator import generate_case
from .validator import validate_case
from .models import ConstructionSolution
from .evaluation import evaluate_solution

__all__ = ["load_config", "generate_case", "validate_case", "ConstructionSolution", "evaluate_solution"]
