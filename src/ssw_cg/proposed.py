"""Optional capacity-aware variation using the same NSGA-II framework."""
from .nsga2 import run as _run


def run(problem, seed, population_size, max_fes, guided=True, mutation_rate=.1):
    return _run(problem, seed, population_size, max_fes, guided, mutation_rate)
