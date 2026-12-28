"""Independent, neutral discrete resource allocation benchmark."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from math import isfinite
from random import Random


@dataclass(frozen=True)
class BenchmarkInstance:
    instance_id: str
    decision_dimension: int
    objective_count: int
    resource_capacities: tuple[int, ...]
    resource_costs: tuple[float, ...]
    service_times: tuple[tuple[float, ...], ...]
    benchmark_parameters: dict

    @property
    def resource_count(self) -> int:
        return len(self.resource_capacities)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict) -> "BenchmarkInstance":
        if set(raw) != set(cls.__dataclass_fields__):
            raise ValueError("Benchmark instance fields do not match")
        return cls(raw["instance_id"], raw["decision_dimension"], raw["objective_count"],
                   tuple(raw["resource_capacities"]), tuple(raw["resource_costs"]),
                   tuple(tuple(row) for row in raw["service_times"]),
                   raw["benchmark_parameters"])


@dataclass(frozen=True)
class BenchmarkCandidate:
    canonical_decision: tuple[int, ...]

    def to_dict(self) -> dict:
        return {"canonical_decision": list(self.canonical_decision)}

    @property
    def candidate_id(self) -> str:
        raw = json.dumps(self.canonical_decision, separators=(",", ":")).encode("ascii")
        return hashlib.sha256(raw).hexdigest()


@dataclass(frozen=True)
class BenchmarkEvaluation:
    feasible: bool
    objective_vector: tuple[float, float, float]
    violation_degree: float
    loads: tuple[int, ...]


@dataclass(frozen=True)
class BenchmarkMember:
    candidate: BenchmarkCandidate
    evaluation: BenchmarkEvaluation


@dataclass(frozen=True)
class BenchmarkRunResult:
    instance_id: str
    algorithm: str
    search_seed: int
    fe: int
    elapsed_seconds: float
    verification_seconds: float
    feasible_evaluations: int
    verification_passed: int
    final_front: tuple[BenchmarkMember, ...]
    trace: tuple[dict, ...]
    parameters: dict
    feasible_objective_min: tuple[float, float, float]
    feasible_objective_max: tuple[float, float, float]


def make_benchmark_instance(seed: int, resource_count: int = 6,
                            decision_dimension: int = 12) -> BenchmarkInstance:
    if (type(seed) is not int or seed < 0 or resource_count < 2 or
            decision_dimension < 2 or resource_count > decision_dimension):
        raise ValueError("Invalid neutral benchmark dimensions or seed")
    rng = Random(f"neutral_allocation_v1:{seed}:{resource_count}:{decision_dimension}")
    base = (decision_dimension + resource_count - 1) // resource_count
    capacities = tuple(base + rng.randint(0, 2) for _ in range(resource_count))
    costs = tuple(float(rng.randint(3, 20)) for _ in range(resource_count))
    times = tuple(tuple(float(rng.randint(3, 25)) for _ in range(resource_count))
                  for _ in range(decision_dimension))
    return BenchmarkInstance(
        f"neutral_r{resource_count}_j{decision_dimension}_seed_{seed:04d}",
        decision_dimension, 3, capacities, costs, times,
        {"generator_version": "neutral_allocation_v1", "seed": seed,
         "resource_count": resource_count, "decision_dimension": decision_dimension})


def evaluate_benchmark(instance: BenchmarkInstance,
                       candidate: BenchmarkCandidate) -> BenchmarkEvaluation:
    decision = candidate.canonical_decision
    if (len(decision) != instance.decision_dimension or
            any(type(value) is not int or not 0 <= value < instance.resource_count
                for value in decision)):
        raise ValueError("Candidate must assign each job to one valid resource")
    loads = [0] * instance.resource_count
    time = cost = 0.0
    for job, resource in enumerate(decision):
        loads[resource] += 1
        time += instance.service_times[job][resource]
        cost += instance.resource_costs[resource]
    concentration = sum((load / instance.decision_dimension) ** 2 for load in loads)
    violation = sum(max(0, load - capacity) / capacity for load, capacity
                    in zip(loads, instance.resource_capacities))
    vector = (time, cost, concentration)
    if not all(isfinite(value) for value in vector) or not isfinite(violation):
        raise ValueError("Non-finite benchmark evaluation")
    return BenchmarkEvaluation(violation == 0.0, vector, violation, tuple(loads))


def random_feasible_candidate(instance: BenchmarkInstance, rng: Random) -> BenchmarkCandidate:
    jobs = list(range(instance.decision_dimension))
    rng.shuffle(jobs)
    remaining = list(instance.resource_capacities)
    decision = [0] * instance.decision_dimension
    for job in jobs:
        available = [resource for resource, capacity in enumerate(remaining) if capacity > 0]
        resource = rng.choice(available)
        decision[job] = resource
        remaining[resource] -= 1
    return BenchmarkCandidate(tuple(decision))


def random_candidate(instance: BenchmarkInstance, rng: Random) -> BenchmarkCandidate:
    return BenchmarkCandidate(tuple(rng.randrange(instance.resource_count)
                                    for _ in range(instance.decision_dimension)))


def neighbor_candidate(instance: BenchmarkInstance, candidate: BenchmarkCandidate,
                       rng: Random) -> BenchmarkCandidate:
    decision = list(candidate.canonical_decision)
    job = rng.randrange(instance.decision_dimension)
    previous = decision[job]
    resource = rng.randrange(instance.resource_count - 1)
    decision[job] = resource + (resource >= previous)
    return BenchmarkCandidate(tuple(decision))
