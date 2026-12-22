from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ResourceNode:
    node_id: str
    node_type: str
    equipment: str
    position_km: tuple[float, float]
    capability: float
    capacity: float
    processing_time_s: float
    range_km: float
    activation_cost: float
    use_cost: float = 0.0


@dataclass(frozen=True)
class Task:
    task_id: str
    target_id: str
    weight: float
    threat: int
    deadline_s: float
    min_capability: tuple[float, float, float]
    initial_path: tuple[str, str, str]


@dataclass(frozen=True)
class RelationEdge:
    edge_id: str
    source: str
    target: str
    relation: str
    distance_km: float
    delay_s: float
    change_cost: float


@dataclass(frozen=True)
class TaskPath:
    task_id: str
    sensor_id: str
    decision_id: str
    influencer_id: str

    @property
    def resources(self) -> tuple[str, str, str]:
        return self.sensor_id, self.decision_id, self.influencer_id


@dataclass(frozen=True)
class Candidate:
    number: int
    path: TaskPath
    links: tuple[str, str]
    benefit: float
    time_s: float
    new_links: tuple[str, ...]
    link_cost: float


@dataclass(frozen=True)
class NetworkCase:
    environment_id: str
    nodes: dict[str, ResourceNode]
    tasks: tuple[Task, ...]
    edges: dict[str, RelationEdge]
    initial_active_links: frozenset[str]
    assumptions: dict
    width_km: float
    height_km: float

    @property
    def allowed_links(self) -> frozenset[str]:
        return frozenset(k for k, e in self.edges.items() if e.relation in ("SD", "DI"))


@dataclass(frozen=True)
class EventState:
    available_nodes: frozenset[str]
    failed_nodes: frozenset[str]
    failed_links: frozenset[str]
    recoverable_links: frozenset[str]
    blocked_links: frozenset[str]
    candidate_links: frozenset[str]
    baseline_active_links: frozenset[str]
    baseline_assignments: frozenset[tuple[str, str]]
    baseline_paths: dict[str, TaskPath]
    affected_tasks: frozenset[str]
    baseline_enabled_resources: frozenset[str]


@dataclass(frozen=True)
class DecodedSolution:
    paths: dict[str, TaskPath | None]
    assignments: frozenset[tuple[str, str]]
    active_links: frozenset[str]
    enabled_resources: frozenset[str]
    new_resources: frozenset[str]
    new_assignments: frozenset[tuple[str, str]]
    removed_assignments: frozenset[tuple[str, str]]
    new_links: frozenset[str]
    loads: dict[str, int]
    completion: dict[str, bool]
    times: dict[str, float]
    cost_breakdown: dict[str, float]
    change_counts: dict[str, int]


@dataclass
class Individual:
    chromosome: tuple[int, ...]
    objectives: tuple[float, float, float]
    cv: float
    rank: int = 0
    crowding: float = 0.0
