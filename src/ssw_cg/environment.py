"""Load the sole fixed environment and construct directed relations."""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import replace
from math import dist, exp, isfinite, log1p
from pathlib import Path

from .models import NetworkCase, RelationEdge, ResourceNode, Task


def edge_id(relation: str, source: str, target: str) -> str:
    return f"{relation}:{source}:{target}"


def required_edges(task: Task, resources: tuple[str, str, str]) -> tuple[str, str, str, str]:
    s, d, i = resources
    return (edge_id("TS", task.target_id, s), edge_id("SD", s, d),
            edge_id("DI", d, i), edge_id("IT", i, task.target_id))


def detection_probability(distance_km: float, max_range_km: float) -> float:
    if not isfinite(distance_km) or not isfinite(max_range_km) or distance_km < 0 or max_range_km <= 0:
        raise ValueError("invalid detection distance or range")
    if distance_km > max_range_km:
        return 0.0
    return exp(-0.69 * (distance_km / max_range_km) ** 4)


def load_environment(path: str | Path | None = None) -> NetworkCase:
    filename = Path(path) if path else Path(__file__).resolve().parents[2] / "data/air_defense_32.json"
    raw = json.loads(filename.read_text(encoding="utf-8"))
    if (raw["spatial_unit"], raw["time_unit"]) != ("km", "s"):
        raise ValueError("units must be km and s")
    a = raw["assumptions"]
    for key in ("link_adjustment_duration_s",
                "task_bind_cost", "task_unbind_cost", "activation_duration_s", "task_bind_duration_s",
                "link_cost_fixed", "link_cost_log_coefficient"):
        if key not in a or not isinstance(a[key], (int, float)) or not isfinite(a[key]) or a[key] < 0:
            raise ValueError(f"missing or invalid assumption: {key}")
    for value in (raw["width_km"], raw["height_km"], *[x for n in raw["nodes"] for x in
                  (*n["position_km"], n.get("capacity", 0),
                   n.get("response_time_s", 0), n.get("range_km", 0), n.get("activation_cost", 0))],
                  *[x for t in raw["tasks"] for x in (t["weight"], t["deadline_s"])],
                  *[v for group in raw["relation_rules"].values() for v in group.values()]):
        if not isinstance(value, (int, float)) or not isfinite(value) or value < 0:
            raise ValueError("nonfinite or negative environment parameter")
    nodes = {r["id"]: ResourceNode(r["id"], r["type"], r["equipment"], tuple(r["position_km"]),
                                  r.get("capacity", 0),
                                  r.get("response_time_s", 0), r.get("range_km", 0),
                                  r.get("activation_cost", 0)) for r in raw["nodes"]}
    tasks = tuple(Task(r["id"], r["target_id"], r["weight"], r["threat"], r["deadline_s"],
                       tuple(r["initial"]))
                  for r in raw["tasks"])
    if any(task.weight <= 0 for task in tasks):
        raise ValueError("task weights must be positive")
    if (len(nodes) != 32 or Counter(n.node_type for n in nodes.values()) != Counter(S=7, D=5, I=8, T=12)
            or len(tasks) != 12 or len({t.task_id for t in tasks}) != 12):
        raise ValueError("invalid fixed environment counts")
    if any(x < 0 or x > raw["width_km"] or y < 0 or y > raw["height_km"]
           for n in nodes.values() for x, y in (n.position_km,)):
        raise ValueError("node outside region")
    if any(type(n.capacity) is not int or n.capacity <= 0 or n.response_time_s <= 0 or
           (n.node_type in "SI" and n.range_km <= 0) for n in nodes.values() if n.node_type in "SDI"):
        raise ValueError("invalid resource capacity, response time or range")
    edges: dict[str, RelationEdge] = {}
    rules = raw["relation_rules"]

    def add(rel: str, source: ResourceNode, target: ResourceNode, distance: float, delay: float = 0) -> None:
        cost = (a["link_cost_fixed"] + a["link_cost_log_coefficient"] * log1p(distance)
                if rel in ("SD", "DI") else 0)
        key = edge_id(rel, source.node_id, target.node_id)
        edges[key] = RelationEdge(key, source.node_id, target.node_id, rel, distance, delay, cost)

    groups = {k: [n for n in nodes.values() if n.node_type == k] for k in "SDIT"}
    for t in groups["T"]:
        for s in groups["S"]:
            d = dist(t.position_km, s.position_km)
            if d <= s.range_km:
                add("TS", t, s, d)
    for s in groups["S"]:
        for dnode in groups["D"]:
            d = dist(s.position_km, dnode.position_km)
            if d <= rules["SD"][s.equipment + "_km"]:
                add("SD", s, dnode, d, rules["SD"]["latency_base_s"] + d * rules["SD"]["latency_per_km_s"])
    for dnode in groups["D"]:
        for i in groups["I"]:
            d = dist(dnode.position_km, i.position_km)
            limit = rules["DI"]["fighter_km" if i.equipment.startswith("fighter") else "sam_km"]
            if d <= limit:
                add("DI", dnode, i, d, rules["DI"]["latency_base_s"] + d * rules["DI"]["latency_per_km_s"])
    for i in groups["I"]:
        for t in groups["T"]:
            d = dist(i.position_km, t.position_km)
            if d <= i.range_km:
                add("IT", i, t, d)
    active = set()
    loads = Counter()
    for task in tasks:
        if task.target_id not in nodes or nodes[task.target_id].node_type != "T":
            raise ValueError(f"invalid target for {task.task_id}")
        req = required_edges(task, task.initial_path)
        if any(k not in edges for k in req):
            raise ValueError(f"invalid initial path: {task.task_id}")
        initial_time = sum(nodes[v].response_time_s for v in task.initial_path) + sum(edges[k].delay_s for k in req[1:3])
        if initial_time > task.deadline_s:
            raise ValueError(f"initial deadline exceeded: {task.task_id}")
        active.update(req[1:3])
        loads.update(task.initial_path)
    if any(loads[k] > nodes[k].capacity for k in loads):
        raise ValueError("initial capacity exceeded")
    return NetworkCase(raw["environment_id"], nodes, tasks, edges, frozenset(active), a,
                       raw["width_km"], raw["height_km"])


def configure_case(case: NetworkCase, config: dict) -> NetworkCase:
    """Apply explicitly recorded sensitivity assumptions without editing base data."""
    mode = config.get("weight_mode", "equal")
    if mode not in ("equal", "threat"):
        raise ValueError("weight_mode must be equal or threat")
    tasks = case.tasks
    if mode == "threat":
        low, high = min(t.threat for t in tasks), max(t.threat for t in tasks)
        tasks = tuple(replace(t, weight=.5 + .5 * (t.threat - low) / (high - low)) for t in tasks)
    assumptions = dict(case.assumptions)
    for key in ("link_cost_log_coefficient", "activation_duration_s", "task_bind_duration_s",
                "link_adjustment_duration_s"):
        if key in config:
            if not isfinite(float(config[key])) or float(config[key]) < 0:
                raise ValueError(f"invalid assumption: {key}")
            assumptions[key] = float(config[key])
    coefficient = assumptions["link_cost_log_coefficient"]
    edges = {key: replace(edge, change_cost=assumptions["link_cost_fixed"] +
                          coefficient * log1p(edge.distance_km))
             if edge.relation in ("SD", "DI") else edge for key, edge in case.edges.items()}
    return replace(case, tasks=tasks, assumptions=assumptions, edges=edges)
