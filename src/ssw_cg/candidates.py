"""Complete deterministic candidate catalogue; no sampling or truncation."""
from __future__ import annotations

from .environment import required_edges
from .models import Candidate, EventState, NetworkCase, TaskPath


def generate_candidates(case: NetworkCase, state: EventState,
                        return_stats: bool = False):
    groups = {kind: sorted((n for n in case.nodes.values()
                            if n.node_type == kind and n.node_id in state.available_nodes),
                           key=lambda n: n.node_id) for kind in "SDI"}
    result = {}
    statistics = {}
    for task in case.tasks:
        paths = []
        stats = {"raw_candidates": 0, "capability_filtered": 0,
                 "communication_filtered": 0, "deadline_filtered": 0,
                 "final_candidates": 0}
        for s in groups["S"]:
            for d in groups["D"]:
                for i in groups["I"]:
                    path = TaskPath(task.task_id, s.node_id, d.node_id, i.node_id)
                    ts, sd, di, it = required_edges(task, path.resources)
                    if ts not in case.edges or it not in case.edges:
                        continue
                    stats["raw_candidates"] += 1
                    if any(n.capability < minimum for n, minimum in
                           zip((s, d, i), task.min_capability)):
                        stats["capability_filtered"] += 1
                        continue
                    if sd not in state.candidate_links or di not in state.candidate_links:
                        stats["communication_filtered"] += 1
                        continue
                    fresh = tuple(k for k in (sd, di) if k not in state.baseline_active_links)
                    new_resources = sum(v not in state.baseline_enabled_resources for v in path.resources)
                    new_assignments = sum((v, task.task_id) not in state.baseline_assignments
                                          for v in path.resources)
                    time = (s.processing_time_s + d.processing_time_s + i.processing_time_s +
                            case.edges[sd].delay_s + case.edges[di].delay_s +
                            len(fresh) * case.assumptions["link_adjustment_duration_s"] +
                            new_resources * case.assumptions["activation_duration_s"] +
                            new_assignments * case.assumptions["task_bind_duration_s"])
                    if time > task.deadline_s:
                        stats["deadline_filtered"] += 1
                        continue
                    paths.append(Candidate(len(paths) + 1, path, (sd, di),
                                           s.capability * d.capability * i.capability, time,
                                           fresh, sum(case.edges[k].change_cost for k in fresh)))
        result[task.task_id] = tuple(paths)
        stats["final_candidates"] = len(paths)
        statistics[task.task_id] = stats
    return (result, statistics) if return_stats else result
