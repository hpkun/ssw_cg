"""Complete deterministic candidate catalogue; no sampling or truncation."""
from __future__ import annotations

from .environment import required_edges
from .models import Candidate, EventState, NetworkCase, TaskPath


def generate_candidates(case: NetworkCase, state: EventState) -> dict[str, tuple[Candidate, ...]]:
    groups = {kind: sorted((n for n in case.nodes.values()
                            if n.node_type == kind and n.node_id in state.available_nodes),
                           key=lambda n: n.node_id) for kind in "SDI"}
    result = {}
    for task in case.tasks:
        paths = []
        for s in groups["S"]:
            if s.capability < task.min_capability[0]:
                continue
            for d in groups["D"]:
                if d.capability < task.min_capability[1]:
                    continue
                for i in groups["I"]:
                    if i.capability < task.min_capability[2]:
                        continue
                    path = TaskPath(task.task_id, s.node_id, d.node_id, i.node_id)
                    ts, sd, di, it = required_edges(task, path.resources)
                    if ts not in case.edges or it not in case.edges or sd not in state.candidate_links or di not in state.candidate_links:
                        continue
                    fresh = tuple(k for k in (sd, di) if k not in state.baseline_active_links)
                    time = (s.processing_time_s + d.processing_time_s + i.processing_time_s +
                            case.edges[sd].delay_s + case.edges[di].delay_s +
                            len(fresh) * case.assumptions["link_adjustment_duration_s"])
                    if time > task.deadline_s:
                        continue
                    paths.append(Candidate(len(paths) + 1, path, (sd, di),
                                           s.capability * d.capability * i.capability, time,
                                           fresh, sum(case.edges[k].change_cost for k in fresh)))
        result[task.task_id] = tuple(paths)
    return result
