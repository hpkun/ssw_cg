"""Build a single event snapshot and its cost baseline."""
from __future__ import annotations

import json
from pathlib import Path

from .environment import required_edges
from .models import EventState, NetworkCase, TaskPath


def apply_event(case: NetworkCase, event: dict | str | Path | None = None) -> EventState:
    if isinstance(event, (str, Path)):
        event = json.loads(Path(event).read_text(encoding="utf-8"))
    event = event or {}
    bad_nodes = frozenset(event.get("failed_nodes", ()))
    bad_links = frozenset(event.get("failed_links", ()))
    if not bad_nodes <= {k for k, v in case.nodes.items() if v.node_type in "SDI"}:
        raise ValueError("failure contains invalid resource node")
    if not bad_links <= case.initial_active_links:
        raise ValueError("failure contains inactive or invalid communication link")
    available = frozenset(case.nodes) - bad_nodes
    candidate = frozenset(k for k in case.allowed_links - bad_links
                          if case.edges[k].source in available and case.edges[k].target in available)
    baseline_links = case.initial_active_links & candidate
    assignments = {}
    for task in case.tasks:
        path = TaskPath(task.task_id, *task.initial_path)
        req = required_edges(task, path.resources)
        assignments[task.task_id] = path if (set(path.resources) <= available and
                                               set(req[1:3]) <= baseline_links) else None
    enabled = frozenset(v for task in case.tasks for v in task.initial_path if v in available)
    return EventState(available, bad_links, candidate, baseline_links, assignments, enabled)
