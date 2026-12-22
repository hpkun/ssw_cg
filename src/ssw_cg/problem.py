"""One shared integer encoding, deterministic decoding and three objectives."""
from __future__ import annotations

from collections import Counter

from .models import Candidate, DecodedSolution, EventState, Individual, NetworkCase


class Problem:
    def __init__(self, case: NetworkCase, state: EventState,
                 candidates: dict[str, tuple[Candidate, ...]]):
        self.case, self.state, self.candidates = case, state, candidates
        self.tasks = case.tasks
        self.null_time = max(t.deadline_s for t in self.tasks) + 1
        self.baseline_assignments = frozenset((v, task_id)
                                              for task_id, path in state.baseline_assignments.items()
                                              if path for v in path.resources)

    def decode(self, chromosome: tuple[int, ...]) -> DecodedSolution:
        if len(chromosome) != len(self.tasks):
            raise ValueError("wrong chromosome length")
        paths, times, complete, assignments, links = {}, {}, {}, set(), set(self.state.baseline_active_links)
        loads = Counter()
        for task, gene in zip(self.tasks, chromosome):
            choices = self.candidates[task.task_id]
            if type(gene) is not int or not 0 <= gene <= len(choices):
                raise ValueError(f"invalid gene for {task.task_id}")
            candidate = choices[gene - 1] if gene else None
            paths[task.task_id] = candidate.path if candidate else None
            complete[task.task_id] = candidate is not None
            times[task.task_id] = candidate.time_s if candidate else 0.0
            if candidate:
                for v in candidate.path.resources:
                    assignments.add((v, task.task_id))
                    loads[v] += 1
                links.update(candidate.links)
        enabled = frozenset(loads)
        return DecodedSolution(paths, frozenset(assignments), frozenset(links), enabled,
                               enabled - self.state.baseline_enabled_resources, dict(loads), complete, times)

    def evaluate(self, chromosome: tuple[int, ...]) -> Individual:
        decoded = self.decode(chromosome)
        benefit = sum(task.weight * self.candidates[task.task_id][gene - 1].benefit
                      for task, gene in zip(self.tasks, chromosome) if gene)
        a = self.case.assumptions
        added = decoded.assignments - self.baseline_assignments
        removed = self.baseline_assignments - decoded.assignments
        assignment_cost = len(added) * a["task_bind_cost"] + len(removed) * a["task_unbind_cost"]
        link_cost = sum(self.case.edges[k].change_cost for k in
                        decoded.active_links - self.state.baseline_active_links)
        resource_cost = sum(self.case.nodes[v].activation_cost for v in decoded.new_resources)
        use_cost = sum(self.case.nodes[v].use_cost for v, _ in decoded.assignments)
        weight = sum(t.weight for t in self.tasks if decoded.completion[t.task_id])
        time = (sum(t.weight * decoded.times[t.task_id] for t in self.tasks) / weight
                if weight else self.null_time)
        cv = sum(max(0, load - self.case.nodes[v].capacity) / max(self.case.nodes[v].capacity, 1e-12)
                 for v, load in decoded.loads.items())
        return Individual(tuple(chromosome), (-benefit, assignment_cost + link_cost + resource_cost + use_cost, time), cv)
