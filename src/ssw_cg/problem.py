"""One shared integer encoding, deterministic decoding and three objectives."""
from __future__ import annotations

from collections import Counter
from .environment import detection_probability, required_edges
from .models import Candidate, DecodedSolution, EventState, Individual, NetworkCase


class Problem:
    def __init__(self, case: NetworkCase, state: EventState,
                 candidates: dict[str, tuple[Candidate, ...]]):
        self.case, self.state, self.candidates = case, state, candidates
        self.tasks = case.tasks
        self.null_time = sum(t.weight * t.deadline_s for t in self.tasks) + 1
        self.baseline_assignments = state.baseline_assignments

    def baseline_chromosome(self) -> tuple[int, ...]:
        return (0,) * len(self.tasks)

    def decode(self, chromosome: tuple[int, ...]) -> DecodedSolution:
        if len(chromosome) != len(self.tasks):
            raise ValueError("wrong chromosome length")
        paths, times, complete, probabilities, assignments, links = {}, {}, {}, {}, set(), set(self.state.baseline_active_links)
        for task, gene in zip(self.tasks, chromosome):
            choices = self.candidates[task.task_id]
            if type(gene) is not int or not 0 <= gene <= len(choices):
                raise ValueError(f"invalid gene for {task.task_id}")
            candidate = choices[gene - 1] if gene else None
            intact = not gene and task.task_id not in self.state.affected_tasks
            path = candidate.path if candidate else (self.state.baseline_paths[task.task_id] if intact else None)
            paths[task.task_id] = path
            complete[task.task_id] = candidate is not None or intact
            times[task.task_id] = (candidate.time_s if candidate else
                sum(self.case.nodes[v].response_time_s for v in task.initial_path) +
                sum(self.case.edges[k].delay_s for k in required_edges(task, task.initial_path)[1:3])
                if intact else None)
            probabilities[task.task_id] = (candidate.detection_probability if candidate else
                detection_probability(self.case.edges[required_edges(task, task.initial_path)[0]].distance_km,
                                      self.case.nodes[task.initial_path[0]].range_km) if intact else None)
            if candidate:
                for v in candidate.path.resources:
                    assignments.add((v, task.task_id))
                links.update(candidate.links)
            else:
                assignments.update((v, task.task_id) for v in task.initial_path
                                   if (v, task.task_id) in self.baseline_assignments)
        loads = Counter(v for v, _ in assignments)
        enabled = frozenset(loads)
        selected = frozenset(assignments)
        added = selected - self.baseline_assignments
        removed = self.baseline_assignments - selected
        fresh_links = frozenset(links) - self.state.baseline_active_links
        new_resources = enabled - self.state.baseline_enabled_resources
        a = self.case.assumptions
        costs = {"assignment_cost": len(added) * a["task_bind_cost"] + len(removed) * a["task_unbind_cost"],
                 "link_cost": sum(self.case.edges[k].change_cost for k in fresh_links),
                 "resource_cost": sum(self.case.nodes[v].activation_cost for v in new_resources)}
        costs["total_cost"] = sum(costs.values())
        counts = {"new_assignments": len(added), "removed_assignments": len(removed),
                  "new_links": len(fresh_links), "new_resources": len(new_resources)}
        return DecodedSolution(paths, frozenset(assignments), frozenset(links), enabled,
                               new_resources, added, removed, fresh_links, dict(loads), complete, times, probabilities,
                               costs, counts)

    def evaluate(self, chromosome: tuple[int, ...]) -> Individual:
        decoded = self.decode(chromosome)
        benefit = sum(task.weight for task in self.tasks if decoded.completion[task.task_id])
        weight = sum(t.weight for t in self.tasks if decoded.completion[t.task_id])
        time = (sum(t.weight * decoded.times[t.task_id] for t in self.tasks if decoded.completion[t.task_id])
                if weight else self.null_time)
        cv = sum(max(0, load - self.case.nodes[v].capacity) / max(self.case.nodes[v].capacity, 1e-12)
                 for v, load in decoded.loads.items())
        return Individual(tuple(chromosome), (-benefit, decoded.cost_breakdown["total_cost"], time), cv)
