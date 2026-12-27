"""Basic archive-based MOSA baseline; deliberately not an AMOSA reproduction."""
from __future__ import annotations

from dataclasses import dataclass
from math import exp, isfinite
from random import Random
from time import perf_counter
from typing import Callable

from .evaluation import evaluate_solution
from .models import ConstructionSolution, SyntheticCase
from .pareto import (ArchiveMember, ParetoArchive, canonical, canonical_solution_bytes,
                     dominates, solution_sha256)

ALGORITHM_VERSION = "mosa_baseline_v1"
Proposer = Callable[[SyntheticCase, ConstructionSolution, Random], ConstructionSolution]


@dataclass(frozen=True)
class MOSAConfig:
    max_evaluations: int = 200
    initial_temperature: float = 1.0
    min_temperature: float = 0.001
    cooling_factor: float = 0.95
    proposals_per_temperature: int = 10
    max_temperature_steps: int = 500
    hard_limit: int = 30
    soft_limit: int = 45
    trace_interval: int = 20
    mode: str = "mosa_baseline"

    def validate(self) -> None:
        for name in ("max_evaluations", "proposals_per_temperature", "max_temperature_steps",
                     "hard_limit", "soft_limit", "trace_interval"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.hard_limit > self.soft_limit:
            raise ValueError("hard_limit must not exceed soft_limit")
        if (not all(type(x) in (int, float) and isfinite(x) for x in
                    (self.initial_temperature, self.min_temperature, self.cooling_factor)) or
                not 0 < self.min_temperature < self.initial_temperature or
                not 0 < self.cooling_factor < 1):
            raise ValueError("invalid temperature schedule")
        if self.mode != "mosa_baseline":
            raise ValueError("only mosa_baseline is implemented")


@dataclass(frozen=True)
class MOSAResult:
    archive: tuple[ArchiveMember, ...]
    evaluations: int
    verification_evaluations: int
    search_seed: int
    status: str
    counts: dict[str, int | dict]
    trace: tuple[dict, ...]
    archive_progress: tuple[dict, ...]
    proposal_trace: tuple[dict, ...]
    violation_details: tuple[dict, ...]
    archive_rejections: tuple[dict, ...]
    verification: dict
    elapsed_seconds: float
    search_elapsed_seconds: float
    verification_elapsed_seconds: float
    total_elapsed_seconds: float
    config: MOSAConfig


def propose_neighbor(case: SyntheticCase, current: ConstructionSolution, rng: Random) -> ConstructionSolution:
    """One generic discrete assignment change; all constraints remain the evaluator's job."""
    return _propose_neighbor_detail(case, current, rng)[0]


def _propose_neighbor_detail(case: SyntheticCase, current: ConstructionSolution,
                             rng: Random) -> tuple[ConstructionSolution, dict]:
    j = rng.randrange(len(case.targets))
    sensors = list(current.sensor_by_target)
    commands = list(current.command_by_target)
    attacks = [list(group) for group in current.attackers_by_target]
    counts = {kind: sum(node.resource_type == kind for node in case.resources) for kind in "SDA"}
    kind = rng.choice("SDA")
    action = "none"
    if kind == "S" and counts["S"] > 1:
        alternatives = [s for s in range(counts["S"]) if s != sensors[j]]
        sensors[j] = rng.choice(alternatives)
        action = "replace"
    elif kind == "D" and counts["D"] > 1:
        alternatives = [d for d in range(counts["D"]) if d != commands[j]]
        commands[j] = rng.choice(alternatives)
        action = "replace"
    elif kind == "A":
        available = [a for a in range(counts["A"]) if a not in attacks[j]]
        actions = (["add"] if available else []) + (["remove"] if len(attacks[j]) > 1 else [])
        if available and attacks[j]:
            actions.append("replace")
        if actions:
            action = rng.choice(actions)
            if action == "add":
                attacks[j].append(rng.choice(available))
            elif action == "remove":
                attacks[j].remove(rng.choice(attacks[j]))
            else:
                attacks[j][rng.randrange(len(attacks[j]))] = rng.choice(available)
    proposal = ConstructionSolution(tuple(sensors), tuple(commands),
                                    tuple(tuple(sorted(group)) for group in attacks))
    nodes = {role: [node.resource_id for node in case.resources if node.resource_type == role]
             for role in "SDA"}
    if kind == "S":
        before, after = nodes["S"][current.sensor_by_target[j]], nodes["S"][sensors[j]]
    elif kind == "D":
        before, after = nodes["D"][current.command_by_target[j]], nodes["D"][commands[j]]
    else:
        before = [nodes["A"][a] for a in current.attackers_by_target[j]]
        after = [nodes["A"][a] for a in proposal.attackers_by_target[j]]
    return proposal, {"target_index": j, "target_id": case.targets[j].target_id,
                      "resource_type": kind, "operation": action,
                      "before_resource_id": before, "after_resource_id": after}


def _violation_detail(case: SyntheticCase, evaluations: int, item: dict) -> dict:
    nodes = {role: [node.resource_id for node in case.resources if node.resource_type == role]
             for role in "SDA"}
    target = item.get("target")
    def identifier(role: str, index: object) -> str:
        return nodes[role][index] if type(index) is int and 0 <= index < len(nodes[role]) else ""
    return {"evaluations": evaluations, "code": item["code"],
            "target_id": case.targets[target].target_id if type(target) is int and
            0 <= target < len(case.targets) else "",
            "sensor_id": identifier("S", item.get("sensor")),
            "command_id": identifier("D", item.get("command")),
            "attacker_id": identifier("A", item.get("attacker")),
            "resource_id": item.get("resource", ""), "load": item.get("load", ""),
            "capacity": item.get("capacity", ""),
            "probability": item.get("probability", ""),
            "threshold": item.get("threshold", ""), "raw_details": item}


def verify_archive(case: SyntheticCase, members: tuple[ArchiveMember, ...]) -> dict:
    errors = []
    seen = set()
    seen_vectors = set()
    for index, member in enumerate(members):
        fresh = evaluate_solution(case, member.solution)
        recorded = (member.evaluation.strike_benefit, member.evaluation.resource_cost,
                    member.evaluation.damage_threat)
        actual = (fresh.strike_benefit, fresh.resource_cost, fresh.damage_threat)
        if (not fresh.feasible or not member.evaluation.feasible or
                canonical(member.solution) != member.solution or
                member.vector is None or len(member.vector) != 3 or
                any(not isfinite(value) for value in member.vector) or
                fresh.minimization_vector is None or
                any(abs(a - b) > 1e-8 for a, b in zip(fresh.minimization_vector, member.vector)) or
                any(value is None or not isfinite(value) for value in recorded) or
                any(abs(a - b) > 1e-8 for a, b in zip(actual, recorded))):
            errors.append({"index": index, "reason": "solution/objective mismatch"})
        if member.solution in seen:
            errors.append({"index": index, "reason": "duplicate solution"})
        seen.add(member.solution)
        if member.vector in seen_vectors:
            errors.append({"index": index, "reason": "duplicate objective vector"})
        seen_vectors.add(member.vector)
        if (member.vector is not None and len(member.vector) == 3 and
                all(isfinite(value) for value in member.vector) and
                any(other.vector is not None and len(other.vector) == 3 and
                    all(isfinite(value) for value in other.vector) and
                    dominates(other.vector, member.vector)
                    for j, other in enumerate(members) if j != index)):
            errors.append({"index": index, "reason": "dominated archive member"})
    return {"checked": len(members), "passed": len(members) - len({e["index"] for e in errors}),
            "valid": not errors, "errors": errors}


def run_mosa(case: SyntheticCase, config: MOSAConfig, search_seed: int,
             initial_solution: ConstructionSolution | None,
             proposer: Proposer = propose_neighbor) -> MOSAResult:
    config.validate()
    if type(search_seed) is not int:
        raise ValueError("search_seed must be an integer")
    if initial_solution is None:
        raise ValueError("a verified initial solution is required")
    start = perf_counter()  # configuration and argument checks are excluded
    current_eval = evaluate_solution(case, initial_solution)
    if not current_eval.feasible:
        raise ValueError("initial solution is not feasible")
    initial = canonical(initial_solution)
    rng = Random(search_seed)
    archive = ParetoArchive(config.hard_limit, config.soft_limit)
    archive.insert(ArchiveMember(initial, current_eval))
    current = initial
    evaluations = 1  # initialization counts toward the search budget
    counts = {"proposals": 0, "structural_invalid": 0, "model_infeasible": 0,
              "same_proposals": 0, "feasible_proposals": 0, "accepted": 0,
              "archive_inserted": 0, "archive_truncations": 0,
              "archive_outcomes": {},
              "violations": {"candidate_count_by_code": {}, "occurrence_count_by_code": {}},
              "acceptance": {"candidate_count_by_relation": {},
                             "accepted_count_by_relation": {},
                             "rejected_count_by_relation": {}}}
    trace = []
    archive_progress = []
    proposal_trace = []
    violation_details = []
    archive_rejections = []
    temperature = config.initial_temperature
    last_temperature = temperature

    def record_snapshot(at_temperature: float) -> None:
        if archive_progress and archive_progress[-1]["evaluations"] == evaluations:
            return
        checkpoint = archive_progress[-1]["checkpoint_index"] + 1 if archive_progress else 0
        ordered = sorted(archive.members,
                         key=lambda member: (member.vector, canonical_solution_bytes(member.solution)))
        for index, member in enumerate(ordered):
            f1, f2, f3 = (member.evaluation.strike_benefit,
                          member.evaluation.resource_cost, member.evaluation.damage_threat)
            g1, g2, g3 = member.vector
            archive_progress.append({"evaluations": evaluations, "temperature": at_temperature,
                                     "checkpoint_index": checkpoint, "archive_member_index": index,
                                     "solution_sha256": solution_sha256(member.solution),
                                     "f1": f1, "f2": f2, "f3": f3,
                                     "g1": g1, "g2": g2, "g3": g3,
                                     "archive_size": len(ordered)})

    def record_checkpoint(at_temperature: float) -> None:
        if not trace or trace[-1]["evaluations"] != evaluations:
            trace.append({"evaluations": evaluations, "temperature": at_temperature,
                          "archive_size": len(archive.members),
                          "feasible_proposals": counts["feasible_proposals"],
                          "model_infeasible": counts["model_infeasible"],
                          "structural_invalid": counts["structural_invalid"],
                          "acceptance_rate": (counts["accepted"] / counts["feasible_proposals"]
                                              if counts["feasible_proposals"] else 0.0),
                          "archive_inserted": counts["archive_inserted"]})
        record_snapshot(at_temperature)

    record_snapshot(temperature)  # FE=1 contains the initial certificate solution
    steps = 0
    while (evaluations < config.max_evaluations and steps < config.max_temperature_steps
           and temperature >= config.min_temperature):
        for _ in range(config.proposals_per_temperature):
            if evaluations >= config.max_evaluations:
                break
            if proposer is propose_neighbor:
                proposal, operation = _propose_neighbor_detail(case, current, rng)
            else:
                proposal = proposer(case, current, rng)
                operation = {"target_index": "", "target_id": "", "resource_type": "",
                             "operation": "custom", "before_resource_id": "",
                             "after_resource_id": ""}
            candidate_eval = evaluate_solution(case, proposal)
            evaluations += 1
            counts["proposals"] += 1
            last_temperature = temperature
            violation_counts = counts["violations"]
            codes = set()
            for violation in candidate_eval.violations:
                code = violation["code"]
                codes.add(code)
                violation_details.append(_violation_detail(case, evaluations, violation))
                occurrences = violation_counts["occurrence_count_by_code"]
                occurrences[code] = occurrences.get(code, 0) + 1
            candidates = violation_counts["candidate_count_by_code"]
            for code in sorted(codes):
                candidates[code] = candidates.get(code, 0) + 1
            archive_outcome = ""
            if not candidate_eval.structure_valid:
                counts["structural_invalid"] += 1
                category = "structural_invalid"
            elif not candidate_eval.feasible:
                counts["model_infeasible"] += 1
                category = "model_infeasible"
            elif canonical(proposal) == current:
                counts["same_proposals"] += 1
                category = "same_proposals"
            else:
                counts["feasible_proposals"] += 1
                category = "feasible_proposals"
                candidate = canonical(proposal)
                before_size = len(archive.members)
                archive_outcome = archive.insert_with_reason(ArchiveMember(candidate, candidate_eval))
                outcome_counts = counts["archive_outcomes"]
                outcome_counts[archive_outcome] = outcome_counts.get(archive_outcome, 0) + 1
                archive_rejections.append({"evaluations": evaluations,
                                           "solution_sha256": solution_sha256(candidate),
                                           "outcome": archive_outcome,
                                           "archive_size_before": before_size,
                                           "archive_size_after": len(archive.members)})
                if archive_outcome == "inserted":
                    counts["archive_inserted"] += 1
                vector, current_vector = candidate_eval.minimization_vector, current_eval.minimization_vector
                if dominates(vector, current_vector):
                    relation = "candidate_dominates_current"
                elif dominates(current_vector, vector):
                    relation = "current_dominates_candidate"
                elif vector == current_vector:
                    relation = "equal_objective_vector"
                else:
                    relation = "mutually_nondominated"
                acceptance = counts["acceptance"]
                relation_counts = acceptance["candidate_count_by_relation"]
                relation_counts[relation] = relation_counts.get(relation, 0) + 1
                if not dominates(current_vector, vector):
                    accept = True  # improving or incomparable
                else:
                    deterioration = sum(max(0, (new - old) / max(1, abs(old)))
                                        for old, new in zip(current_vector, vector))
                    accept = rng.random() < exp(-deterioration / temperature)
                if accept:
                    current, current_eval = candidate, candidate_eval
                    counts["accepted"] += 1
                outcome = ("accepted_count_by_relation" if accept else "rejected_count_by_relation")
                by_relation = acceptance[outcome]
                by_relation[relation] = by_relation.get(relation, 0) + 1
            proposal_trace.append({"evaluations": evaluations, **operation,
                                   "feasible": candidate_eval.feasible,
                                   "candidate_category": category,
                                   "violation_codes": sorted(codes),
                                   "archive_outcome": archive_outcome})
            if evaluations % config.trace_interval == 0 or evaluations == config.max_evaluations:
                record_checkpoint(temperature)
        temperature *= config.cooling_factor
        steps += 1
    record_checkpoint(last_temperature)
    members = tuple(archive.members)
    counts["archive_truncations"] = archive.truncations
    search_end = perf_counter()
    verification = verify_archive(case, members)
    verification_end = perf_counter()
    status = ("verification_failed" if not verification["valid"] else
              "budget_exhausted" if evaluations == config.max_evaluations else
              "temperature_limit")
    total_elapsed = verification_end - start
    return MOSAResult(members, evaluations, len(members), search_seed, status, counts,
                      tuple(trace), tuple(archive_progress), tuple(proposal_trace),
                      tuple(violation_details), tuple(archive_rejections),
                      verification, total_elapsed,
                      search_end - start, verification_end - search_end, total_elapsed, config)
