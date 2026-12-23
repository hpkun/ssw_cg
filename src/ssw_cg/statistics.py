"""Paired run statistics; each run contributes one value per metric."""
from __future__ import annotations

from collections import defaultdict
from math import isfinite
import random
from statistics import mean, median, stdev

from scipy.stats import binomtest, friedmanchisquare, rankdata, wilcoxon
import json


def select_representative(solutions, problem):
    """Choose a feasible display solution by recovery, cost, time, then genes."""
    if not solutions:
        return None
    affected = problem.state.affected_tasks
    def key(row):
        genes = tuple(json.loads(row["chromosome"]))
        completed = problem.decode(genes).completion
        recovery = (sum(t.weight * completed[t.task_id] for t in problem.tasks
                        if t.task_id in affected) /
                    sum(t.weight for t in problem.tasks if t.task_id in affected) if affected else
                    sum(t.weight * completed[t.task_id] for t in problem.tasks) /
                    sum(t.weight for t in problem.tasks))
        return (-recovery, float(row["F2"]), float(row["F3"]), genes)
    return min(solutions, key=key)


def percentile(values, p):
    data = sorted(values)
    if len(data) == 1:
        return data[0]
    x = (len(data) - 1) * p
    i = int(x)
    return data[i] + (data[min(i + 1, len(data) - 1)] - data[i]) * (x - i)


def bootstrap_ci(values, seed=0, iterations=2000):
    if not values:
        return (None, None)
    rng = random.Random(seed)
    estimates = sorted(mean(rng.choice(values) for _ in values) for _ in range(iterations))
    return (percentile(estimates, .025), percentile(estimates, .975))


def rank_biserial(differences):
    nonzero = [v for v in differences if v != 0]
    if not nonzero:
        return 0.0
    ranks = rankdata([abs(v) for v in nonzero])
    positive = sum(r for r, v in zip(ranks, nonzero) if v > 0)
    negative = sum(r for r, v in zip(ranks, nonzero) if v < 0)
    return float((positive - negative) / (positive + negative))


def summarize(rows):
    descriptive, tests = [], []
    for metric in ("HV", "IGD_plus", "IGD", "final_population_feasible_ratio",
                   "runtime_wall_s", "first_feasible_fes", "first_recovery_fes", "recovery_success"):
        groups = defaultdict(dict)
        all_seeds = defaultdict(set)
        invalid_seeds = defaultdict(set)
        for row in rows:
            all_seeds[row["algorithm"]].add(row["seed"])
            value = row.get(metric)
            if value is not None and value != "" and isfinite(float(value)):
                groups[row["algorithm"]][row["seed"]] = float(value)
            else:
                invalid_seeds[row["algorithm"]].add(row["seed"])
        for name in all_seeds:
            values_by_seed = groups[name]
            values = list(values_by_seed.values())
            low, high = bootstrap_ci(values)
            descriptive.append({"metric": metric, "algorithm": name, "n_total": len(all_seeds[name]),
                                "n_valid": len(values), "n_invalid": len(invalid_seeds[name]),
                                "valid_seeds": json.dumps(sorted(values_by_seed)),
                                "invalid_seeds": json.dumps(sorted(invalid_seeds[name])),
                                "mean": mean(values) if values else None,
                                "std": stdev(values) if len(values) > 1 else (0.0 if values else None),
                                "median": median(values) if values else None,
                                "q1": percentile(values, .25) if values else None,
                                "q3": percentile(values, .75) if values else None,
                                "iqr": percentile(values, .75) - percentile(values, .25) if values else None,
                                "mean_ci95_low": low, "mean_ci95_high": high})
        if len(groups) < 2:
            continue
        common = set.intersection(*(set(groups[name]) for name in all_seeds))
        if len(common) < 3:
            continue
        ordered = sorted(common)
        names = sorted(all_seeds)
        if len(names) >= 3:
            arrays = [[groups[name][seed] for seed in ordered] for name in names]
            if all(len({groups[name][seed] for name in names}) == 1 for seed in ordered):
                statistic, p = 0.0, 1.0
            else:
                statistic, p = friedmanchisquare(*arrays)
            tests.append({"metric": metric, "comparison": "Friedman", "n": len(ordered),
                          "paired_seeds": json.dumps(ordered),
                          "statistic": float(statistic), "p": float(p), "p_holm": float(p),
                          "effect_rank_biserial": "", "difference_ci_low": "", "difference_ci_high": ""})
        pair_rows = []
        for i, first in enumerate(names):
            for second in names[i + 1:]:
                diff = [groups[first][seed] - groups[second][seed] for seed in ordered]
                result = (None if metric == "recovery_success" or not any(diff) else
                          wilcoxon(diff, zero_method="wilcox"))
                binary_p = binomtest(sum(v > 0 for v in diff), sum(v != 0 for v in diff), .5).pvalue if metric == "recovery_success" and any(diff) else 1.0
                ci_low, ci_high = bootstrap_ci(diff)
                pair_rows.append({"metric": metric, "comparison": f"{first} vs {second}",
                                  "n": len(ordered), "paired_seeds": json.dumps(ordered),
                                  "test": "exact paired binary" if metric == "recovery_success" else "Wilcoxon",
                                  "statistic": float(result.statistic) if result else 0.0,
                                  "p": float(result.pvalue) if result else binary_p,
                                  "effect_rank_biserial": rank_biserial(diff),
                                  "difference_ci_low": ci_low, "difference_ci_high": ci_high})
        sorted_pairs = sorted(pair_rows, key=lambda row: row["p"])
        corrected = 0.0
        for index, row in enumerate(sorted_pairs):
            corrected = max(corrected, min(1.0, row["p"] * (len(sorted_pairs) - index)))
            row["p_holm"] = corrected
            row["holm_family"] = f"{metric}:all_pairs"
        tests.extend(pair_rows)
    return descriptive, tests
