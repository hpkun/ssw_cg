"""Paired run statistics; each run contributes one value per metric."""
from __future__ import annotations

from collections import defaultdict
from math import isfinite
import random
from statistics import mean, median, stdev

from scipy.stats import friedmanchisquare, rankdata, wilcoxon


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
    for metric in ("HV", "IGD_plus", "IGD", "feasible_rate", "ATD_s", "first_feasible_fes"):
        groups = defaultdict(dict)
        for row in rows:
            value = row.get(metric)
            if value is not None and isfinite(float(value)):
                groups[row["algorithm"]][row["seed"]] = float(value)
        for name, values_by_seed in groups.items():
            values = list(values_by_seed.values())
            low, high = bootstrap_ci(values)
            descriptive.append({"metric": metric, "algorithm": name, "n": len(values),
                                "mean": mean(values), "std": stdev(values) if len(values) > 1 else 0.0,
                                "median": median(values), "q1": percentile(values, .25),
                                "q3": percentile(values, .75), "iqr": percentile(values, .75) - percentile(values, .25),
                                "ci95_low": low, "ci95_high": high})
        if len(groups) < 2:
            continue
        common = set.intersection(*(set(group) for group in groups.values()))
        if len(common) < 3:
            continue
        ordered = sorted(common)
        names = sorted(groups)
        if len(names) >= 3:
            arrays = [[groups[name][seed] for seed in ordered] for name in names]
            if all(len({groups[name][seed] for name in names}) == 1 for seed in ordered):
                statistic, p = 0.0, 1.0
            else:
                statistic, p = friedmanchisquare(*arrays)
            tests.append({"metric": metric, "comparison": "Friedman", "n": len(ordered),
                          "statistic": float(statistic), "p": float(p), "p_holm": float(p),
                          "effect_rank_biserial": "", "difference_ci_low": "", "difference_ci_high": ""})
        pair_rows = []
        for i, first in enumerate(names):
            for second in names[i + 1:]:
                diff = [groups[first][seed] - groups[second][seed] for seed in ordered]
                result = wilcoxon(diff, zero_method="wilcox") if any(diff) else None
                ci_low, ci_high = bootstrap_ci(diff)
                pair_rows.append({"metric": metric, "comparison": f"{first} vs {second}",
                                  "n": len(ordered), "statistic": float(result.statistic) if result else 0.0,
                                  "p": float(result.pvalue) if result else 1.0,
                                  "effect_rank_biserial": rank_biserial(diff),
                                  "difference_ci_low": ci_low, "difference_ci_high": ci_high})
        sorted_pairs = sorted(pair_rows, key=lambda row: row["p"])
        corrected = 0.0
        for index, row in enumerate(sorted_pairs):
            corrected = max(corrected, min(1.0, row["p"] * (len(sorted_pairs) - index)))
            row["p_holm"] = corrected
        tests.extend(pair_rows)
    return descriptive, tests
