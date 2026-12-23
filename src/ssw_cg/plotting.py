"""Paper figures from saved results; never rerun optimization."""
from __future__ import annotations

import csv
import gzip
import json
from collections import defaultdict
from math import isfinite
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .environment import configure_case, load_environment
from .events import apply_event
from .statistics import percentile


def _csv(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def plot_results(output: str | Path) -> list[str]:
    out = Path(output)
    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    solutions = _csv(out / "pareto_solutions.csv.gz")
    history = _csv(out / "convergence.csv.gz")
    summary = _csv(out / "run_summary.csv")
    representatives = _csv(out / "solution_metrics.csv")
    config = json.loads((out / "experiment_config.json").read_text(encoding="utf-8"))
    case = configure_case(load_environment(config.get("environment")), config)
    state = apply_event(case, config.get("event"))
    files = []

    def save(name):
        plt.tight_layout()
        for extension in ("png", "svg"):
            path = figures / f"{name}.{extension}"
            plt.savefig(path, dpi=300)
            files.append(str(path))
        plt.close()

    for kind, marker in zip("SDIT", "os^x"):
        group = [n for n in case.nodes.values() if n.node_type == kind]
        plt.scatter([n.position_km[0] for n in group], [n.position_km[1] for n in group],
                    marker=marker, label=kind)
    plt.xlim(0, case.width_km); plt.ylim(0, case.height_km)
    plt.legend(); plt.xlabel("x (km)"); plt.ylabel("y (km)")
    save("01_environment")

    if solutions:
        fig = plt.figure(); ax = fig.add_subplot(projection="3d")
        for name in sorted({r["algorithm"] for r in solutions}):
            rows = [r for r in solutions if r["algorithm"] == name]
            ax.scatter([float(r["F1"]) for r in rows], [float(r["F2"]) for r in rows],
                       [float(r["F3"]) for r in rows], label=name)
        ax.set_xlabel("B: completed task benefit"); ax.set_ylabel("C: reconstruction cost"); ax.set_zlabel("T: cumulative task delay")
        ax.legend(); save("02_pareto_3d")
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        for axis, pair in zip(axes, (("F1", "F2"), ("F1", "F3"), ("F2", "F3"))):
            for name in sorted({r["algorithm"] for r in solutions}):
                rows = [r for r in solutions if r["algorithm"] == name]
                axis.scatter([float(r[pair[0]]) for r in rows], [float(r[pair[1]]) for r in rows],
                             s=12, alpha=.5, label=name)
            labels = {"F1": "B: completed task benefit", "F2": "C: reconstruction cost",
                      "F3": "T: cumulative task delay"}
            axis.set_xlabel(labels[pair[0]]); axis.set_ylabel(labels[pair[1]])
        axes[0].legend(); save("03_pareto_projections")

        probabilities = [p for row in solutions for p in json.loads(row["detection_probabilities"]).values()
                         if p is not None]
        if probabilities:
            plt.hist(probabilities, bins=12)
            plt.xlabel("S-T detection probability"); plt.ylabel("Selected task paths")
            save("03_detection_probability")

        chosen = next((r for r in representatives if r.get("chromosome")), None)
        representative = next((r for r in solutions if chosen and r["algorithm"] == chosen["algorithm"]
                               and r["seed"] == chosen["seed"] and r["chromosome"] == chosen["chromosome"]), None)
        if representative:
            active = set(json.loads(representative["active_links"]))
        else:
            active = set(state.baseline_active_links)
        for title, edges in (("initial", case.initial_active_links),
                             ("event", state.baseline_active_links), ("reconstructed", active)):
            for key in edges:
                edge = case.edges[key]
                a, b = case.nodes[edge.source], case.nodes[edge.target]
                plt.plot((a.position_km[0], b.position_km[0]),
                         (a.position_km[1], b.position_km[1]),
                         color="tab:orange" if key not in state.baseline_active_links else "0.75",
                         linewidth=.7)
            for kind, marker in zip("SDI", "os^"):
                group = [n for n in case.nodes.values() if n.node_type == kind and
                         (title == "initial" or n.node_id in state.available_nodes)]
                plt.scatter([n.position_km[0] for n in group], [n.position_km[1] for n in group],
                            marker=marker, s=20, label=kind)
            plt.xlabel("x (km)"); plt.ylabel("y (km)"); plt.title(title); plt.legend()
            save(f"04_topology_{title}")

    for metric in ("HV", "IGD_plus", "feasible_rate"):
        if not history or metric not in history[0]:
            continue
        for name in sorted({r["algorithm"] for r in history}):
            grouped = defaultdict(list)
            for r in history:
                if r["algorithm"] == name:
                    value = float(r[metric])
                    if isfinite(value):
                        grouped[int(r["fes"])].append(value)
            xs = sorted(grouped)
            if xs:
                plt.plot(xs, [percentile(grouped[x], .5) for x in xs], label=name)
                plt.fill_between(xs, [percentile(grouped[x], .25) for x in xs],
                                 [percentile(grouped[x], .75) for x in xs], alpha=.15)
        plt.xlabel("FEs"); plt.ylabel(metric); plt.legend(); save(f"05_convergence_{metric}")

    for metric in ("HV", "IGD_plus", "first_recovery_fes", "runtime_wall_s"):
        if not summary or metric not in summary[0]:
            continue
        names = sorted({r["algorithm"] for r in summary})
        values = [[float(r[metric]) for r in summary if r["algorithm"] == name
                   and r[metric] and isfinite(float(r[metric]))] for name in names]
        if all(values):
            plt.boxplot(values)
            plt.xticks(range(1, len(names) + 1), names)
            plt.ylabel(metric); save(f"06_{metric}")

    if representatives:
        for metric in ("task_completion_rate", "affected_recovery_rate", "change_rate",
                       "max_utilization", "configuration_addition_time_s"):
            names = sorted({r["algorithm"] for r in representatives})
            values = [[float(r[metric]) for r in representatives if r["algorithm"] == name and r[metric]]
                      for name in names]
            if all(values):
                plt.boxplot(values)
                plt.xticks(range(1, len(names) + 1), names)
                plt.ylabel(metric); save(f"07_{metric}")
        costs = ("assignment_cost", "link_cost", "resource_cost")
        names = sorted({r["algorithm"] for r in representatives})
        bottoms = [0.0] * len(names)
        for cost in costs:
            heights = [sum(float(r[cost]) for r in representatives if r["algorithm"] == name and r.get(cost)) /
                       max(1, sum(r["algorithm"] == name and bool(r.get(cost)) for r in representatives)) for name in names]
            plt.bar(names, heights, bottom=bottoms, label=cost)
            bottoms = [x + y for x, y in zip(bottoms, heights)]
        plt.ylabel("Representative cost"); plt.legend(); save("08_cost_breakdown")
    (figures / "figure_manifest.json").write_text(json.dumps(files, indent=2), encoding="utf-8")
    return files
