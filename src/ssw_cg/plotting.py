"""Generate figures only from exported experiment results and fixed case data."""
from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .environment import load_environment


def plot_results(output: str | Path) -> list[str]:
    out = Path(output)
    figures = out / "figures"
    figures.mkdir(exist_ok=True)
    with gzip.open(out / "pareto_solutions.csv.gz", "rt", encoding="utf-8") as file:
        solutions = list(csv.DictReader(file))
    with gzip.open(out / "convergence.csv.gz", "rt", encoding="utf-8") as file:
        history = list(csv.DictReader(file))
    with (out / "run_summary.csv").open(encoding="utf-8") as file:
        summary = list(csv.DictReader(file))
    files = []

    def save(name):
        path = figures / f"{name}.png"
        plt.tight_layout(); plt.savefig(path, dpi=180); plt.close()
        files.append(str(path))

    case = load_environment()
    for kind, marker in zip("SDIT", "os^x"):
        group = [n for n in case.nodes.values() if n.node_type == kind]
        plt.scatter([n.position_km[0] for n in group], [n.position_km[1] for n in group],
                    marker=marker, label=kind)
    plt.xlim(0, case.width_km); plt.ylim(0, case.height_km); plt.legend()
    plt.xlabel("x (km)"); plt.ylabel("y (km)"); save("01_environment")
    if solutions:
        fig = plt.figure(); ax = fig.add_subplot(projection="3d")
        for name in sorted({r["algorithm"] for r in solutions}):
            rows = [r for r in solutions if r["algorithm"] == name]
            ax.scatter([float(r["F1"]) for r in rows], [float(r["F2"]) for r in rows],
                       [float(r["F3"]) for r in rows], label=name)
        ax.set_xlabel("F1"); ax.set_ylabel("F2"); ax.set_zlabel("F3"); ax.legend()
        save("03_pareto")
        for column in ("F1", "F2", "F3"):
            names = sorted({r["algorithm"] for r in solutions})
            plt.boxplot([[float(r[column]) for r in solutions if r["algorithm"] == n] for n in names],
                        tick_labels=names)
            plt.ylabel(column); save(f"07_{column}_distribution")
    for metric in ("HV", "IGD", "feasible_rate", "front_size"):
        for name in sorted({r["algorithm"] for r in history}):
            rows = [r for r in history if r["algorithm"] == name]
            grouped = {}
            for r in rows:
                grouped.setdefault(int(r["fes"]), []).append(float(r[metric]))
            xs = sorted(grouped)
            plt.plot(xs, [sum(grouped[x]) / len(grouped[x]) for x in xs], label=name)
        plt.xlabel("FEs"); plt.ylabel(metric); plt.legend(); save(f"convergence_{metric}")
    for metric in ("HV", "IGD"):
        if summary and metric in summary[0]:
            names = sorted({r["algorithm"] for r in summary})
            plt.boxplot([[float(r[metric]) for r in summary if r["algorithm"] == n] for n in names],
                        tick_labels=names)
            plt.ylabel(metric); save(f"06_{metric}")
    (figures / "figure_manifest.json").write_text(json.dumps(files, indent=2), encoding="utf-8")
    return files
