"""Empirical reference fronts, metrics, paired statistics and neutral figures."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from math import isfinite, sqrt
from pathlib import Path
from random import Random
from statistics import mean, median, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata, wilcoxon

from .benchmark_models import (BenchmarkCandidate, evaluate_benchmark,
                               make_benchmark_instance)
from .pareto_benchmark import nondominated_vectors


def hypervolume_3d(points: list[tuple[float, ...]], reference: tuple[float, float, float]) -> float:
    if len(reference) != 3 or any(not isfinite(value) for value in reference):
        raise ValueError("HV reference must be a finite three-vector")
    if not points:
        return 0.0
    front = nondominated_vectors(points)
    if any(len(point) != 3 or any(point[i] >= reference[i] for i in range(3))
           for point in front):
        raise ValueError("HV reference must be strictly worse than every point")
    xs = sorted({point[0] for point in front} | {reference[0]})
    volume = 0.0
    for left, right in zip(xs, xs[1:]):
        active_x = [point for point in front if point[0] <= left]
        if not active_x:
            continue
        ys = sorted({point[1] for point in active_x} | {reference[1]})
        area = 0.0
        for bottom, top in zip(ys, ys[1:]):
            active_y = [point[2] for point in active_x if point[1] <= bottom]
            if active_y:
                area += (top - bottom) * (reference[2] - min(active_y))
        volume += (right - left) * area
    return volume


def igd_plus(approximation: list[tuple[float, ...]],
             reference: list[tuple[float, ...]]) -> float:
    if not approximation or not reference:
        raise ValueError("IGD+ needs nonempty approximation and reference sets")
    dimensions = len(reference[0])
    if (dimensions == 0 or any(len(point) != dimensions or
                               any(not isfinite(value) for value in point)
                               for point in (*approximation, *reference))):
        raise ValueError("IGD+ vector dimensions or values invalid")
    return mean(min(sqrt(sum(max(a[i] - z[i], 0.0) ** 2 for i in range(dimensions)))
                    for a in approximation) for z in reference)


def normalize(point: tuple[float, ...], lower: tuple[float, ...],
              upper: tuple[float, ...]) -> tuple[float, ...]:
    if len(point) != len(lower) or len(point) != len(upper):
        raise ValueError("Normalization dimensions differ")
    result = []
    for value, low, high in zip(point, lower, upper):
        if value < low - 1e-9 or value > high + 1e-9:
            raise ValueError("Objective outside frozen normalization bounds")
        result.append(0.0 if high == low else (value - low) / (high - low))
    return tuple(result)


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _write_csv(path: Path, rows: list[dict], fields: tuple[str, ...] | None = None) -> None:
    if fields is None:
        fields = tuple(rows[0])
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _run_key(item: dict) -> tuple[str, str, int, int]:
    return (item["instance_id"], item["algorithm"], int(item["search_seed"]),
            int(item.get("FE_budget", item["FE"])))


def _paired_statistics(rows: list[dict], instance_ids: list[str]) -> list[dict]:
    tests = []
    for metric, direction in (("HV", "higher"), ("IGD_plus", "lower"),
                              ("search_seconds", "lower")):
        pairs = []
        for instance_id in instance_ids:
            values = {algorithm: [float(row[metric]) for row in rows
                                  if row["instance_id"] == instance_id and
                                  row["algorithm"] == algorithm]
                      for algorithm in ("MOSA", "NSGA-II")}
            if not all(values.values()):
                raise ValueError("Missing paired instance results")
            pairs.append((median(values["MOSA"]), median(values["NSGA-II"])))
        differences = [left - right for left, right in pairs]
        nonzero = [value for value in differences if value != 0]
        p = float(wilcoxon(differences).pvalue) if nonzero else 1.0
        ranks = rankdata([abs(value) for value in nonzero]) if nonzero else []
        rank_sum = sum(ranks) if nonzero else 0.0
        effect = (sum(rank for rank, value in zip(ranks, nonzero) if value > 0) -
                  sum(rank for rank, value in zip(ranks, nonzero) if value < 0)) / rank_sum if rank_sum else 0.0
        rng = Random(f"paired_bootstrap:{metric}")
        boot = [median([differences[rng.randrange(len(differences))]
                        for _ in differences]) for _ in range(2000)]
        tests.append({"metric": metric, "direction": direction, "unit": "instance median",
                      "n_instances": len(pairs), "mosa_minus_nsga2_median": median(differences),
                      "ci95_low": float(np.quantile(boot, 0.025)),
                      "ci95_high": float(np.quantile(boot, 0.975)),
                      "wilcoxon_p": p, "rank_biserial_effect": effect})
    ordered = sorted(range(len(tests)), key=lambda index: tests[index]["wilcoxon_p"])
    corrected = [0.0] * len(tests)
    running = 0.0
    for position, index in enumerate(ordered):
        running = max(running, min(1.0, tests[index]["wilcoxon_p"] * (len(tests) - position)))
        corrected[index] = running
    for row, value in zip(tests, corrected):
        row["holm_p"] = value
    return tests


def _save_figure(fig: plt.Figure, folder: Path, stem: str) -> None:
    fig.savefig(folder / f"{stem}.png", dpi=600, bbox_inches="tight")
    fig.savefig(folder / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def _formal_figures(folder: Path, config: dict, metrics: list[dict],
                    normalized: dict, progress_metrics: list[dict], fronts: dict) -> None:
    figures = folder / "figures"
    figures.mkdir(exist_ok=True)
    specs = config["instance_specs"]
    representative = sorted(specs, key=lambda spec: (spec["jobs"], spec["seed"]))[len(specs) // 2]
    instance = make_benchmark_instance(representative["seed"], representative["resources"],
                                       representative["jobs"])
    instance_id = instance.instance_id
    colors = {"MOSA": "#1878a8", "NSGA-II": "#d87519"}
    fig = plt.figure(figsize=(12, 9))
    ax3 = fig.add_subplot(221, projection="3d")
    projections = ((0, 1), (0, 2), (1, 2))
    axes = [fig.add_subplot(222 + index) for index in range(3)]
    labels = ("Normalized service time", "Normalized service cost", "Normalized load concentration")
    for algorithm in colors:
        points = sorted({point for key, values in normalized.items()
                         if key[0] == instance_id and key[1] == algorithm for point in values})
        if not points:
            continue
        array = np.asarray(points)
        ax3.scatter(array[:, 0], array[:, 1], array[:, 2], label=algorithm,
                    s=18, alpha=0.7, color=colors[algorithm])
        for ax, (x, y) in zip(axes, projections):
            ax.scatter(array[:, x], array[:, y], label=algorithm, s=15,
                       alpha=0.65, color=colors[algorithm])
    ax3.set(xlabel=labels[0], ylabel=labels[1], zlabel=labels[2],
            title=f"Empirical fronts: {instance_id}")
    ax3.legend()
    for ax, (x, y) in zip(axes, projections):
        ax.set(xlabel=labels[x], ylabel=labels[y], xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
        ax.grid(alpha=0.2)
    fig.tight_layout()
    _save_figure(fig, figures, "fig01_pareto_fronts")

    fig, ax = plt.subplots(figsize=(8, 5))
    for algorithm in colors:
        fes = sorted({row["FE"] for row in progress_metrics if row["algorithm"] == algorithm})
        values = [[row["HV"] for row in progress_metrics
                   if row["algorithm"] == algorithm and row["FE"] == fe] for fe in fes]
        ax.plot(fes, [median(group) for group in values], label=algorithm,
                color=colors[algorithm])
        ax.fill_between(fes, [np.quantile(group, .25) for group in values],
                        [np.quantile(group, .75) for group in values],
                        alpha=.18, color=colors[algorithm])
    ax.set(xlabel="Function evaluations (FE)", ylabel="Hypervolume",
           title="HV convergence: median and IQR")
    ax.legend()
    ax.grid(alpha=.25)
    _save_figure(fig, figures, "fig02_hv_convergence")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, metric, label in zip(axes, ("HV", "IGD_plus", "search_seconds"),
                                 ("HV ↑", "IGD+ ↓", "Search seconds ↓")):
        data = [[row[metric] for row in metrics if row["algorithm"] == algorithm]
                for algorithm in colors]
        ax.boxplot(data, tick_labels=list(colors), showmeans=False)
        ax.set_title(label)
        ax.grid(axis="y", alpha=.2)
    fig.tight_layout()
    _save_figure(fig, figures, "fig03_metric_boxplots")

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    ids = [make_benchmark_instance(spec["seed"], spec["resources"], spec["jobs"]).instance_id
           for spec in specs]
    for ax, metric in zip(axes, ("HV", "IGD_plus")):
        for algorithm in colors:
            series = [median(row[metric] for row in metrics
                             if row["instance_id"] == instance_id and
                             row["algorithm"] == algorithm) for instance_id in ids]
            ax.plot(range(len(ids)), series, marker="o", label=algorithm,
                    color=colors[algorithm])
        ax.set_ylabel(metric)
        ax.grid(alpha=.2)
        ax.legend()
    axes[-1].set_xticks(range(len(ids)), [str(spec["seed"]) for spec in specs])
    axes[-1].set_xlabel("Neutral instance seed")
    fig.tight_layout()
    _save_figure(fig, figures, "fig04_instance_comparison")

    candidate_rows = [row for key, values in fronts.items()
                      if key[0] == instance_id and key[1] == "MOSA" for row in values]
    chosen = min(candidate_rows, key=lambda row: sum(row["objective_vector"]))
    decision = chosen["canonical_decision"]
    matrix = np.zeros((instance.decision_dimension, instance.resource_count))
    for job, resource in enumerate(decision):
        matrix[job, resource] = 1
    loads = matrix.sum(axis=0)
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), gridspec_kw={"width_ratios": [2, 1]})
    axes[0].imshow(matrix, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    axes[0].set(xlabel="Service resource", ylabel="Job", title="Neutral assignment matrix")
    axes[1].bar(range(instance.resource_count), loads, label="Assigned jobs")
    axes[1].plot(range(instance.resource_count), instance.resource_capacities,
                 color="red", marker="o", label="Capacity")
    axes[1].set(xlabel="Service resource", ylabel="Count", title="Resource loads")
    axes[1].legend()
    fig.tight_layout()
    _save_figure(fig, figures, "fig05_neutral_assignment_heatmap")


def analyze(folder: Path) -> Path:
    folder = Path(folder)
    config = json.loads((folder / "run_config.json").read_text(encoding="utf-8"))
    with (folder / "run_summary.csv").open(encoding="utf-8-sig", newline="") as stream:
        summaries = list(csv.DictReader(stream))
    expected = len(config["instance_specs"]) * len(config["FE_budgets"]) * len(config["search_seeds"]) * 2
    if len(summaries) != expected or any(row["status"] != "passed" for row in summaries):
        raise ValueError(f"Expected {expected} complete runs, found {len(summaries)}")
    fronts = defaultdict(list)
    for row in _read_jsonl(folder / "final_fronts.jsonl"):
        fronts[_run_key(row)].append(row)
    progress = defaultdict(list)
    for row in _read_jsonl(folder / "progress_fronts.jsonl"):
        progress[(*_run_key(row), row["FE"])].append(row["front_member"])
    instance_specs = {make_benchmark_instance(spec["seed"], spec["resources"],
                                               spec["jobs"]).instance_id: spec
                      for spec in config["instance_specs"]}
    bounds = {}
    for instance_id in instance_specs:
        selected = [row for row in summaries if row["instance_id"] == instance_id]
        lower = tuple(min(json.loads(row["objective_min"])[i] for row in selected) for i in range(3))
        upper = tuple(max(json.loads(row["objective_max"])[i] for row in selected) for i in range(3))
        bounds[instance_id] = (lower, upper)
    normalized = {}
    for row in summaries:
        key = _run_key(row)
        members = fronts[key]
        if len(members) != int(row["front_size"]) or len(members) != int(row["verification_passed"]):
            raise ValueError(f"Final front count mismatch for {key}")
        spec = instance_specs[key[0]]
        instance = make_benchmark_instance(spec["seed"], spec["resources"], spec["jobs"])
        for member in members:
            candidate = BenchmarkCandidate(tuple(member["canonical_decision"]))
            evaluation = evaluate_benchmark(instance, candidate)
            if (candidate.candidate_id != member["candidate_id"] or not evaluation.feasible or
                    tuple(member["objective_vector"]) != evaluation.objective_vector):
                raise ValueError(f"Saved final front failed independent recheck for {key}")
        normalized[key] = [normalize(tuple(member["objective_vector"]), *bounds[key[0]])
                           for member in members]
    references = {instance_id: nondominated_vectors([
        point for key, points in normalized.items() if key[0] == instance_id for point in points])
        for instance_id in instance_specs}
    analysis_dir = folder / "analysis"
    analysis_dir.mkdir(exist_ok=True)
    (analysis_dir / "normalization.json").write_text(json.dumps({
        instance_id: {"lower": bounds[instance_id][0], "upper": bounds[instance_id][1],
                      "zero_range_rule": "normalize to 0.0", "HV_reference": [1.1, 1.1, 1.1]}
        for instance_id in bounds}, indent=2) + "\n", encoding="utf-8")
    with (analysis_dir / "reference_fronts.jsonl").open("w", encoding="utf-8") as stream:
        for instance_id, points in references.items():
            for point in points:
                stream.write(json.dumps({"instance_id": instance_id,
                                         "normalized_objective_vector": point,
                                         "reference_type": "empirical"}) + "\n")
    metrics = []
    for row in summaries:
        key = _run_key(row)
        metrics.append({"instance_id": key[0], "algorithm": key[1], "search_seed": key[2],
                        "FE": key[3], "HV": hypervolume_3d(normalized[key], (1.1,) * 3),
                        "IGD_plus": igd_plus(normalized[key], list(references[key[0]])),
                        "search_seconds": float(row["search_seconds"]),
                        "verification_seconds": float(row["verification_seconds"]),
                        "feasible_rate": float(row["feasible_rate"]),
                        "front_size": int(row["front_size"])})
    _write_csv(analysis_dir / "metrics_by_run.csv", metrics)
    progress_metrics = []
    for key, members in sorted(progress.items()):
        instance_id, algorithm, seed, budget, fe = key
        points = [normalize(tuple(member["objective_vector"]), *bounds[instance_id])
                  for member in members]
        progress_metrics.append({"instance_id": instance_id, "algorithm": algorithm,
                                 "search_seed": seed, "FE_budget": budget, "FE": fe,
                                 "HV": hypervolume_3d(points, (1.1,) * 3),
                                 "IGD_plus": igd_plus(points, list(references[instance_id]))})
    _write_csv(analysis_dir / "progress_metrics.csv", progress_metrics)
    instance_metrics = []
    for instance_id in instance_specs:
        for algorithm in ("MOSA", "NSGA-II"):
            selected = [row for row in metrics if row["instance_id"] == instance_id and
                        row["algorithm"] == algorithm]
            for metric in ("HV", "IGD_plus", "search_seconds", "feasible_rate", "front_size"):
                values = [row[metric] for row in selected]
                instance_metrics.append({"instance_id": instance_id, "algorithm": algorithm,
                                         "metric": metric, "n_runs": len(values),
                                         "mean": mean(values), "std": stdev(values) if len(values) > 1 else 0.0,
                                         "median": median(values),
                                         "q25": float(np.quantile(values, .25)),
                                         "q75": float(np.quantile(values, .75))})
    _write_csv(analysis_dir / "metrics_by_instance.csv", instance_metrics)
    if config["mode"] == "formal":
        tests = _paired_statistics(metrics, list(instance_specs))
        _write_csv(analysis_dir / "statistical_tests.csv", tests)
        _formal_figures(folder, config, metrics, normalized, progress_metrics, fronts)
        lines = ["# 中性资源分配基准正式实验结果", "",
                 f"实际完成 {len(metrics)} 次运行；{len(instance_specs)} 个预先固定的中性实例，"
                 f"两种算法各 {len(config['search_seeds'])} 个配对编号的搜索种子，"
                 f"每次 {config['FE_budgets'][0]} FE。全部最终前沿已从文件独立重新评价。",
                 "", "## 运行指标", "",
                 "每个实例使用同一经验参考前沿、归一化边界和 HV 参考点 (1.1, 1.1, 1.1)。"
                 "经验参考前沿来自两算法正式运行的最终可行非支配解，不是真实理论最优前沿。",
                 "", "| 指标 | 算法 | mean ± std | median [Q1, Q3] |",
                 "| --- | --- | ---: | ---: |"]
        for metric, label in (("HV", "HV ↑"), ("IGD_plus", "IGD+ ↓"),
                              ("search_seconds", "搜索时间（秒）↓")):
            for algorithm in ("MOSA", "NSGA-II"):
                values = [float(row[metric]) for row in metrics if row["algorithm"] == algorithm]
                lines.append(f"| {label} | {algorithm} | {mean(values):.5f} ± {stdev(values):.5f} | "
                             f"{median(values):.5f} [{np.quantile(values, .25):.5f}, "
                             f"{np.quantile(values, .75):.5f}] |")
        lines += ["", "## 实例级配对检验", "",
                  "先对每个实例的 10 次运行取中位数，再以 10 个实例为配对单位。"
                  "差值定义为 MOSA − NSGA-II；置信区间为实例级 bootstrap 95% 区间。",
                  "", "| 指标 | 中位差 | 95% CI | Wilcoxon p | Holm p | 秩双列效应量 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"]
        for row in tests:
            lines.append(f"| {row['metric']} | {row['mosa_minus_nsga2_median']:.5f} | "
                         f"[{row['ci95_low']:.5f}, {row['ci95_high']:.5f}] | "
                         f"{row['wilcoxon_p']:.5f} | {row['holm_p']:.5f} | "
                         f"{row['rank_biserial_effect']:.3f} |")
        lines += ["", "## 图表与原始数据", "",
                  "- [图 1：经验前沿与三个二维投影](figures/fig01_pareto_fronts.png)",
                  "- [图 2：HV 随 FE 收敛](figures/fig02_hv_convergence.png)",
                  "- [图 3：指标箱线图](figures/fig03_metric_boxplots.png)",
                  "- [图 4：实例级比较](figures/fig04_instance_comparison.png)",
                  "- [图 5：中性分配矩阵与负载](figures/fig05_neutral_assignment_heatmap.png)",
                  "- [逐次运行指标](analysis/metrics_by_run.csv)、"
                  "[逐实例指标](analysis/metrics_by_instance.csv)、"
                  "[配对统计](analysis/statistical_tests.csv)",
                  "- [原始运行摘要](run_summary.csv)、[最终前沿](final_fronts.jsonl)、"
                  "[检查点前沿](progress_fronts.jsonl)、[运行配置](run_config.json)",
                  "", "本报告仅评价独立的非作战中性资源分配基准，不能解释为 V2 应用模型的算法表现。"]
        (folder / "formal_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    elif config["mode"] == "pilot":
        lines = ["# 中性基准预实验预算报告", "", "以下结果来自实际预实验运行。HV 越大越好，IGD+ 越小越好。",
                 "候选预算只依据本报告确定，正式实验前需写入配置并冻结。", "",
                 "| FE | 算法 | 运行数 | HV 中位数 | IGD+ 中位数 | 搜索秒数中位数 |",
                 "| ---: | --- | ---: | ---: | ---: | ---: |"]
        for fe in config["FE_budgets"]:
            for algorithm in ("MOSA", "NSGA-II"):
                selected = [row for row in metrics if row["FE"] == fe and row["algorithm"] == algorithm]
                lines.append(f"| {fe} | {algorithm} | {len(selected)} | "
                             f"{median(row['HV'] for row in selected):.5f} | "
                             f"{median(row['IGD_plus'] for row in selected):.5f} | "
                             f"{median(row['search_seconds'] for row in selected):.4f} |")
        lines += ["", "同一实例采用共同经验参考集和统一归一化边界；预实验结果不作为正式性能结论。"]
        (folder / "pilot_budget_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    inputs = ("run_config.json", "run_summary.csv", "final_fronts.jsonl",
              "progress_fronts.jsonl")
    (analysis_dir / "analysis_manifest.json").write_text(json.dumps({
        "analysis_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "inputs_sha256": {name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
                          for name in inputs},
        "reference_type": "empirical formal final fronts" if config["mode"] == "formal"
                          else "empirical within-run batch",
        "normalization_rule": "per instance, all feasible evaluations",
        "HV_reference": [1.1, 1.1, 1.1],
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Analysis output: {analysis_dir}", flush=True)
    return analysis_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    analyze(args.run_dir)


if __name__ == "__main__":
    main()
