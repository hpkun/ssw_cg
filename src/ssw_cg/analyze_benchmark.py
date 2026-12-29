"""Analysis of iteration based neutral benchmark experiments."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import hashlib
import json
from math import dist, isfinite
from pathlib import Path
from statistics import mean, median, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import wilcoxon

from .benchmark_models import BenchmarkCandidate, evaluate_benchmark, make_benchmark_instance
from .pareto_benchmark import coverage_rate, nondominated_vectors


def hypervolume_3d(points, reference):
    if len(reference) != 3 or any(not isfinite(value) for value in reference):
        raise ValueError("Invalid HV reference")
    if not points:
        return 0.0
    front = nondominated_vectors(points)
    if any(len(p) != 3 or any(p[i] >= reference[i] for i in range(3)) for p in front):
        raise ValueError("HV reference must be worse than all points")
    xs = sorted({p[0] for p in front} | {reference[0]})
    volume = 0.0
    for x1, x2 in zip(xs, xs[1:]):
        active = [p for p in front if p[0] <= x1]
        ys = sorted({p[1] for p in active} | {reference[1]})
        for y1, y2 in zip(ys, ys[1:]):
            zs = [p[2] for p in active if p[1] <= y1]
            if zs:
                volume += (x2 - x1) * (y2 - y1) * (reference[2] - min(zs))
    return volume


def _check_sets(a, r):
    if not a or not r:
        raise ValueError("Distance metric needs nonempty sets")
    d = len(r[0])
    if not d or any(len(p) != d or any(not isfinite(x) for x in p) for p in (*a, *r)):
        raise ValueError("Invalid distance vectors")


def generational_distance(a, r):
    _check_sets(a, r)
    return mean(min(dist(p, q) for q in r) for p in a)


def inverted_generational_distance(a, r):
    _check_sets(a, r)
    return mean(min(dist(q, p) for p in a) for q in r)


def normalize(point, lower, upper):
    if len(point) != len(lower) or len(point) != len(upper):
        raise ValueError("Normalization dimensions differ")
    if any(x < lo - 1e-9 or x > hi + 1e-9 for x, lo, hi in zip(point, lower, upper)):
        raise ValueError("Objective outside frozen normalization bounds")
    return tuple(0.0 if hi == lo else (x - lo) / (hi - lo)
                 for x, lo, hi in zip(point, lower, upper))


def _jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _csv(path, rows):
    if rows:
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def _scale(spec):
    labels = {(9, 18): "S0", (10, 20): "S1", (12, 24): "S2", (14, 28): "S3"}
    pair = spec["resources"], spec["jobs"]
    return f"{labels.get(pair, 'N')}_R{pair[0]}_J{pair[1]}"


def _key(row):
    return (row["instance_id"], row["algorithm"], int(row["search_seed"]),
            int(row.get("iteration_limit", row["iteration"])))


def _save(fig, folder, stem):
    fig.savefig(folder / f"{stem}.png", dpi=600, bbox_inches="tight")
    fig.savefig(folder / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)


def _merged_plot_front(fronts, instance_id, algorithm):
    """Merge seed fronts within one algorithm, then remove cross-run dominated points."""
    return nondominated_vectors([p for key, values in fronts.items()
                                 if key[0] == instance_id and key[1] == algorithm
                                 for p in values])


def _figures(folder, config, metrics, progress, fronts):
    directory = folder / "figures"
    directory.mkdir(exist_ok=True)
    colors = {"MOSA": "#1878a8", "NSGA-II": "#d87519"}
    scales = sorted({row["scale_id"] for row in metrics})
    spec = sorted(config["instance_specs"], key=lambda x: (x["jobs"], x["seed"]))[
        len(config["instance_specs"]) // 2]
    instance_id = make_benchmark_instance(spec["seed"], spec["resources"], spec["jobs"]).instance_id
    fig = plt.figure(figsize=(12, 9))
    axes = [fig.add_subplot(221, projection="3d")] + [fig.add_subplot(222 + i) for i in range(3)]
    for algorithm, color in colors.items():
        points = _merged_plot_front(fronts, instance_id, algorithm)
        if not points:
            continue
        array = np.asarray(points)
        axes[0].scatter(array[:, 0], array[:, 1], array[:, 2], label=algorithm,
                        color=color, s=18)
        for ax, (x, y) in zip(axes[1:], ((0, 1), (0, 2), (1, 2))):
            ax.scatter(array[:, x], array[:, y], color=color, s=15, alpha=.65)
            ax.set(xlabel=f"Objective {x+1}", ylabel=f"Objective {y+1}")
    axes[0].set(title=f"Empirical Pareto fronts: {instance_id}",
                xlabel="Objective 1", ylabel="Objective 2", zlabel="Objective 3")
    axes[0].legend()
    fig.tight_layout()
    _save(fig, directory, "fig01_pareto_fronts")
    for metric, name in (("HV", "fig02_hv_convergence"), ("GD", "fig03_gd_convergence"),
                         ("IGD", "fig04_igd_convergence")):
        columns = 2 if len(scales) > 1 else 1
        fig, axes = plt.subplots((len(scales) + columns - 1) // columns, columns,
                                 figsize=(12, 4 * ((len(scales) + columns - 1) // columns)),
                                 squeeze=False)
        for ax, scale in zip(axes.flat, scales):
            for algorithm, color in colors.items():
                xs = sorted({r["iteration"] for r in progress if r["scale_id"] == scale
                             and r["algorithm"] == algorithm})
                groups = [[r[metric] for r in progress if r["scale_id"] == scale
                           and r["algorithm"] == algorithm and r["iteration"] == x
                           and r[metric] != ""] for x in xs]
                valid = [(x, values) for x, values in zip(xs, groups) if values]
                if valid:
                    ax.plot([x for x, _ in valid], [median(v) for _, v in valid],
                            color=color, label=algorithm)
                    ax.fill_between([x for x, _ in valid],
                                    [np.quantile(v, .25) for _, v in valid],
                                    [np.quantile(v, .75) for _, v in valid],
                                    color=color, alpha=.18)
            ax.set(xlabel="Iteration (200 new candidates each)", ylabel=metric, title=scale)
            ax.grid(alpha=.2)
            ax.legend()
        for ax in list(axes.flat)[len(scales):]:
            ax.set_visible(False)
        fig.tight_layout()
        _save(fig, directory, name)
    fig, ax = plt.subplots(figsize=(11, 5))
    groups = [(scale, algorithm) for scale in scales for algorithm in colors]
    values = [[r["HV"] for r in metrics if r["scale_id"] == scale and
               r["algorithm"] == algorithm] for scale, algorithm in groups]
    boxes = ax.boxplot(values, tick_labels=[f"{s.split('_')[0]}\n{a}" for s, a in groups],
                       patch_artist=True)
    for box, (_, algorithm) in zip(boxes["boxes"], groups):
        box.set_facecolor(colors[algorithm])
        box.set_alpha(.55)
    ax.set(ylabel="HV", title="Final HV by neutral scale")
    fig.tight_layout()
    _save(fig, directory, "fig05_hv_boxplots")


def analyze(folder: Path) -> Path:
    folder = Path(folder)
    config = json.loads((folder / "run_config.json").read_text(encoding="utf-8"))
    if config["config"]["schema_version"] != "neutral_benchmark_iteration_v1":
        raise ValueError("Historical evaluation-budget runs cannot be mixed with iteration runs")
    with (folder / "run_summary.csv").open(encoding="utf-8-sig", newline="") as stream:
        summaries = list(csv.DictReader(stream))
    expected = len(config["instance_specs"]) * len(config["iteration_limits"]) * len(
        config["search_seeds"]) * 2
    if len(summaries) != expected or any(r["status"] != "passed" for r in summaries):
        raise ValueError(f"Expected {expected} complete runs, found {len(summaries)}")
    specs = {make_benchmark_instance(s["seed"], s["resources"], s["jobs"]).instance_id: s
             for s in config["instance_specs"]}
    scales = {key: _scale(spec) for key, spec in specs.items()}
    fronts = defaultdict(list)
    for row in _jsonl(folder / "final_fronts.jsonl"):
        fronts[_key(row)].append(row)
    progress = {}
    for row in _jsonl(folder / "progress_fronts.jsonl"):
        key = (*_key(row), int(row["iteration"]))
        if key in progress:
            raise ValueError(f"Duplicate checkpoint {key}")
        progress[key] = row["front"]
    bounds = {}
    for instance_id in specs:
        selected = [r for r in summaries if r["instance_id"] == instance_id]
        bounds[instance_id] = (
            tuple(min(json.loads(r["objective_min"])[i] for r in selected) for i in range(3)),
            tuple(max(json.loads(r["objective_max"])[i] for r in selected) for i in range(3)))
    normalized = {}
    for row in summaries:
        key = _key(row)
        members = fronts[key]
        if not members or len(members) != int(row["front_size"]) or len(members) != int(
                row["verification_passed"]):
            raise ValueError(f"Final front count mismatch for {key}")
        spec = specs[key[0]]
        instance = make_benchmark_instance(spec["seed"], spec["resources"], spec["jobs"])
        for member in members:
            candidate = BenchmarkCandidate(tuple(member["canonical_decision"]))
            result = evaluate_benchmark(instance, candidate)
            if (candidate.candidate_id != member["candidate_id"] or not result.feasible or
                    tuple(member["objective_vector"]) != result.objective_vector):
                raise ValueError(f"Saved final front failed independent recheck for {key}")
        final = progress.get((*key, key[3]))
        if final is None or sorted(map(tuple, final)) != sorted(
                tuple(m["objective_vector"]) for m in members):
            raise ValueError(f"Final checkpoint differs from final front for {key}")
        normalized[key] = [normalize(tuple(m["objective_vector"]), *bounds[key[0]])
                           for m in members]
    reference = {instance_id: nondominated_vectors(
        [p for key, values in normalized.items() if key[0] == instance_id for p in values])
        for instance_id in specs}
    out = folder / "analysis"
    out.mkdir(exist_ok=True)
    (out / "normalization.json").write_text(json.dumps({
        key: {"lower": bounds[key][0], "upper": bounds[key][1], "HV_reference": [1.1] * 3}
        for key in specs}, indent=2) + "\n", encoding="utf-8")
    with (out / "reference_fronts.jsonl").open("w", encoding="utf-8") as stream:
        for instance_id, values in reference.items():
            for point in values:
                stream.write(json.dumps({"instance_id": instance_id,
                                         "normalized_objective_vector": point}) + "\n")
    metrics = []
    for row in summaries:
        key = _key(row)
        points, ref = normalized[key], reference[key[0]]
        spec = specs[key[0]]
        metrics.append({"instance_id": key[0], "scale_id": scales[key[0]],
                        "resource_count": spec["resources"], "job_count": spec["jobs"],
                        "algorithm": key[1], "search_seed": key[2], "iteration": key[3],
                        "HV": hypervolume_3d(points, (1.1,) * 3),
                        "GD": generational_distance(points, ref),
                        "IGD": inverted_generational_distance(points, ref),
                        "feasible_rate": float(row["feasible_rate"])})
    _csv(out / "metrics_by_run.csv", metrics)
    progress_metrics = []
    for key, raw in sorted(progress.items()):
        instance_id, algorithm, seed, limit, iteration = key
        points = [normalize(tuple(p), *bounds[instance_id]) for p in raw]
        ref = reference[instance_id]
        spec = specs[instance_id]
        progress_metrics.append({
            "instance_id": instance_id, "scale_id": scales[instance_id],
            "resource_count": spec["resources"], "job_count": spec["jobs"],
            "algorithm": algorithm, "search_seed": seed, "iteration_limit": limit,
            "iteration": iteration, "HV": hypervolume_3d(points, (1.1,) * 3),
            "GD": generational_distance(points, ref) if points else "",
            "IGD": inverted_generational_distance(points, ref) if points else ""})
    _csv(out / "progress_metrics.csv", progress_metrics)
    scale_summary = []
    for scale in sorted(set(scales.values())):
        for algorithm in ("MOSA", "NSGA-II"):
            selected = [r for r in metrics if r["scale_id"] == scale
                        and r["algorithm"] == algorithm]
            for metric in ("HV", "GD", "IGD", "feasible_rate"):
                values = [r[metric] for r in selected]
                scale_summary.append({"scale_id": scale, "algorithm": algorithm, "metric": metric,
                                      "n_instances": len({r["instance_id"] for r in selected}),
                                      "n_runs": len(values), "best": max(values)
                                      if metric in ("HV", "feasible_rate")
                                      else min(values), "worst": min(values)
                                      if metric in ("HV", "feasible_rate")
                                      else max(values), "mean": mean(values),
                                      "variance": stdev(values) ** 2 if len(values) > 1 else 0.0,
                                      "std": stdev(values) if len(values) > 1 else 0.0})
    _csv(out / "scale_summary.csv", scale_summary)
    cover = []
    for instance_id in specs:
        groups = {algorithm: nondominated_vectors(
            [p for key, values in normalized.items() if key[0] == instance_id
             and key[1] == algorithm for p in values])
            for algorithm in ("MOSA", "NSGA-II")}
        cover.append({"instance_id": instance_id, "scale_id": scales[instance_id],
                      "MOSA_covers_NSGA2": coverage_rate(groups["MOSA"], groups["NSGA-II"]),
                      "NSGA2_covers_MOSA": coverage_rate(groups["NSGA-II"], groups["MOSA"])})
    _csv(out / "coverage_by_instance.csv", cover)
    cover_summary = []
    for scale in sorted(set(scales.values())):
        selected = [r for r in cover if r["scale_id"] == scale]
        row = {"scale_id": scale, "n_instances": len(selected)}
        for field in ("MOSA_covers_NSGA2", "NSGA2_covers_MOSA"):
            values = [r[field] for r in selected]
            row[field + "_mean"] = mean(values)
            row[field + "_std"] = stdev(values) if len(values) > 1 else 0.0
        cover_summary.append(row)
    _csv(out / "coverage_summary.csv", cover_summary)
    if config["mode"] in ("formal", "pilot"):
        _figures(folder, config, metrics, progress_metrics, normalized)
    if config["mode"] == "formal":
        tests = []
        for scale in sorted(set(scales.values())):
            for metric in ("HV", "GD", "IGD"):
                differences = []
                for instance_id in specs:
                    if scales[instance_id] == scale:
                        pair = [median(r[metric] for r in metrics if r["instance_id"] == instance_id
                                       and r["algorithm"] == algorithm)
                                for algorithm in ("MOSA", "NSGA-II")]
                        differences.append(pair[0] - pair[1])
                tests.append({"scale_id": scale, "metric": metric, "n_instances": len(differences),
                              "mosa_minus_nsga2_median": median(differences),
                              "wilcoxon_p": float(wilcoxon(differences).pvalue)
                              if any(differences) else 1.0})
        _csv(out / "statistical_tests.csv", tests)
        lines = ["# 中性基准迭代实验正式报告", "",
                 f"完成 {len(metrics)} 次运行；{len(specs)} 个预先固定的中性实例，"
                 f"每实例每算法 {len(config['search_seeds'])} 个搜索种子；"
                 f"每次 {config['iteration_limits'][0]} 轮。"
                 "每轮两算法各生成 200 个搜索新候选。最终前沿已独立复核。",
                 "经验参考前沿按实例构造，不是真实 Pareto 最优前沿。", "",
                 "| 规模 | 算法 | HV 最优/最差/均值/方差 | GD 均值±标准差 | IGD 均值±标准差 | 搜索候选可行比例均值±标准差 |",
                 "| --- | --- | --- | --- | --- | --- |"]
        for scale in sorted(set(scales.values())):
            for algorithm in ("MOSA", "NSGA-II"):
                rows = {r["metric"]: r for r in scale_summary if r["scale_id"] == scale
                        and r["algorithm"] == algorithm}
                lines.append(f"| {scale} | {algorithm} | "
                             f"{rows['HV']['best']:.4f}/{rows['HV']['worst']:.4f}/"
                             f"{rows['HV']['mean']:.4f}/{rows['HV']['variance']:.5f} | "
                             f"{rows['GD']['mean']:.4f}±{rows['GD']['std']:.4f} | "
                             f"{rows['IGD']['mean']:.4f}±{rows['IGD']['std']:.4f} | "
                             f"{rows['feasible_rate']['mean']:.4f}±{rows['feasible_rate']['std']:.4f} |")
        lines += ["", "## 双向支配覆盖率", "",
                  "| 规模 | MOSA 支配 NSGA-II (%) | NSGA-II 支配 MOSA (%) |",
                  "| --- | ---: | ---: |"]
        for row in cover_summary:
            lines.append(f"| {row['scale_id']} | {row['MOSA_covers_NSGA2_mean']:.2f}±"
                         f"{row['MOSA_covers_NSGA2_std']:.2f} | "
                         f"{row['NSGA2_covers_MOSA_mean']:.2f}±"
                         f"{row['NSGA2_covers_MOSA_std']:.2f} |")
        lines += ["", "## 图表", "",
                  "- [Pareto 前沿](figures/fig01_pareto_fronts.png)",
                  "- [HV 迭代曲线](figures/fig02_hv_convergence.png)",
                  "- [GD 迭代曲线](figures/fig03_gd_convergence.png)",
                  "- [IGD 迭代曲线](figures/fig04_igd_convergence.png)",
                  "- [HV 箱线图](figures/fig05_hv_boxplots.png)",
                  "", "双侧配对 Wilcoxon 见 [统计表](analysis/statistical_tests.csv)。"
                  "本报告只针对独立中性基准，不代表 V2 应用模型。"]
        (folder / "formal_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    elif config["mode"] == "pilot":
        lines = ["# 中性基准迭代预实验", "",
                 f"完成 {len(metrics)} 次运行，每次 {config['iteration_limits'][0]} 轮。"
                 "每轮两算法各生成 200 个搜索新候选。", "",
                 "| 规模 | 算法 | 运行数 | HV 均值 | GD 均值 | IGD 均值 | 搜索候选可行比例均值 |",
                 "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
        for scale in sorted(set(scales.values())):
            for algorithm in ("MOSA", "NSGA-II"):
                selected = [r for r in metrics if r["scale_id"] == scale
                            and r["algorithm"] == algorithm]
                lines.append(f"| {scale} | {algorithm} | {len(selected)} | "
                             f"{mean(r['HV'] for r in selected):.5f} | "
                             f"{mean(r['GD'] for r in selected):.5f} | "
                             f"{mean(r['IGD'] for r in selected):.5f} | "
                             f"{mean(r['feasible_rate'] for r in selected):.5f} |")
        lines += ["", "检查点见 [逐轮指标](analysis/progress_metrics.csv)。",
                  "[HV 曲线](figures/fig02_hv_convergence.png)、"
                  "[GD 曲线](figures/fig03_gd_convergence.png)、"
                  "[IGD 曲线](figures/fig04_igd_convergence.png)。",
                  "预实验末段收敛检查后再冻结正式轮次。"]
        (folder / "pilot_iteration_report.md").write_text("\n".join(lines) + "\n",
                                                             encoding="utf-8")
    inputs = ("run_config.json", "run_summary.csv", "final_fronts.jsonl", "progress_fronts.jsonl")
    (out / "analysis_manifest.json").write_text(json.dumps({
        "analysis_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "inputs_sha256": {name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
                          for name in inputs}, "reference_type": "empirical final fronts",
        "HV_reference": [1.1] * 3}, indent=2) + "\n", encoding="utf-8")
    print(f"Analysis output: {out}", flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    analyze(parser.parse_args().run_dir)


if __name__ == "__main__":
    main()
