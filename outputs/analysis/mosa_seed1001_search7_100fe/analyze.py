"""Audit the two recorded 100-FE runs and rebuild their diagnostic figures."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from ssw_cg.evaluation import evaluate_solution
from ssw_cg.models import ConstructionSolution, SyntheticCase
from ssw_cg.pareto import canonical_solution_bytes, dominates, solution_sha256

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ORIGINAL = ROOT / "outputs/preexperiments/20261227_100712_048882_base_seed_1001_81c77139_seed7"
NEW_RUNS = sorted((HERE / "new_run").glob("*/run_summary.json"))
BASE_COMMIT = "2abbbcab47aebd22f9b7f9908d1463bfeb615ec0"
RELATIONS = ("candidate_dominates_current", "current_dominates_candidate",
             "mutually_nondominated", "equal_objective_vector")
CODES = ("SOLUTION_R_LINK", "SOLUTION_C_LINK", "SOLUTION_CAPACITY", "SOLUTION_THRESHOLD")


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=0, abs_tol=1e-8)


def load_run(directory: Path) -> dict:
    require(directory.is_dir(), f"missing run directory: {directory}")
    with (directory / "trace.csv").open(encoding="utf-8-sig", newline="") as file:
        trace = list(csv.DictReader(file))
    with (directory / "archive_progress.csv").open(encoding="utf-8-sig", newline="") as file:
        progress = list(csv.DictReader(file))
    return {"path": directory,
            "summary": json.loads((directory / "run_summary.json").read_text(encoding="utf-8")),
            "trace": trace, "progress": progress,
            "archive": json.loads((directory / "archive.json").read_text(encoding="utf-8")),
            "verification": json.loads((directory / "verification.json").read_text(encoding="utf-8"))}


def solution_from_json(raw: dict) -> ConstructionSolution:
    return ConstructionSolution(tuple(raw["sensor_by_target"]), tuple(raw["command_by_target"]),
                                tuple(tuple(group) for group in raw["attackers_by_target"]))


def audit(run: dict, *, historical: bool) -> dict:
    summary, counts = run["summary"], run["summary"]["counts"]
    label = "original" if historical else "new"
    require(summary["algorithm"] == "mosa_baseline" and summary["evaluations"] == 100,
            f"{label}: wrong algorithm or FE")
    require(summary["environment_seed"] == 1001 and summary["search_seed"] == 7,
            f"{label}: wrong seeds")
    require(summary["evaluations"] == 1 + counts["proposals"], f"{label}: FE identity")
    category_keys = ("structural_invalid", "model_infeasible", "same_proposals", "feasible_proposals")
    require(counts["proposals"] == sum(counts[key] for key in category_keys),
            f"{label}: proposal categories")
    violations = counts["violations"]
    candidates = violations["candidate_count_by_code"]
    occurrences = violations["occurrence_count_by_code"]
    for code in set(candidates) | set(occurrences):
        require(0 <= candidates.get(code, 0) <= occurrences.get(code, 0),
                f"{label}: inconsistent violation counts for {code}")
    acceptance = counts["acceptance"]
    relation_counts = acceptance["candidate_count_by_relation"]
    accepted = acceptance["accepted_count_by_relation"]
    rejected = acceptance["rejected_count_by_relation"]
    require(sum(relation_counts.values()) == counts["feasible_proposals"],
            f"{label}: relation counts")
    require(sum(accepted.values()) == counts["accepted"], f"{label}: accepted count")
    for relation in RELATIONS:
        require(relation_counts.get(relation, 0) == accepted.get(relation, 0) +
                rejected.get(relation, 0), f"{label}: acceptance decomposition {relation}")

    instance_dir = ROOT / "outputs/instances" / summary["instance_id"]
    input_names = {"instance": "instance.json", "manifest": "manifest.json", "check": "check.json"}
    actual_input = {key: digest((instance_dir / name).read_bytes())
                    for key, name in input_names.items()}
    integrity = summary["input_integrity"]
    require(integrity["unchanged"] and integrity["before"] == integrity["after"] == actual_input,
            f"{label}: input bytes changed")
    for key in input_names:
        require(summary[f"{key}_sha256"] == actual_input[key], f"{label}: {key} hash")
    manifest = json.loads((instance_dir / "manifest.json").read_text(encoding="utf-8"))
    require(manifest["instance_sha256"] == actual_input["instance"], f"{label}: manifest content")
    case = SyntheticCase.from_dict(json.loads((instance_dir / "instance.json").read_text(encoding="utf-8")))
    certificate = json.loads((instance_dir / "check.json").read_text(encoding="utf-8"))["certificate"]
    initial = ConstructionSolution.from_certificate(certificate)
    require(summary["initial_solution_sha256"] == solution_sha256(initial),
            f"{label}: initial solution hash")
    require(digest(canonical_solution_bytes(initial)) == summary["initial_solution_sha256"],
            f"{label}: canonical serialization")

    source_hashes = summary["source_files_sha256"]
    require(list(source_hashes) == sorted(source_hashes), f"{label}: source order")
    bundle = digest(json.dumps(source_hashes, sort_keys=True,
                               separators=(",", ":")).encode("utf-8"))
    require(bundle == summary["source_bundle_sha256"], f"{label}: source bundle")
    for name, recorded in source_hashes.items():
        if historical:
            payload = subprocess.check_output(["git", "show", f"{BASE_COMMIT}:src/ssw_cg/{name}"],
                                              cwd=ROOT)
        else:
            payload = (ROOT / "src/ssw_cg" / name).read_bytes()
        require(digest(payload) == recorded, f"{label}: source hash {name}")

    grouped: dict[int, list[dict]] = defaultdict(list)
    for row in run["progress"]:
        grouped[int(row["evaluations"])].append(row)
    expected_fe = [1, 20, 40, 60, 80, 100]
    require(sorted(grouped) == expected_fe, f"{label}: checkpoint FE")
    trace = {int(row["evaluations"]): row for row in run["trace"]}
    require(sorted(trace) == expected_fe[1:], f"{label}: trace FE")
    checkpoints = []
    previous_ids: set[str] = set()
    for checkpoint_index, fe in enumerate(expected_fe):
        rows = grouped[fe]
        require(rows and all(int(row["archive_size"]) == len(rows) for row in rows),
                f"{label}: checkpoint size {fe}")
        require(all(int(row["checkpoint_index"]) == checkpoint_index for row in rows),
                f"{label}: checkpoint index {fe}")
        require([int(row["archive_member_index"]) for row in rows] == list(range(len(rows))),
                f"{label}: member order {fe}")
        ids = [row["solution_sha256"] for row in rows]
        require(all(re.fullmatch(r"[0-9a-f]{64}", value) for value in ids),
                f"{label}: invalid solution hash {fe}")
        require(len(ids) == len(set(ids)), f"{label}: duplicate solution hash {fe}")
        vectors = [tuple(float(row[key]) for key in ("g1", "g2", "g3")) for row in rows]
        require(len(vectors) == len(set(vectors)), f"{label}: duplicate objective vector {fe}")
        for row, vector in zip(rows, vectors):
            require(close(vector[0], -float(row["f1"])) and
                    close(vector[1], float(row["f2"])) and
                    close(vector[2], float(row["f3"])), f"{label}: objective directions {fe}")
        require(not any(dominates(a, b) for i, a in enumerate(vectors)
                        for j, b in enumerate(vectors) if i != j),
                f"{label}: dominated checkpoint member {fe}")
        if fe in trace:
            require(int(trace[fe]["archive_size"]) == len(rows), f"{label}: trace size {fe}")
        current_ids = set(ids)
        checkpoints.append({"evaluations": fe, "archive_size": len(rows),
                            "new_since_previous": len(current_ids - previous_ids),
                            "removed_since_previous": len(previous_ids - current_ids),
                            "archive_inserted_cumulative": int(trace[fe]["archive_inserted"]) if fe in trace else 0,
                            "feasible_cumulative": int(trace[fe]["feasible_proposals"]) if fe in trace else 0,
                            "model_infeasible_cumulative": int(trace[fe]["model_infeasible"]) if fe in trace else 0,
                            **{f"{key}_{bound}": (min if bound == "min" else max)(
                                float(row[key]) for row in rows)
                                for key in ("f1", "f2", "f3") for bound in ("min", "max")}})
        previous_ids = current_ids

    archive = run["archive"]
    verification = run["verification"]
    require(len(archive) == summary["archive_size"] == verification["checked"] ==
            verification["passed"] == summary["verification_evaluations"] and
            verification["valid"] and not verification["errors"], f"{label}: final verification")
    final_ids, final_vectors = [], []
    for item in archive:
        solution = solution_from_json(item["solution"])
        result = evaluate_solution(case, solution)
        require(result.structure_valid and result.feasible, f"{label}: infeasible final solution")
        require(all(close(recorded, actual) for recorded, actual in zip(
                (item["f1"], item["f2"], item["f3"]),
                (result.strike_benefit, result.resource_cost, result.damage_threat))),
                f"{label}: raw objective mismatch")
        require(len(item["minimization_vector"]) == 3 and
                all(close(recorded, actual) for recorded, actual in zip(
                    item["minimization_vector"], result.minimization_vector)),
                f"{label}: vector mismatch")
        final_ids.append(solution_sha256(solution))
        final_vectors.append(tuple(result.minimization_vector))
    require(len(final_ids) == len(set(final_ids)) and len(final_vectors) == len(set(final_vectors)),
            f"{label}: duplicate final member")
    require(not any(dominates(a, b) for i, a in enumerate(final_vectors)
                    for j, b in enumerate(final_vectors) if i != j),
            f"{label}: dominated final member")
    final_snapshot = {row["solution_sha256"]: tuple(float(row[key]) for key in ("g1", "g2", "g3"))
                      for row in grouped[100]}
    require(set(final_ids) == set(final_snapshot) and
            all(all(close(a, b) for a, b in zip(vector, final_snapshot[identity]))
                for identity, vector in zip(final_ids, final_vectors)),
            f"{label}: final snapshot does not match archive")
    require(int(trace[100]["feasible_proposals"]) == counts["feasible_proposals"] and
            int(trace[100]["model_infeasible"]) == counts["model_infeasible"] and
            int(trace[100]["archive_inserted"]) == counts["archive_inserted"],
            f"{label}: trace totals")
    return {"input_hashes": actual_input, "source_hashes": source_hashes,
            "source_bundle_sha256": bundle, "initial_solution_sha256": solution_sha256(initial),
            "checkpoints": checkpoints, "final_solution_ids": final_ids,
            "final_vectors": final_vectors, "audit_passed": True}


def save_figure(fig, stem: str) -> None:
    fig.savefig(HERE / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(HERE / f"{stem}.svg", bbox_inches="tight")
    svg = HERE / f"{stem}.svg"
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines()) +
                   "\n", encoding="utf-8")
    plt.close(fig)


def setup_plots() -> None:
    available = {item.name for item in font_manager.fontManager.ttflist}
    for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC"):
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            break
    else:
        raise RuntimeError("no Chinese font available for figures")
    plt.rcParams.update({"axes.unicode_minus": False, "svg.fonttype": "none",
                         "figure.facecolor": "white", "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 10})


def make_archive_size_figure(run: dict) -> None:
    sizes = {int(row["evaluations"]): int(row["archive_size"]) for row in run["progress"]}
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    ax.plot(sorted(sizes), [sizes[fe] for fe in sorted(sizes)], marker="o",
            linewidth=1.8, color="#225ea8")
    ax.set(xlabel="函数评价次数 FE（次）", ylabel="Pareto 档案规模（个）", title="基础 MOSA 的档案规模变化")
    ax.set_xticks([1, 20, 40, 60, 80, 100])
    ax.grid(axis="y", alpha=.25)
    save_figure(fig, "fig01_archive_size")


def make_figures(run: dict, metrics: dict) -> None:
    setup_plots()
    trace = run["trace"]
    make_archive_size_figure(run)
    labels = ["结构错误", "模型不可行", "与当前解相同", "可行且不同"]
    keys = ["structural_invalid", "model_infeasible", "same_proposals", "feasible_proposals"]
    values = [run["summary"]["counts"][key] for key in keys]
    fig, ax = plt.subplots(figsize=(7.2, 4.3))
    bars = ax.bar(labels, values, color=["#8c8c8c", "#d95f0e", "#9ecae1", "#238b45"])
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f"{value}（{value/sum(values):.1%}）", ha="center", va="bottom")
    ax.set_ylim(0, max(values) * 1.2)
    ax.set(ylabel="候选数量（个）", title="基础 MOSA 的候选方案分类")
    ax.grid(axis="y", alpha=.2)
    save_figure(fig, "fig02_candidate_categories")

    candidate_counts = metrics["violations"]["candidate_count_by_code"]
    occurrence_counts = metrics["violations"]["occurrence_count_by_code"]
    codes = list(CODES) + sorted((set(candidate_counts) | set(occurrence_counts)) - set(CODES))
    code_names = {"SOLUTION_R_LINK": "R 关系", "SOLUTION_C_LINK": "C 关系",
                  "SOLUTION_CAPACITY": "容量", "SOLUTION_THRESHOLD": "毁伤门限"}
    x = list(range(len(codes)))
    fig, ax = plt.subplots(figsize=(7.4, 4.5))
    ax.bar([v - .18 for v in x], [candidate_counts.get(code, 0) for code in codes],
           width=.36, label="涉及候选数", color="#3182bd")
    ax.bar([v + .18 for v in x], [occurrence_counts.get(code, 0) for code in codes],
           width=.36, label="违反条目数", color="#e6550d")
    ax.set_xticks(x, [code_names.get(code, code) for code in codes])
    ax.set(ylabel="数量（个／条）", title="约束违反原因：候选数与条目数")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=.2)
    save_figure(fig, "fig03_constraint_violations")

    archive = run["archive"]
    f1 = [item["f1"] for item in archive]
    f2 = [item["f2"] for item in archive]
    f3 = [item["f3"] for item in archive]
    fig = plt.figure(figsize=(7, 5.7))
    ax = fig.add_subplot(projection="3d")
    ax.scatter(f1, f2, f3, color="#225ea8", s=32, depthshade=False)
    ax.set(xlabel="打击效益 f1（合成单位，最大化）",
           ylabel="调用成本 f2（合成单位，最小化）",
           zlabel="损伤威胁 f3（无量纲，最小化）", title="最终三目标 Pareto 档案")
    ax.view_init(elev=23, azim=-56)
    save_figure(fig, "fig04_pareto_3d")

    groups = defaultdict(list)
    for row in run["progress"]:
        groups[int(row["evaluations"])].append(row)
    fig = plt.figure(figsize=(7.6, 6.0))
    ax = fig.add_subplot(projection="3d")
    colors = plt.colormaps["viridis"]([.05, .22, .39, .56, .73, .90])
    markers = ["o", "s", "^", "D", "P", "X"]
    for (fe, rows), color, marker in zip(sorted(groups.items()), colors, markers):
        ax.scatter([float(row["f1"]) for row in rows],
                   [float(row["f2"]) for row in rows],
                   [float(row["f3"]) for row in rows],
                   label=f"FE={fe}", color=color, marker=marker, s=28,
                   alpha=.82, depthshade=False)
    ax.set(xlabel="打击效益 f1（最大化）", ylabel="调用成本 f2（最小化）",
           zlabel="损伤威胁 f3（最小化）", title="Pareto 档案在六个 FE 检查点的演化")
    ax.legend(loc="upper left", bbox_to_anchor=(1.02, 1), frameon=False)
    ax.view_init(elev=23, azim=-56)
    save_figure(fig, "fig05_pareto_evolution")

    projections = (("f1", "f2", "打击效益 f1（最大化）", "调用成本 f2（最小化）", "fig06_f1_f2"),
                   ("f1", "f3", "打击效益 f1（最大化）", "损伤威胁 f3（最小化）", "fig07_f1_f3"),
                   ("f2", "f3", "调用成本 f2（最小化）", "损伤威胁 f3（最小化）", "fig08_f2_f3"))
    for left, right, x_label, y_label, stem in projections:
        fig, ax = plt.subplots(figsize=(6.2, 4.5))
        ax.scatter([item[left] for item in archive], [item[right] for item in archive],
                   color="#225ea8", s=30)
        ax.set(xlabel=x_label, ylabel=y_label, title=f"最终档案的 {left}–{right} 二维投影")
        ax.grid(alpha=.2)
        save_figure(fig, stem)


def main() -> None:
    require(len(NEW_RUNS) == 1, "expected exactly one new 100-FE run")
    original, new = load_run(ORIGINAL), load_run(NEW_RUNS[0].parent)
    old_audit = audit(original, historical=True)
    new_audit = audit(new, historical=False)
    old_summary, new_summary = original["summary"], new["summary"]
    comparisons = {"candidate_classification": old_summary["counts"] == new_summary["counts"],
                   "acceptance_relations": old_summary["counts"]["acceptance"] ==
                   new_summary["counts"]["acceptance"],
                   "final_archive": original["archive"] == new["archive"],
                   "archive_progress": original["progress"] == new["progress"],
                   "trace": original["trace"] == new["trace"],
                   "input_hashes": old_audit["input_hashes"] == new_audit["input_hashes"],
                   "initial_solution_hash": old_audit["initial_solution_sha256"] ==
                   new_audit["initial_solution_sha256"],
                   "shared_algorithm_source_hashes": all(
                       old_audit["source_hashes"][name] == new_audit["source_hashes"][name]
                       for name in ("evaluation.py", "models.py", "mosa.py", "pareto.py"))}
    require(all(comparisons.values()), "algorithm-related outputs differ between runs")
    counts = old_summary["counts"]
    candidate_total = counts["proposals"]
    category_keys = ("structural_invalid", "model_infeasible", "same_proposals", "feasible_proposals")
    categories = {key: {"count": counts[key], "share_of_proposals": counts[key]/candidate_total}
                  for key in category_keys}
    acceptance = counts["acceptance"]
    relations = {}
    for relation in RELATIONS:
        proposed = acceptance["candidate_count_by_relation"].get(relation, 0)
        accepted = acceptance["accepted_count_by_relation"].get(relation, 0)
        rejected = acceptance["rejected_count_by_relation"].get(relation, 0)
        relations[relation] = {"candidate_count": proposed, "accepted_count": accepted,
                               "rejected_count": rejected,
                               "acceptance_rate": accepted/proposed if proposed else None}
    metrics = {"original_run": str(ORIGINAL), "new_run": str(new["path"]),
               "instance_id": old_summary["instance_id"], "environment_seed": 1001,
               "search_seed": 7, "evaluations": 100, "proposals": candidate_total,
               "algorithm": old_summary["algorithm"],
               "algorithm_version": old_summary["algorithm_version"],
               "final_archive_size": len(original["archive"]),
               "categories": categories, "violations": counts["violations"],
               "relations": relations,
               "direct_accepted": sum(relations[key]["accepted_count"] for key in RELATIONS
                                      if key != "current_dominates_candidate"),
               "annealing_accepted": relations["current_dominates_candidate"]["accepted_count"],
               "archive_inserted": counts["archive_inserted"],
               "archive_truncations": counts["archive_truncations"],
               "checkpoints": old_audit["checkpoints"],
               "final_objective_ranges": {key: {"min": min(item[key] for item in original["archive"]),
                                                "max": max(item[key] for item in original["archive"])}
                                          for key in ("f1", "f2", "f3")},
               "audit": {"original_passed": old_audit["audit_passed"],
                         "new_passed": new_audit["audit_passed"],
                         "original_source_verified_against_git_commit": BASE_COMMIT,
                         "final_recomputed": len(original["archive"]),
                         "snapshot_rows": len(original["progress"])},
               "analysis_environment": {"python_version": platform.python_version(),
                                        "matplotlib_version": matplotlib.__version__}}
    (HERE / "analysis_metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
                                                  encoding="utf-8")
    with (HERE / "analysis_summary.csv").open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(old_audit["checkpoints"][0]))
        writer.writeheader()
        writer.writerows(old_audit["checkpoints"])
    comparison = {"original_run": str(ORIGINAL), "new_run": str(new["path"]),
                  "matching_algorithm_outputs": comparisons,
                  "original_source_files_sha256": old_audit["source_hashes"],
                  "new_source_files_sha256": new_audit["source_hashes"],
                  "original_source_bundle_sha256": old_audit["source_bundle_sha256"],
                  "new_source_bundle_sha256": new_audit["source_bundle_sha256"],
                  "original_implementation_version": old_summary.get("implementation_version"),
                  "new_implementation_version": new_summary["implementation_version"],
                  "new_runtime_environment": new_summary["runtime_environment"],
                  "time_seconds": {"original": old_summary["total_elapsed_seconds"],
                                   "new": new_summary["total_elapsed_seconds"]}}
    (HERE / "run_comparison.json").write_text(json.dumps(comparison, ensure_ascii=False, indent=2) + "\n",
                                               encoding="utf-8")
    make_figures(original, metrics)
    print(json.dumps({"audit": metrics["audit"], "comparisons": comparisons,
                      "checkpoints": old_audit["checkpoints"],
                      "objective_ranges": metrics["final_objective_ranges"]},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    if sys.argv[1:] == ["--figure1-only"]:
        setup_plots()
        make_archive_size_figure(load_run(ORIGINAL))
    else:
        main()
