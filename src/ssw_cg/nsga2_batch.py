"""Optional ten-instance environment diagnostic batch; run via run_nsga2_diagnostics.ps1."""
from __future__ import annotations

import csv
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

from .config import ROOT
from .nsga2 import NSGA2Config
from .nsga2_experiment import run_saved_instance


def _json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _front_statistics(path: Path, expected_size: int) -> dict:
    verification = _json(path / "verification.json")
    checked, passed = verification.get("checked"), verification.get("passed")
    if (verification.get("valid") is not True or type(checked) is not int or
            type(passed) is not int or checked != passed or checked != expected_size):
        raise ValueError(f"{path}: 最终第一非支配层独立复核失败或计数不一致")
    front = _json(path / "final_front.json")
    if len(front) != expected_size:
        raise ValueError(f"{path}: final_front.json 与最终第一非支配层规模不一致")
    return {
        "verification_passed": passed, "verification_valid": verification["valid"],
        "final_front_unique_s_assignments": len({tuple(item["solution"]["sensor_by_target"])
                                                   for item in front}),
        "final_front_unique_d_assignments": len({tuple(item["solution"]["command_by_target"])
                                                   for item in front}),
        "final_front_unique_a_assignments": len({
            tuple(tuple(group) for group in item["solution"]["attackers_by_target"])
            for item in front}),
    }


def _figures(folder: Path, runs: list[tuple[dict, Path]]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    fonts = {item.name for item in font_manager.fontManager.ttflist}
    for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC"):
        if name in fonts:
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["svg.fonttype"] = "none"
    seeds = [summary["environment_seed"] for summary, _ in runs]

    def save(fig, stem):
        fig.savefig(folder / f"{stem}.png", dpi=300, bbox_inches="tight")
        fig.savefig(folder / f"{stem}.svg", bbox_inches="tight")
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    x = range(len(runs))
    ax.bar([v - .18 for v in x], [s["counts"]["initial_feasible"] / 20 for s, _ in runs],
           width=.36, label="初始可行比例")
    ax.bar([v + .18 for v in x], [s["counts"]["final_feasible_population"] / 20 for s, _ in runs],
           width=.36, label="最终可行比例")
    ax.set_xticks(list(x), [str(seed) for seed in seeds])
    ax.set(xlabel="环境种子", ylabel="可行比例", title="NSGA-II 初始与最终种群可行性")
    ax.legend(frameon=False)
    save(fig, "fig01_feasibility")

    codes = Counter()
    for summary, _ in runs:
        codes.update(summary["diagnostics"]["violations"]["candidate_count_by_code"])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(list(codes), list(codes.values()))
    ax.tick_params(axis="x", rotation=20)
    ax.set(ylabel="涉及候选数（可跨代码重复）", title="十份实例的约束违反分布")
    save(fig, "fig02_violations")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar([str(seed) for seed in seeds], [s["environment"]["d_capacity_margin"]
                                            for s, _ in runs])
    ax.set(xlabel="环境种子", ylabel="D 总容量余量（次）", title="指控节点容量余量")
    save(fig, "fig03_d_capacity_margin")

    fig, ax = plt.subplots(figsize=(8, 4.8))
    for summary, path in runs:
        with (path / "trace.csv").open(encoding="utf-8-sig", newline="") as file:
            trace = list(csv.DictReader(file))
        ax.plot([int(row["evaluations"]) for row in trace],
                [int(row["feasible_front_size"]) for row in trace],
                label=str(summary["environment_seed"]), linewidth=1)
    ax.set(xlabel="函数评价次数 FE（次）", ylabel="可行第一非支配层规模（个）",
           title="NSGA-II 搜索过程中的可行第一层")
    ax.legend(ncol=2, frameon=False, fontsize=8)
    save(fig, "fig04_front_progress")

    points = [(summary["environment_seed"], item) for summary, path in runs
              for item in _json(path / "final_front.json")]
    fig = plt.figure(figsize=(8, 6))
    ax = fig.add_subplot(projection="3d")
    scatter = ax.scatter([item["f1"] for _, item in points],
                         [item["f2"] for _, item in points],
                         [item["f3"] for _, item in points],
                         c=[seed for seed, _ in points], cmap="viridis", s=14)
    ax.set(xlabel="效益 f1（最大化）", ylabel="成本 f2（最小化）",
           zlabel="威胁 f3（最小化）", title="各实例最终可行第一层三目标分布")
    fig.colorbar(scatter, ax=ax, shrink=.55, label="环境种子")
    save(fig, "fig05_final_front_3d")

    for left, right in (("f1", "f2"), ("f1", "f3"), ("f2", "f3")):
        fig, ax = plt.subplots(figsize=(7, 4.5))
        scatter = ax.scatter([item[left] for _, item in points],
                             [item[right] for _, item in points],
                             c=[seed for seed, _ in points], cmap="viridis", s=16)
        ax.set(xlabel=left, ylabel=right, title=f"最终可行第一层 {left}–{right} 投影")
        fig.colorbar(scatter, ax=ax, label="环境种子")
        save(fig, f"fig_{left}_{right}")


def run_batch(output_root: Path = ROOT / "outputs/nsga2_batches") -> Path:
    instances = sorted((ROOT / "outputs/instances").glob("*/instance.json"))
    expected = set(range(1001, 1011))
    if len(instances) != 10 or {int(path.parent.name.split("_seed_")[1][:4])
                                for path in instances} != expected:
        raise ValueError("expected exactly the ten saved 1001–1010 instances")
    folder = output_root.resolve() / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    folder.mkdir(parents=True, exist_ok=False)

    def announce(message: str) -> None:
        line = f"{datetime.now().isoformat(timespec='seconds')} {message}"
        with (folder / "progress.log").open("a", encoding="utf-8") as file:
            file.write(line + "\n")
        print(line, flush=True)

    announce(f"开始 NSGA-II 环境诊断；结果目录：{folder}")
    settings = NSGA2Config(population_size=20, max_evaluations=500)
    runs = []
    rows = []
    for index, instance in enumerate(instances, start=1):
        announce(f"[{index}/10] 开始环境 {instance.parent.name}，预算 500 FE")
        path = run_saved_instance(instance.parent, settings, 7, folder / "runs")
        summary = _json(path / "run_summary.json")
        front_statistics = _front_statistics(path, summary["counts"]["final_front_size"])
        announce(f"[{index}/10] 完成：可行评价 {summary['counts']['feasible_evaluated']}/500，"
                 f"第一层复核 {front_statistics['verification_passed']} 个")
        runs.append((summary, path))
        rows.append({"instance_id": summary["instance_id"], "environment_seed": summary["environment_seed"],
                     "search_seed": 7, "evaluations": 500,
                     "initial_feasible": summary["counts"]["initial_feasible"],
                     "feasible_evaluated": summary["counts"]["feasible_evaluated"],
                     "feasible_evaluated_rate": summary["counts"]["feasible_evaluated"] / 500,
                     "final_feasible": summary["counts"]["final_feasible_population"],
                     "final_front_size": summary["counts"]["final_front_size"],
                     "final_front_unique": summary["counts"]["final_front_unique_solutions"],
                     **front_statistics,
                     "d_capacity_margin": summary["environment"]["d_capacity_margin"],
                     "d_saturated": summary["environment"]["d_saturated_in_certificate"],
                     "single_d_replacements": summary["environment"]["single_d_replacements_total"],
                     "feasible_d_swaps": summary["environment"]["feasible_two_target_d_swaps"],
                     "run_directory": str(path.relative_to(folder))})
    announce("重复运行环境 1001，检查固定种子可复现性")
    repeat = run_saved_instance(instances[0].parent, settings, 7, folder / "repeat")
    repeat_summary = _json(repeat / "run_summary.json")
    _front_statistics(repeat, repeat_summary["counts"]["final_front_size"])
    original_path = runs[0][1]
    reproducible = all((original_path / name).read_bytes() == (repeat / name).read_bytes()
                       for name in ("final_population.json", "final_front.json", "trace.csv",
                                    "front_progress.csv", "verification.json"))
    if not reproducible:
        raise RuntimeError("seed 1001 repeat did not reproduce algorithm outputs")
    announce("环境 1001 重复运行一致；正在写入汇总和图表")
    _csv(folder / "index.csv", [{"environment_seed": row["environment_seed"],
                                "search_seed": row["search_seed"],
                                "run_directory": row["run_directory"]} for row in rows] +
         [{"environment_seed": 1001, "search_seed": 7,
           "run_directory": str(repeat.relative_to(folder))}])
    _csv(folder / "analysis_summary.csv", rows)
    _json_payload = {"instances": 10, "evaluations_per_instance": 500, "population_size": 20,
                     "search_seed": 7, "seed_1001_repeat_identical": reproducible,
                     "runs": rows}
    (folder / "batch_summary.json").write_text(json.dumps(_json_payload, ensure_ascii=False,
                                                           indent=2) + "\n", encoding="utf-8")
    _figures(folder, runs)
    table = "\n".join(f"| {row['environment_seed']} | {row['initial_feasible']}/20 | "
                      f"{row['feasible_evaluated']}/500 | {row['final_feasible']}/20 | "
                      f"{row['final_front_size']} | "
                      f"{row['final_front_unique']} | "
                      f"{row['final_front_unique_s_assignments']} | "
                      f"{row['final_front_unique_d_assignments']} | "
                      f"{row['final_front_unique_a_assignments']} | "
                      f"{row['d_capacity_margin']} | {row['single_d_replacements']} | "
                      f"{row['feasible_d_swaps']} | {row['verification_passed']} |" for row in rows)
    (folder / "analysis_report.md").write_text(
        "# NSGA-II 十份合成实例环境诊断\n\n"
        "每个实例使用现有 L3 证书、种群20、搜索种子7、预算500 FE；未重新生成或改写实例。"
        "本批次用于环境检查，不作 MOSA/NSGA-II 性能优劣结论。\n\n"
        "| 环境种子 | 初始可行 | 过程中可行 | 最终可行 | 最终可行第一层 | 第一层唯一方案 | "
        "唯一S分配 | 唯一D分配 | 唯一A分配 | D容量余量 | 单目标D替代数 | "
        "可行双目标D交换数 | 独立复核通过 |\n"
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |\n" + table + "\n\n"
        f"环境1001重复运行的非时间输出完全一致：{reproducible}。各实例详细违反代码、"
        "资源负载和目标概率见各自的 run_summary.json；图表见本目录 PNG/SVG。"
        "单种子结果不构成正式算法比较。\n", encoding="utf-8")
    announce(f"批次完成；报告：{folder / 'analysis_report.md'}")
    return folder


if __name__ == "__main__":
    print(run_batch())
