import csv
from copy import deepcopy
import json

import pytest

from ssw_cg.analyze_benchmark import (analyze, generational_distance, hypervolume_3d,
                                      inverted_generational_distance, normalize,
                                      _merged_plot_front)
from ssw_cg.benchmark_models import (BenchmarkCandidate, evaluate_benchmark,
                                     make_benchmark_instance)
from ssw_cg.experiment_benchmark import load_experiment_config, run_experiment


def test_hand_checked_hv_gd_igd_and_normalization():
    assert hypervolume_3d([(.2, .3, .4)], (1, 1, 1)) == pytest.approx(.336)
    assert hypervolume_3d([(.2, .5, .5), (.5, .2, .5)], (1, 1, 1)) == pytest.approx(.275)
    assert hypervolume_3d([(.2, .3, .4), (.2, .3, .4), (.5, .6, .7)],
                          (1, 1, 1)) == pytest.approx(.336)
    assert hypervolume_3d([], (1, 1, 1)) == 0
    with pytest.raises(ValueError):
        hypervolume_3d([(.2, .3, .4)], (.2, 1, 1))
    assert generational_distance([(.5, .2)], [(.2, .1)]) == pytest.approx((.3 ** 2 + .1 ** 2) ** .5)
    assert inverted_generational_distance([(.1, .1)], [(.2, .2)]) == pytest.approx(2 ** .5 * .1)
    assert generational_distance([(0., 0.), (1., 1.)], [(0., 0.)]) == pytest.approx(2 ** .5 / 2)
    assert normalize((2, 3, 4), (1, 3, 0), (3, 3, 8)) == (.5, 0, .5)
    with pytest.raises(ValueError):
        normalize((4, 3, 4), (1, 3, 0), (3, 3, 8))


def test_neutral_evaluator_capacity_and_objectives():
    instance = make_benchmark_instance(4)
    overloaded = BenchmarkCandidate((0,) * instance.decision_dimension)
    result = evaluate_benchmark(instance, overloaded)
    assert not result.feasible and result.violation_degree > 0
    assert len(result.objective_vector) == 3


def test_pareto_figure_merges_runs_per_algorithm_without_dominated_points():
    fronts = {("case", "MOSA", 7, 2): [(1.0, 2.0, 2.0)],
              ("case", "MOSA", 17, 2): [(2.0, 3.0, 3.0), (2.0, 1.0, 2.0)],
              ("case", "NSGA-II", 7, 2): [(0.0, 0.0, 0.0)]}
    assert _merged_plot_front(fronts, "case", "MOSA") == (
        (1.0, 2.0, 2.0), (2.0, 1.0, 2.0))


def test_smoke_output_reanalysis_and_saved_front_integrity(tmp_path):
    config = load_experiment_config()
    folder = run_experiment("smoke", config, root=tmp_path)
    analysis_dir = analyze(folder)
    with (folder / "run_summary.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2 and {row["algorithm"] for row in rows} == {"MOSA", "NSGA-II"}
    assert all(int(row["iteration"]) == 2 and row["status"] == "passed" for row in rows)
    nsga = next(row for row in rows if row["algorithm"] == "NSGA-II")
    assert nsga["front_source"] == "last_population_first_front"
    assert int(nsga["final_population_feasible"]) >= int(nsga["front_size"])
    assert json.loads(nsga["parameters_json"])["initial_feasible"] == int(nsga["initial_feasible"])
    with (analysis_dir / "metrics_by_run.csv").open(encoding="utf-8-sig", newline="") as stream:
        metrics = list(csv.DictReader(stream))
    assert len(metrics) == 2 and all(float(row["HV"]) > 0 for row in metrics)
    assert all("GD" in row and "IGD" in row for row in metrics)
    with (analysis_dir / "progress_metrics.csv").open(encoding="utf-8-sig", newline="") as stream:
        progress = list(csv.DictReader(stream))
    assert {int(row["iteration"]) for row in progress} == {0, 1, 2}
    first = (folder / "final_fronts.jsonl").read_text(encoding="utf-8").splitlines()
    tampered = json.loads(first[0])
    tampered["objective_vector"][0] += 1
    first[0] = json.dumps(tampered)
    (folder / "final_fronts.jsonl").write_text("\n".join(first) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="independent recheck"):
        analyze(folder)


def test_small_formal_analysis_groups_scales_and_dynamic_counts(tmp_path):
    config = deepcopy(load_experiment_config())
    config["instances"] = [spec for spec in config["instances"]
                           if spec["seed"] in (4001, 4002, 4011, 4012)]
    config["formal_search_seeds"] = [101]
    config["formal_iterations"] = 2
    folder = run_experiment("formal", config, root=tmp_path)
    analysis_dir = analyze(folder)
    with (analysis_dir / "scale_summary.csv").open(encoding="utf-8-sig", newline="") as stream:
        summary = list(csv.DictReader(stream))
    assert len(summary) == 2 * 2 * 4
    assert {row["n_instances"] for row in summary} == {"2"}
    for row in summary:
        if row["metric"] == "feasible_rate":
            assert float(row["best"]) >= float(row["worst"])
    with (analysis_dir / "statistical_tests.csv").open(encoding="utf-8-sig", newline="") as stream:
        tests = list(csv.DictReader(stream))
    assert len(tests) == 2 * 3
    assert all(0 <= float(row["wilcoxon_p"]) <= 1 for row in tests)
    report = (folder / "formal_report.md").read_text(encoding="utf-8")
    assert "4 个预先固定的中性实例" in report
    assert "每实例每算法 1 个" in report
    assert "10 次运行" not in report
    assert len(list((folder / "figures").glob("*.png"))) == 5
    with (analysis_dir / "coverage_summary.csv").open(encoding="utf-8-sig", newline="") as stream:
        coverage = list(csv.DictReader(stream))
    assert len(coverage) == 2
