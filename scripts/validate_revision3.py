"""Run the bounded third-revision end-to-end validation suite."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from ssw_cg.experiments import run_experiment, run_suite
from ssw_cg.verification import verify_export


def load(name: str) -> dict:
    return json.loads((Path("configs/experiments") / f"{name}.json").read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("outputs/revision3_trial400"))
    parser.add_argument("--fes", type=int, default=400)
    parser.add_argument("--seeds", type=int, default=3)
    args = parser.parse_args()
    if args.fes < 40 or args.seeds < 1 or args.seeds > 5:
        raise ValueError("invalid validation scale")
    root = args.output
    reference_seeds = list(range(2001, 2001 + args.seeds))
    formal_seeds = list(range(1001, 1001 + args.seeds))
    base = {"population_size": 40, "max_fes": args.fes}
    scenarios = [f"E{i}" for i in range(7)]
    variants = ["equal", "threat", "link_low", "link_high", "activation_low", "activation_high"]
    run_suite({**load("reference"), **base, "seeds": reference_seeds}, root / "reference")
    comparison = {**load("scenario_comparison"), **base, "seeds": formal_seeds}
    comparison["reference_fronts"] = {name: str(root / "reference" / name / "reference_front.csv")
                                      for name in scenarios}
    run_suite(comparison, root / "comparison")
    ablation = {**load("ablation"), **base, "seeds": formal_seeds,
                "reference_front": str(root / "reference/E6/reference_front.csv")}
    run_experiment(ablation, root / "ablation")
    run_suite({**load("reference_sensitivity"), **base, "seeds": reference_seeds},
              root / "reference_sensitivity")
    sensitivity = {**load("sensitivity"), **base, "seeds": formal_seeds}
    sensitivity["reference_fronts"] = {name: str(root / "reference_sensitivity" / name / "reference_front.csv")
                                       for name in variants}
    run_suite(sensitivity, root / "sensitivity")
    targets = ([root / "reference" / name for name in scenarios] +
               [root / "comparison" / name for name in scenarios] +
               [root / "ablation"] +
               [root / "reference_sensitivity" / name for name in variants] +
               [root / "sensitivity" / name for name in variants])
    report = {str(path): verify_export(path) for path in targets}
    (root / "validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({path: {"checked": value["checked"], "valid": value["valid"]}
                      for path, value in report.items()}, indent=2))
    return 0 if all(value["valid"] for value in report.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
