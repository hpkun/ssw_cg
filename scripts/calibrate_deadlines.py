"""Recreate the scenario deadline assumptions from full static candidate times."""
import json
from dataclasses import replace
from pathlib import Path

from ssw_cg.candidates import generate_candidates
from ssw_cg.environment import load_environment
from ssw_cg.events import apply_event


ROOT = Path(__file__).resolve().parents[1]
source = ROOT / "data/air_defense_32.json"
config = json.loads((ROOT / "configs/time_model.json").read_text(encoding="utf-8"))
case = load_environment(source)
unlimited = replace(case, tasks=tuple(replace(t, deadline_s=float("inf")) for t in case.tasks))
catalogue = generate_candidates(unlimited, apply_event(unlimited))
raw = json.loads(source.read_text(encoding="utf-8"))
for task in case.tasks:
    choices = catalogue[task.task_id]
    times = sorted(c.time_s for c in choices)
    p = config["deadline_quantile_by_threat"][str(task.threat)]
    threshold = times[round((len(times) - 1) * p)]
    initial = next(c.time_s for c in choices if c.path.resources == task.initial_path)
    deadline = round(max(threshold, initial) + config["deadline_margin_s"], 3)
    row = next(row for row in raw["tasks"] if row["id"] == task.task_id)
    row["deadline_s"] = deadline
    row["parameter_sources"]["deadline_s"]["source_reference"] = "第二轮时间模型：初始路径与威胁分位数，configs/time_model.json"
raw["assumption_sources"]["link_cost_fixed"] = {
    "source_type": "scenario_assumption", "source_reference": "第二轮距离相关通信成本模型", "unit": "relative_cost"}
raw["assumption_sources"]["link_cost_log_coefficient"] = {
    "source_type": "scenario_assumption", "source_reference": "第二轮距离相关通信成本模型", "unit": "relative_cost"}
source.write_text(json.dumps(raw, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
