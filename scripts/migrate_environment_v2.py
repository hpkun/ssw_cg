"""Apply the documented environment schema revision once; keep coordinates and capacities."""
import json
from pathlib import Path

source = Path(__file__).resolve().parents[1] / "data/air_defense_32.json"
data = json.loads(source.read_text(encoding="utf-8"))
data["environment_id"] = "air_defense_32_v2"
data.pop("command_permissions", None)
for relation in ("TS", "IT"):
    data["relation_rules"].pop(relation, None)
for node in data["nodes"]:
    node.pop("capability", None)
    if "processing_time_s" in node:
        node["response_time_s"] = node.pop("processing_time_s")
    sources = node.get("parameter_sources", {})
    sources.pop("capability", None)
    if "processing_time_s" in sources:
        sources["response_time_s"] = sources.pop("processing_time_s")
        sources["response_time_s"]["source_reference"] += "；作为作战响应时间代理"
for task in data["tasks"]:
    task.pop("min_capability", None)
    task.get("parameter_sources", {}).pop("min_capability", None)
data.get("parameter_sources", {}).pop("capabilities", None)
source.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
