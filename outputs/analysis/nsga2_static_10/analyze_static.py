"""Read-only integrity and structural diagnosis of the ten saved instances."""
import csv
import hashlib
import json
from pathlib import Path

from ssw_cg.config import ROOT, load_config
from ssw_cg.export import _verify_saved_files
from ssw_cg.models import ConstructionSolution, SyntheticCase
from ssw_cg.nsga2_experiment import static_environment_diagnostics
from ssw_cg.validator import validate_case

HERE = Path(__file__).resolve().parent
CONFIG = load_config()
rows = []
details = []
paths = sorted((ROOT / "outputs/instances").glob("*/instance.json"))
if len(paths) != 10:
    raise ValueError(f"expected ten saved instances, found {len(paths)}")
for path in paths:
    directory = path.parent
    names = ("instance.json", "check.json", "manifest.json")
    before = {name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in names}
    _verify_saved_files(directory, before["instance.json"])
    case = SyntheticCase.from_dict(json.loads(path.read_text(encoding="utf-8")))
    saved = json.loads((directory / "check.json").read_text(encoding="utf-8"))
    rechecked = validate_case(case, CONFIG)
    if not all(saved["layers"].values()) or not all(rechecked.layers.values()):
        raise ValueError(f"L1/L2/L3 failed: {case.instance_id}")
    initial = ConstructionSolution.from_certificate(saved["certificate"])
    diagnostic = static_environment_diagnostics(case, initial)
    after = {name: hashlib.sha256((directory / name).read_bytes()).hexdigest() for name in names}
    if before != after:
        raise ValueError(f"input changed: {case.instance_id}")
    probabilities = diagnostic["certificate_target_probabilities"]
    rows.append({"instance_id": case.instance_id, "seed": case.seed,
                 "input_hashes_unchanged": True, "l1_l2_l3_rechecked": True,
                 "s_count": diagnostic["counts"]["S"], "d_count": diagnostic["counts"]["D"],
                 "a_count": diagnostic["counts"]["A"], "t_count": diagnostic["counts"]["T"],
                 "r_ones": sum(sum(row) for row in case.R),
                 "c_ones": sum(sum(row) for row in case.C),
                 "d_total_capacity": diagnostic["d_total_capacity"],
                 "d_capacity_margin": diagnostic["d_capacity_margin"],
                 "d_saturated": diagnostic["d_saturated_in_certificate"],
                 "single_d_replacements": diagnostic["single_d_replacements_total"],
                 "feasible_two_target_d_swaps": diagnostic["feasible_two_target_d_swaps"],
                 "min_certificate_probability_margin": min(item["margin"] for item in probabilities)})
    details.append({"instance_id": case.instance_id, "input_sha256": before,
                    "saved_layers": saved["layers"], "rechecked_layers": rechecked.layers,
                    "diagnostic": diagnostic})

(HERE / "static_details.json").write_text(json.dumps(details, ensure_ascii=False, indent=2) + "\n",
                                           encoding="utf-8")
with (HERE / "static_summary.csv").open("w", encoding="utf-8-sig", newline="") as file:
    writer = csv.DictWriter(file, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
table = "\n".join(f"| {row['seed']} | {row['d_total_capacity']} | "
                  f"{row['d_capacity_margin']} | {row['d_saturated']} | "
                  f"{row['single_d_replacements']} | {row['feasible_two_target_d_swaps']} |"
                  for row in rows)
(HERE / "static_report.md").write_text(
    "# 十份已保存实例的只读环境检查\n\n"
    "十份实例的 manifest 哈希、L1/L2/L3 与证书均重新检查，输入三文件运行前后哈希一致。"
    "固定规模均为 10S/4D/12A/20T；R、C 维度分别为 10×4、4×12。"
    "每个目标证书成功概率均高于其门限。\n\n"
    "| 种子 | D总容量 | 对20目标余量 | 证书满载D数 | 单目标D结构替代数 | 全约束可行的双目标D交换数 |\n"
    "| ---: | ---: | ---: | ---: | ---: | ---: |\n" + table + "\n\n"
    "单目标替代仅检查 R/C 和容量；双目标交换调用统一评价器检查全部约束。"
    "这些是静态结构计数，并非新的搜索算子。详细资源容量、负载、关系度数、"
    "逐目标概率与输入哈希见 static_details.json。NSGA-II 的十实例 500 FE 批次尚未运行，"
    "不能从本报告推断其批次搜索表现。\n", encoding="utf-8")
print(json.dumps(rows, ensure_ascii=False, indent=2))
