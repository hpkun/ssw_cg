"""无参中文菜单；核心功能均可直接从 Python 函数调用。"""
from __future__ import annotations

import os
import subprocess
import sys

from .config import ROOT, load_config
from .export import OUTPUT_ROOT, generate_batch, validate_existing
from .nsga2 import NSGA2Config
from .nsga2_experiment import run_saved_instance


def _open_latest() -> None:
    latest = OUTPUT_ROOT / "latest.txt"
    if not latest.exists():
        print("尚无最近批次。请先生成实例。")
        return
    relative = latest.read_text(encoding="utf-8").strip()
    folder = (OUTPUT_ROOT / relative).resolve()
    if not folder.is_relative_to(OUTPUT_ROOT.resolve()) or not folder.is_dir():
        print("最近批次路径无效，请重新生成实例。")
        return
    os.startfile(folder)
    print(f"已打开：{folder}")


def main_menu() -> int:
    try:
        config = load_config()
    except Exception as error:
        print(f"默认配置错误：{error}")
        return 1
    while True:
        print("\n欢迎使用：合成实验环境管理工具")
        print("====================================")
        print("1. 快速生成一组基础实例（推荐第一次使用）")
        print("2. 按默认设置生成10组实例")
        print("3. 校验现有实例")
        print("4. 打开最近一次结果位置")
        print("5. 运行程序自检")
        print("6. 对一份已保存实例运行 NSGA-II 环境诊断")
        print("0. 退出")
        try:
            choice = input("请选择 [0-6]：").strip()
        except EOFError:
            return 0
        if choice == "0":
            return 0
        try:
            if choice in ("1", "2"):
                result = generate_batch(config, quick=choice == "1")
                print(f"生成完成：{result.generated}/{result.generated}；"
                      f"检查通过：{result.validated}/{result.generated}；"
                      f"复用已有实例：{result.reused}")
                print(f"结果位置：{result.directory}\n下一步按 4 打开结果。")
            elif choice == "3":
                checked, passed, errors = validate_existing(config)
                print(f"检查通过：{passed}/{checked}")
                for error in errors:
                    print(f"失败：{error}")
            elif choice == "4":
                _open_latest()
            elif choice == "5":
                result = subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT, check=False)
                print("程序自检通过。" if result.returncode == 0 else
                      f"程序自检失败，退出码 {result.returncode}。")
            elif choice == "6":
                seed = int(input("请输入已保存实例的环境种子（1001—1010）：").strip())
                matches = sorted((OUTPUT_ROOT / "instances").glob(f"base_seed_{seed:04d}_*/instance.json"))
                if len(matches) != 1:
                    raise ValueError("该环境种子的已保存实例不存在或不唯一")
                location = run_saved_instance(matches[0].parent, NSGA2Config(), 7)
                print(f"诊断完成：{location}")
            else:
                print("请输入 0—6。")
        except Exception as error:
            print(f"操作失败：{error}")


def main() -> int:
    return main_menu()
