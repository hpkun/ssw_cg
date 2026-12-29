"""Interactive menu for the V2 environment only."""
from __future__ import annotations

import os

from .config_v2 import load_config_v2
from .export_v2 import OUTPUT_ROOT, generate_batch_v2, validate_existing_v2


def _open_latest() -> None:
    latest = OUTPUT_ROOT / "latest_v2.txt"
    if not latest.is_file():
        print("尚无最近的 V2 批次。请先生成实例。")
        return
    relative = latest.read_text(encoding="utf-8").strip()
    folder = (OUTPUT_ROOT / relative).resolve()
    if not folder.is_relative_to(OUTPUT_ROOT.resolve()) or not folder.is_dir():
        print("最近 V2 批次路径无效。")
        return
    os.startfile(folder)
    print(f"已打开：{folder}")


def main() -> int:
    try:
        config = load_config_v2()
    except Exception as error:
        print(f"V2 默认配置错误：{error}")
        return 1
    while True:
        print("\nV2 四层任务环境")
        print("1. 快速生成一份 V2 实例")
        print("2. 生成默认十份 V2 实例")
        print("3. 复核现有 V2 实例")
        print("4. 打开最近一次 V2 批次")
        print("0. 退出")
        try:
            choice = input("请选择 [0-4]：").strip()
        except EOFError:
            return 0
        if choice == "0":
            return 0
        try:
            if choice in ("1", "2"):
                result = generate_batch_v2(config, quick=choice == "1")
                print(f"V2 生成与复核：{result.validated}/{result.generated}；"
                      f"复用已有实例：{result.reused}；结果：{result.directory}")
            elif choice == "3":
                checked, passed, errors = validate_existing_v2(config)
                print(f"V2 实例复核：{passed}/{checked} 通过")
                for error in errors:
                    print(f"失败：{error}")
            elif choice == "4":
                _open_latest()
            else:
                print("请输入 0—4。")
        except Exception as error:
            print(f"操作失败：{error}")
