"""Independent V2 environment entry point; existing V1 menu remains unchanged."""
from __future__ import annotations

import argparse
from pathlib import Path

from .config_v2 import DEFAULT_CONFIG_V2, load_config_v2
from .export_v2 import OUTPUT_ROOT, generate_batch_v2, validate_existing_v2


def main() -> int:
    parser = argparse.ArgumentParser(description="V2 四矩阵合成环境生成与复核")
    parser.add_argument("action", choices=("quick", "batch", "validate"),
                        help="quick 生成首个种子；batch 生成十份；validate 复核已有 V2 实例")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_V2)
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()
    config = load_config_v2(args.config)
    if args.action == "validate":
        checked, passed, errors = validate_existing_v2(config, args.output_root)
        print(f"V2 实例复核：{passed}/{checked} 通过")
        for error in errors:
            print(f"失败：{error}")
        return 0 if passed == checked and checked > 0 else 1
    result = generate_batch_v2(config, quick=args.action == "quick", root=args.output_root)
    print(f"V2 生成与复核：{result.validated}/{result.generated}；复用 {result.reused}；"
          f"批次目录：{result.directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
