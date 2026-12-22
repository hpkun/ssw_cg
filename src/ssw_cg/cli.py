import argparse
import json
from pathlib import Path

from .experiments import run_experiment


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(json.dumps(run_experiment(json.loads(args.config.read_text(encoding="utf-8")), args.output), indent=2))


if __name__ == "__main__":
    main()
