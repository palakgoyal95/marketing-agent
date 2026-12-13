from __future__ import annotations

import argparse
import json
from pathlib import Path

from orchestrate_agent import run_full


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the deterministic December Orchestrate campaign planner.")
    parser.add_argument("--requests", type=Path, default=Path("dataset/marketing_requests.csv"))
    parser.add_argument("--output", type=Path, default=Path("output.csv"))
    args = parser.parse_args()
    print(json.dumps(run_full(args.requests, args.output), indent=2))


if __name__ == "__main__":
    main()
