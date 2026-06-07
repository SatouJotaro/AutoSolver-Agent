from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from evaluate import run_solver


def main() -> int:
    parser = argparse.ArgumentParser(description="Run one solver against one case and record metrics.")
    parser.add_argument("--solver", default="solver.py", help="Path to solver file.")
    parser.add_argument("--case", default="data/large_seed301.txt", help="Path to case file.")
    parser.add_argument("--log-dir", default="experiments", help="Directory for jsonl experiment logs.")
    parser.add_argument("--no-log", action="store_true", help="Print only; do not append experiment log.")
    args = parser.parse_args()

    metrics = run_solver(Path(args.solver), Path(args.case))
    print(json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True))

    if not args.no_log:
        log_dir = Path(args.log_dir)
        log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d")
        log_path = log_dir / f"{stamp}_runs.jsonl"
        with log_path.open("a") as handle:
            handle.write(json.dumps(metrics, ensure_ascii=False, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

