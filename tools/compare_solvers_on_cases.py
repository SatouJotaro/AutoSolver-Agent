from __future__ import annotations

import argparse
import glob
import importlib.util
import json
from pathlib import Path

from evaluate import evaluate_solution


def load_solver(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def metrics(module, input_text: str):
    return evaluate_solution(input_text, module.solve(input_text), 0.0)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare two solvers on a glob of TSV cases.")
    parser.add_argument("--baseline", default="solvers/solver_v070_restore_v064_platform_floor.py")
    parser.add_argument("--candidate", default="solver.py")
    parser.add_argument("--cases", default="synthetic_small/*.txt")
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()

    baseline = load_solver(Path(args.baseline))
    candidate = load_solver(Path(args.candidate))
    rows = []
    for case in sorted(glob.glob(args.cases)):
        input_text = Path(case).read_text()
        base = metrics(baseline, input_text)
        cand = metrics(candidate, input_text)
        rows.append(
            {
                "case": case,
                "delta_proxy": round(cand["penalty90_proxy"] - base["penalty90_proxy"], 6),
                "delta_score": round(cand["total_score"] - base["total_score"], 6),
                "delta_expected_unaccepted": round(
                    cand["expected_unaccepted_proxy"] - base["expected_unaccepted_proxy"], 6
                ),
                "base": {
                    "covered": base["covered_tasks"],
                    "groups": base["assigned_groups"],
                    "proxy": base["penalty90_proxy"],
                    "score": base["total_score"],
                    "duplicates": base["duplicate_task_count"],
                },
                "candidate": {
                    "covered": cand["covered_tasks"],
                    "groups": cand["assigned_groups"],
                    "proxy": cand["penalty90_proxy"],
                    "score": cand["total_score"],
                    "duplicates": cand["duplicate_task_count"],
                },
            }
        )

    improved = [row for row in rows if row["delta_proxy"] < -1e-9]
    regressed = [row for row in rows if row["delta_proxy"] > 1e-9]
    improved.sort(key=lambda row: row["delta_proxy"])
    regressed.sort(key=lambda row: row["delta_proxy"], reverse=True)
    summary = {
        "cases": len(rows),
        "improved_count": len(improved),
        "regressed_count": len(regressed),
        "total_delta_proxy": round(sum(row["delta_proxy"] for row in rows), 6),
        "best_improvements": improved[: args.limit],
        "worst_regressions": regressed[: args.limit],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
