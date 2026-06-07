from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

from evaluate import evaluate_solution, parse_input


def load_solver(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def quantiles(values):
    if not values:
        return {}
    values = sorted(values)
    n = len(values)

    def q(p):
        return values[min(n - 1, max(0, int(round((n - 1) * p))))]

    return {
        "min": round(values[0], 6),
        "p10": round(q(0.10), 6),
        "p25": round(q(0.25), 6),
        "p50": round(q(0.50), 6),
        "p75": round(q(0.75), 6),
        "p90": round(q(0.90), 6),
        "max": round(values[-1], 6),
    }


def analyze(input_text: str, solution: list):
    rows = parse_input(input_text)
    row_index = {(row.task_key, row.courier): row for row in rows}
    all_tasks = sorted({task for row in rows for task in row.tasks})
    all_couriers = sorted({row.courier for row in rows})

    selected = []
    task_reject = {task: 1.0 for task in all_tasks}
    for task_key, couriers in solution:
        if isinstance(couriers, str):
            couriers = [couriers]
        for courier in couriers:
            row = row_index.get((task_key, str(courier)))
            if row is None:
                continue
            selected.append(row)
            for task in row.tasks:
                task_reject[task] *= 1.0 - row.willingness

    singles = [row for row in selected if len(row.tasks) == 1]
    bundles = [row for row in selected if len(row.tasks) == 2]
    metrics = evaluate_solution(input_text, solution, 0.0)
    metrics.update(
        {
            "selected_singles": len(singles),
            "selected_bundles": len(bundles),
            "used_courier_ratio": round(len({row.courier for row in selected}) / float(len(all_couriers) or 1), 6),
            "selected_willingness_quantiles": quantiles([row.willingness for row in selected]),
            "selected_score_quantiles": quantiles([row.score for row in selected]),
            "task_reject_quantiles": quantiles(list(task_reject.values())),
        }
    )
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Analyze structural metrics of a solver output.")
    parser.add_argument("--solver", default="solver.py")
    parser.add_argument("--case", default="data/large_seed301.txt")
    args = parser.parse_args()

    input_text = Path(args.case).read_text()
    module = load_solver(Path(args.solver))
    solution = module.solve(input_text)
    print(json.dumps(analyze(input_text, solution), ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

