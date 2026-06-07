from __future__ import annotations

import argparse
import importlib.util
import json
from collections import Counter, defaultdict
from pathlib import Path

from evaluate import evaluate_solution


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

    def q(pos: float):
        return values[min(n - 1, max(0, int(round((n - 1) * pos))))]

    return {
        "min": round(values[0], 6),
        "p10": round(q(0.10), 6),
        "p25": round(q(0.25), 6),
        "p50": round(q(0.50), 6),
        "p75": round(q(0.75), 6),
        "p90": round(q(0.90), 6),
        "max": round(values[-1], 6),
    }


def selected_rows(module, problem, solution):
    row_by_key = {}
    for cand in problem.candidates:
        row_by_key[(cand.task_key, cand.courier)] = cand
    selected = []
    for task_key, couriers in solution:
        if isinstance(couriers, str):
            couriers = [couriers]
        for courier in couriers:
            cand = row_by_key.get((task_key, str(courier)))
            if cand is not None:
                selected.append(cand)
    return selected


def candidate_cost(cand, penalty: float):
    return cand.score + penalty * len(cand.tasks) * (1.0 - cand.willingness)


def task_names(problem):
    names = [None] * len(problem.task_to_bit)
    for task, idx in problem.task_to_bit.items():
        names[idx] = task
    return names


def audit(problem, module, solution, penalty: float, top_tasks: int):
    selected = selected_rows(module, problem, solution)
    selected_ids = set(cand.idx for cand in selected)
    metrics = evaluate_solution("", [], 0.0) if False else {}

    by_size = defaultdict(list)
    by_task = defaultdict(list)
    by_courier = defaultdict(list)
    for cand in problem.candidates:
        by_size[len(cand.tasks)].append(cand)
        by_courier[cand.courier_idx].append(cand)
        for task_index in module.bit_indices(cand.task_mask):
            by_task[task_index].append(cand)

    size_summary = {}
    for size, group in sorted(by_size.items()):
        size_summary[str(size)] = {
            "count": len(group),
            "score": quantiles([cand.score for cand in group]),
            "willingness": quantiles([cand.willingness for cand in group]),
            "risk_cost": quantiles([candidate_cost(cand, penalty) for cand in group]),
        }

    names = task_names(problem)
    task_summaries = []
    selected_by_task = defaultdict(list)
    for cand in selected:
        for task_index in module.bit_indices(cand.task_mask):
            selected_by_task[task_index].append(cand)

    for task_index, group in by_task.items():
        singles = [cand for cand in group if len(cand.tasks) == 1]
        bundles = [cand for cand in group if len(cand.tasks) > 1]
        best_single = min(singles, key=lambda c: candidate_cost(c, penalty), default=None)
        best_any = min(group, key=lambda c: candidate_cost(c, penalty) / len(c.tasks), default=None)
        chosen = selected_by_task.get(task_index, [])
        chosen_cost = sum(candidate_cost(cand, penalty) / len(cand.tasks) for cand in chosen)
        best_single_cost = candidate_cost(best_single, penalty) if best_single is not None else None
        best_any_unit = candidate_cost(best_any, penalty) / len(best_any.tasks) if best_any is not None else None
        task_summaries.append(
            {
                "task": names[task_index],
                "candidate_count": len(group),
                "single_count": len(singles),
                "bundle_count": len(bundles),
                "selected_count": len(chosen),
                "selected_unit_risk_cost": round(chosen_cost, 6),
                "best_single_risk_cost": round(best_single_cost, 6) if best_single_cost is not None else None,
                "best_any_unit_risk_cost": round(best_any_unit, 6) if best_any_unit is not None else None,
                "selected": [
                    {
                        "idx": cand.idx,
                        "task_key": cand.task_key,
                        "courier": cand.courier,
                        "score": round(cand.score, 6),
                        "willingness": round(cand.willingness, 6),
                    }
                    for cand in chosen[:4]
                ],
            }
        )

    task_summaries.sort(
        key=lambda item: (
            item["selected_count"],
            item["selected_unit_risk_cost"] - (item["best_any_unit_risk_cost"] or item["selected_unit_risk_cost"]),
        ),
        reverse=True,
    )

    chosen_couriers = set(cand.courier_idx for cand in selected)
    selected_size_counts = Counter(len(cand.tasks) for cand in selected)
    return {
        "rows": len(problem.candidates),
        "task_count": len(problem.task_to_bit),
        "courier_count": len(problem.couriers),
        "selected_count": len(selected),
        "selected_size_counts": dict(sorted((str(k), v) for k, v in selected_size_counts.items())),
        "candidate_size_summary": size_summary,
        "selected_score": quantiles([cand.score for cand in selected]),
        "selected_willingness": quantiles([cand.willingness for cand in selected]),
        "selected_risk_cost": quantiles([candidate_cost(cand, penalty) for cand in selected]),
        "used_courier_ratio": round(len(chosen_couriers) / float(len(problem.couriers) or 1), 6),
        "courier_candidate_count": quantiles([len(group) for group in by_courier.values()]),
        "selected_candidate_ids_sample": sorted(selected_ids)[:20],
        "task_pressure_top": task_summaries[:top_tasks],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Audit candidate structure and selected-solution pressure points.")
    parser.add_argument("--solver", default="solver.py")
    parser.add_argument("--case", default="data/large_seed301.txt")
    parser.add_argument("--penalty", type=float, default=90.0)
    parser.add_argument("--top-tasks", type=int, default=12)
    args = parser.parse_args()

    module = load_solver(Path(args.solver))
    input_text = Path(args.case).read_text()
    problem = module.parse_input(input_text)
    solution = module.solve(input_text)
    result = audit(problem, module, solution, args.penalty, args.top_tasks)
    result["solution_metrics"] = evaluate_solution(input_text, solution, 0.0)
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
