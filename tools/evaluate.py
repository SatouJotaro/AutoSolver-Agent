from __future__ import annotations

import importlib.util
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple


@dataclass(frozen=True)
class Row:
    task_key: str
    tasks: Tuple[str, ...]
    courier: str
    score: float
    willingness: float


def parse_input(input_text: str) -> List[Row]:
    lines = input_text.strip().splitlines()
    if not lines:
        return []
    start = 1 if lines[0].startswith("task_id_list") else 0
    rows = []
    for line in lines[start:]:
        parts = line.strip().split("\t")
        if len(parts) < 4:
            continue
        task_key, courier, score_text, willingness_text = parts[:4]
        try:
            score = float(score_text)
            willingness = float(willingness_text)
        except ValueError:
            continue
        tasks = tuple(t.strip() for t in task_key.split(",") if t.strip())
        if tasks and courier.strip():
            rows.append((Row(",".join(tasks), tasks, courier.strip(), score, willingness)))
    return rows


def index_rows(rows: Iterable[Row]) -> Dict[Tuple[str, str], Row]:
    return {(row.task_key, row.courier): row for row in rows}


def evaluate_solution(input_text: str, solution: list, elapsed: float = 0.0) -> dict:
    rows = parse_input(input_text)
    row_index = index_rows(rows)
    all_tasks = {task for row in rows for task in row.tasks}
    all_couriers = {row.courier for row in rows}

    used_tasks = set()
    used_couriers = set()
    reject_prob = {}
    total_score = 0.0
    total_willingness = 0.0
    invalid = []
    duplicate_tasks = []
    duplicate_couriers = []

    for item in solution:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            invalid.append({"item": repr(item), "reason": "expected pair"})
            continue
        task_key, couriers = item
        if isinstance(couriers, str):
            couriers = [couriers]
        if not isinstance(task_key, str) or not isinstance(couriers, list):
            invalid.append({"item": repr(item), "reason": "bad types"})
            continue
        tasks = tuple(t.strip() for t in task_key.split(",") if t.strip())
        for courier in couriers:
            key = (",".join(tasks), str(courier))
            row = row_index.get(key)
            if row is None:
                invalid.append({"task_key": task_key, "courier": courier, "reason": "candidate not found"})
                continue
            repeated_tasks = [task for task in row.tasks if task in used_tasks]
            if repeated_tasks:
                duplicate_tasks.extend(repeated_tasks)
            if row.courier in used_couriers:
                duplicate_couriers.append(row.courier)
            used_tasks.update(row.tasks)
            used_couriers.add(row.courier)
            total_score += row.score
            total_willingness += row.willingness
            for task in row.tasks:
                reject_prob[task] = reject_prob.get(task, 1.0) * (1.0 - row.willingness)

    assigned_count = len(solution)
    avg_willingness = total_willingness / assigned_count if assigned_count else 0.0
    expected_unaccepted = sum(reject_prob.get(task, 1.0) for task in all_tasks)
    return {
        "rows": len(rows),
        "task_count": len(all_tasks),
        "courier_count": len(all_couriers),
        "assigned_groups": assigned_count,
        "covered_tasks": len(used_tasks),
        "coverage_ratio": len(used_tasks) / len(all_tasks) if all_tasks else 0.0,
        "total_score": round(total_score, 6),
        "avg_score_per_task": round(total_score / len(used_tasks), 6) if used_tasks else 0.0,
        "avg_willingness_per_group": round(avg_willingness, 6),
        "expected_unaccepted_proxy": round(expected_unaccepted, 6),
        "penalty90_proxy": round(total_score + 90.0 * expected_unaccepted, 6),
        "invalid_count": len(invalid),
        "duplicate_task_count": len(duplicate_tasks),
        "duplicate_courier_count": len(duplicate_couriers),
        "elapsed_seconds": round(elapsed, 6),
        "invalid_examples": invalid[:5],
    }


def load_solver(path: Path):
    spec = importlib.util.spec_from_file_location("candidate_solver", path)
    if spec is not None and spec.loader is not None:
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
    else:
        module_name = "candidate_solver"
        module = type(sys)(module_name)
        sys.modules[module_name] = module
        source = path.read_text()
        exec(compile(source, str(path), "exec"), module.__dict__)
    if not hasattr(module, "solve"):
        raise RuntimeError(f"{path} does not define solve(input_text)")
    return module.solve


def run_solver(solver_path: Path, case_path: Path) -> dict:
    input_text = case_path.read_text()
    solve = load_solver(solver_path)
    started = time.perf_counter()
    solution = solve(input_text)
    elapsed = time.perf_counter() - started
    metrics = evaluate_solution(input_text, solution, elapsed)
    metrics["solver"] = str(solver_path)
    metrics["case"] = str(case_path)
    return metrics


def main(argv: List[str]) -> int:
    if len(argv) != 3:
        print("Usage: python3 tools/evaluate.py solver.py data/large_seed301.txt", file=sys.stderr)
        return 2
    metrics = run_solver(Path(argv[1]), Path(argv[2]))
    print(json.dumps(metrics, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
