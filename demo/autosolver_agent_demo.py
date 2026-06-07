from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Sequence, Tuple


ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from evaluate import evaluate_solution, parse_input  # noqa: E402


Solution = List[Tuple[str, List[str]]]
SolveFn = Callable[[str], list]


@dataclass
class Strategy:
    name: str
    description: str
    source: str
    solve: SolveFn


def load_module(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Cannot load module: %s" % path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def module_strategy(name: str, path: Path, description: str) -> Strategy:
    module = load_module(path, "demo_%s" % name)
    if not hasattr(module, "solve"):
        raise RuntimeError("%s does not expose solve(input_text)" % path)
    return Strategy(name=name, description=description, source=str(path.relative_to(ROOT)), solve=module.solve)


def deterministic_strategy(path: Path) -> Strategy:
    module = load_module(path, "demo_deterministic_base")

    def solve(input_text: str) -> list:
        problem = module.parse_input(input_text)
        state = module.solve_risk_adjusted_problem(problem)
        if not module.validate_solution(problem, state):
            ordered = sorted(problem.candidates, key=lambda c: (c.score, -len(c.tasks), -c.willingness))
            state = module.greedy_build(problem, ordered)
        return module.render_solution(problem, state)

    return Strategy(
        name="deterministic_base",
        description="Current solver deterministic full-coverage base without duplicate task offers.",
        source=str(path.relative_to(ROOT)),
        solve=solve,
    )


def available_strategies() -> List[Strategy]:
    candidates: List[Tuple[str, Path, str]] = [
        ("current_solver", ROOT / "solver.py", "Current submit solver."),
        (
            "archived_normal_v038",
            ROOT / "solvers" / "solver_v038_normal_accepted_min_overlap.py",
            "Archived normal-profile accepted-min overlap strategy.",
        ),
        (
            "archived_lowcap_v037",
            ROOT / "solvers" / "solver_v037_low_cap26.py",
            "Archived low-cap strategy used as a comparison baseline.",
        ),
        (
            "legacy_low_v019",
            ROOT / "solvers" / "solver_v019_low_mid_overlap.py",
            "Archived low-willingness overlap strategy used as a diagnostic control.",
        ),
    ]

    strategies: List[Strategy] = []
    for name, path, description in candidates:
        if path.exists():
            strategies.append(module_strategy(name, path, description))
    current = ROOT / "solver.py"
    if current.exists():
        strategies.append(deterministic_strategy(current))
    return strategies


def row_tasks(task_key: str) -> Tuple[str, ...]:
    return tuple(task.strip() for task in task_key.split(",") if task.strip())


def expected_min_task_value(offers: Sequence[Tuple[float, float]], penalty: float) -> float:
    reject = 1.0
    value = 0.0
    for unit_score, willingness in sorted(offers):
        value += reject * willingness * unit_score
        reject *= 1.0 - willingness
    return value + reject * penalty


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def accepted_min_objective(input_text: str, solution: list, penalty: float) -> float:
    rows = parse_input(input_text)
    task_ids = sorted({task for row in rows for task in row.tasks})
    task_to_idx = {task: idx for idx, task in enumerate(task_ids)}
    row_index = {(row.task_key, row.courier): row for row in rows}
    offers: List[List[Tuple[float, float]]] = [[] for _ in task_ids]

    for item in solution:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            continue
        task_key, couriers = item
        if isinstance(couriers, str):
            couriers = [couriers]
        if not isinstance(task_key, str) or not isinstance(couriers, list):
            continue
        normalized_task_key = ",".join(row_tasks(task_key))
        for courier in couriers:
            row = row_index.get((normalized_task_key, str(courier)))
            if row is None:
                continue
            unit_score = row.score / float(len(row.tasks))
            for task in row.tasks:
                idx = task_to_idx.get(task)
                if idx is not None:
                    offers[idx].append((unit_score, row.willingness))

    return sum(expected_min_task_value(group, penalty) for group in offers)


def profile_case(input_text: str) -> Dict[str, Any]:
    rows = parse_input(input_text)
    tasks = {task for row in rows for task in row.tasks}
    couriers = {row.courier for row in rows}
    willingness = [row.willingness for row in rows]
    single_willingness = [row.willingness for row in rows if len(row.tasks) == 1]
    avg_w = sum(willingness) / float(len(willingness) or 1)
    avg_single_w = sum(single_willingness) / float(len(single_willingness) or 1)
    scarcity = len(couriers) / float(len(tasks) or 1)
    if avg_single_w < 0.40 or avg_w < 0.25:
        label = "low_willingness"
    elif scarcity <= 1.25:
        label = "scarce_courier"
    elif len(tasks) < 25:
        label = "small"
    else:
        label = "normal"
    return {
        "label": label,
        "task_count": len(tasks),
        "courier_count": len(couriers),
        "candidate_rows": len(rows),
        "avg_willingness": round(avg_w, 6),
        "avg_single_willingness": round(avg_single_w, 6),
        "scarcity": round(scarcity, 6),
    }


def evaluate_strategy(strategy: Strategy, case_paths: Sequence[Path], penalty: float) -> Tuple[Dict[str, Any], Dict[str, list]]:
    case_metrics = []
    solutions: Dict[str, list] = {}
    for case_path in case_paths:
        input_text = case_path.read_text()
        started = time.perf_counter()
        solution = strategy.solve(input_text)
        elapsed = time.perf_counter() - started
        metrics = evaluate_solution(input_text, solution, elapsed)
        metrics["case"] = display_path(case_path)
        metrics["accepted_min_objective"] = round(accepted_min_objective(input_text, solution, penalty), 6)
        metrics["profile"] = profile_case(input_text)["label"]
        case_metrics.append(metrics)
        solutions[display_path(case_path)] = solution

    aggregate = aggregate_metrics(strategy, case_metrics)
    return {"aggregate": aggregate, "cases": case_metrics}, solutions


def average(values: Iterable[float]) -> float:
    values = list(values)
    return sum(values) / float(len(values) or 1)


def aggregate_metrics(strategy: Strategy, case_metrics: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    task_count = sum(item["task_count"] for item in case_metrics)
    covered = sum(item["covered_tasks"] for item in case_metrics)
    coverage_ratio = covered / float(task_count or 1)
    return {
        "strategy": strategy.name,
        "description": strategy.description,
        "source": strategy.source,
        "cases": len(case_metrics),
        "covered_tasks": covered,
        "task_count": task_count,
        "coverage_ratio": round(coverage_ratio, 6),
        "invalid_count": sum(item["invalid_count"] for item in case_metrics),
        "duplicate_courier_count": sum(item["duplicate_courier_count"] for item in case_metrics),
        "duplicate_task_count": sum(item["duplicate_task_count"] for item in case_metrics),
        "avg_penalty90_proxy": round(average(item["penalty90_proxy"] for item in case_metrics), 6),
        "avg_accepted_min_objective": round(average(item["accepted_min_objective"] for item in case_metrics), 6),
        "avg_elapsed_seconds": round(average(item["elapsed_seconds"] for item in case_metrics), 6),
    }


def ranking_key(aggregate: Dict[str, Any], objective: str) -> Tuple[Any, ...]:
    coverage_shortfall = aggregate["task_count"] - aggregate["covered_tasks"]
    common = (
        coverage_shortfall,
        aggregate["invalid_count"],
        aggregate["duplicate_courier_count"],
    )
    if objective == "accepted-min":
        return common + (
            aggregate["avg_accepted_min_objective"],
            aggregate["avg_penalty90_proxy"],
            aggregate["avg_elapsed_seconds"],
        )
    return common + (
        aggregate["avg_penalty90_proxy"],
        aggregate["avg_accepted_min_objective"],
        aggregate["avg_elapsed_seconds"],
    )


def run_agent(strategies: Sequence[Strategy], case_paths: Sequence[Path], objective: str, penalty: float):
    trace = []
    best = None
    best_solutions: Dict[str, list] = {}

    for round_idx, strategy in enumerate(strategies, start=1):
        result, solutions = evaluate_strategy(strategy, case_paths, penalty)
        key = ranking_key(result["aggregate"], objective)
        incumbent_key = ranking_key(best["aggregate"], objective) if best is not None else None
        if incumbent_key is None or key < incumbent_key:
            decision = "kept"
            reason = "first complete evaluation" if incumbent_key is None else "ranking key improved"
            best = result
            best_solutions = solutions
        else:
            decision = "discarded"
            reason = "ranking key did not improve incumbent"
        trace.append(
            {
                "round": round_idx,
                "strategy": strategy.name,
                "decision": decision,
                "reason": reason,
                "ranking_key": list(key),
                "aggregate": result["aggregate"],
            }
        )

    return best, best_solutions, trace


def resolve_cases(raw_cases: Sequence[str]) -> List[Path]:
    paths = []
    for raw in raw_cases:
        path = Path(raw)
        if not path.is_absolute():
            path = ROOT / path
        if not path.exists():
            raise FileNotFoundError(path)
        paths.append(path)
    return paths


def write_json(path_text: str, payload: Any) -> None:
    path = Path(path_text)
    if not path.is_absolute():
        path = ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Local AutoSolver Agent demo.")
    parser.add_argument("--cases", nargs="+", default=["data/large_seed301.txt"], help="Case files to evaluate.")
    parser.add_argument("--objective", choices=["accepted-min", "conservative"], default="accepted-min")
    parser.add_argument("--penalty", type=float, default=90.0, help="Penalty used by accepted-min diagnostics.")
    parser.add_argument("--strategies", nargs="*", default=None, help="Optional subset of strategy names.")
    parser.add_argument("--list-strategies", action="store_true", help="Print registered strategies and exit.")
    parser.add_argument("--trace-out", default=None, help="Optional JSON path for the full trace.")
    parser.add_argument("--solution-out", default=None, help="Optional JSON path for best solutions by case.")
    args = parser.parse_args(argv)

    strategies = available_strategies()
    if args.strategies:
        wanted = set(args.strategies)
        strategies = [strategy for strategy in strategies if strategy.name in wanted]
    if args.list_strategies:
        print(
            json.dumps(
                [{"name": item.name, "source": item.source, "description": item.description} for item in strategies],
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            )
        )
        return 0
    if not strategies:
        raise RuntimeError("No strategies registered")

    case_paths = resolve_cases(args.cases)
    profiles = {display_path(path): profile_case(path.read_text()) for path in case_paths}
    best, best_solutions, trace = run_agent(strategies, case_paths, args.objective, args.penalty)
    payload = {
        "objective": args.objective,
        "penalty": args.penalty,
        "cases": [display_path(path) for path in case_paths],
        "profiles": profiles,
        "best_strategy": best["aggregate"]["strategy"] if best is not None else None,
        "best": best,
        "trace": trace,
    }

    if args.trace_out:
        write_json(args.trace_out, payload)
    if args.solution_out:
        write_json(args.solution_out, best_solutions)

    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
