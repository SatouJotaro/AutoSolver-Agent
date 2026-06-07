from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path

from evaluate import evaluate_solution


def load_solver_module(path: Path):
    spec = importlib.util.spec_from_file_location("solver_under_test", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def objective_cost(cand, kind: str, penalty: float) -> float:
    w = max(0.01, min(0.9999, cand.willingness))
    if kind == "linear":
        risk = 1.0 - w
    elif kind == "log":
        risk = -math.log(w)
    elif kind == "square":
        risk = (1.0 - w) * (1.0 - w)
    elif kind == "odds":
        risk = (1.0 - w) / w
    else:
        raise ValueError(f"unknown objective kind: {kind}")
    return cand.score + penalty * len(cand.tasks) * risk


def build_solution(module, problem, kind: str, penalty: float):
    candidates = problem.candidates
    best = None
    key_fns = [
        lambda c: (objective_cost(c, kind, penalty) / len(c.tasks), objective_cost(c, kind, penalty), c.score),
        lambda c: (objective_cost(c, kind, penalty), -len(c.tasks), c.score),
        lambda c: (-len(c.tasks), objective_cost(c, kind, penalty) / len(c.tasks), c.score),
        lambda c: (len(c.tasks), objective_cost(c, kind, penalty), c.score),
    ]
    for key_fn in key_fns:
        state = module.greedy_build(problem, sorted(candidates, key=key_fn))
        state = complete_with_objective_singles(module, problem, state, kind, penalty)
        if is_better_objective(module, problem, state, best, kind, penalty):
            best = state
    return best


def complete_with_objective_singles(module, problem, state, kind: str, penalty: float):
    singles = {}
    for cand in problem.candidates:
        if len(cand.tasks) == 1:
            singles.setdefault(cand.task_mask, []).append(cand)
    for group in singles.values():
        group.sort(key=lambda c: (objective_cost(c, kind, penalty), c.score))

    missing = problem.full_task_mask & ~state.task_mask
    bit = 1
    while missing:
        if missing & bit:
            for cand in singles.get(bit, []):
                courier_bit = 1 << cand.courier_idx
                if state.courier_mask & courier_bit:
                    continue
                state.chosen.append(cand.idx)
                state.task_mask |= cand.task_mask
                state.courier_mask |= courier_bit
                state.total_score += cand.score
                break
        missing &= ~bit
        bit <<= 1
    return state


def state_objective(module, problem, state, kind: str, penalty: float):
    return sum(objective_cost(problem.candidates[idx], kind, penalty) for idx in state.chosen)


def is_better_objective(module, problem, candidate, incumbent, kind: str, penalty: float):
    if incumbent is None:
        return True
    cc = module.covered_count(candidate)
    ic = module.covered_count(incumbent)
    if cc != ic:
        return cc > ic
    cv = state_objective(module, problem, candidate, kind, penalty)
    iv = state_objective(module, problem, incumbent, kind, penalty)
    if abs(cv - iv) > 1e-9:
        return cv < iv
    return candidate.total_score < incumbent.total_score


def render(module, problem, state):
    return module.render_solution(problem, state)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare deterministic objective variants on local cases.")
    parser.add_argument("--solver", default="solver.py")
    parser.add_argument("--cases", nargs="+", default=["data/large_seed301.txt"])
    parser.add_argument("--kinds", nargs="+", default=["linear", "log", "square", "odds"])
    parser.add_argument("--penalties", nargs="+", type=float, default=[30, 50, 70, 90, 110, 130, 160, 200])
    args = parser.parse_args()

    module = load_solver_module(Path(args.solver))
    for case in args.cases:
        input_text = Path(case).read_text()
        problem = module.parse_input(input_text)
        rows = []
        baseline_solution = module.solve(input_text)
        baseline_metrics = evaluate_solution(input_text, baseline_solution, 0.0)
        rows.append({"case": case, "kind": "current", "penalty": None, **baseline_metrics})

        for kind in args.kinds:
            for penalty in args.penalties:
                state = build_solution(module, problem, kind, penalty)
                solution = render(module, problem, state)
                metrics = evaluate_solution(input_text, solution, 0.0)
                rows.append({"case": case, "kind": kind, "penalty": penalty, **metrics})

        rows.sort(key=lambda r: (r["penalty90_proxy"], r["total_score"]))
        print(json.dumps(rows[:12], ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

