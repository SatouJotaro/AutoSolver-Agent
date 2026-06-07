from __future__ import annotations

import argparse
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


def all_courier_mask(problem):
    return (1 << len(problem.couriers)) - 1


def state_from_chosen(module, problem, chosen):
    return module.make_prob_state(problem, chosen)


def best_extra_single(module, problem, state, selected, penalty):
    best = None
    best_gain = 0.0
    for cand in problem.candidates:
        if cand.idx in selected:
            continue
        if len(cand.tasks) != 1:
            continue
        if state.courier_mask & (1 << cand.courier_idx):
            continue
        task_index = next(module.bit_indices(cand.task_mask))
        gain = penalty * cand.willingness * state.reject_prob[task_index] - cand.score
        if gain > best_gain:
            best_gain = gain
            best = cand
    return best, best_gain


def selected_row(module, problem, idx):
    cand = problem.candidates[idx]
    return {
        "idx": cand.idx,
        "task_key": cand.task_key,
        "courier": cand.courier,
        "score": round(cand.score, 6),
        "willingness": round(cand.willingness, 6),
        "size": len(cand.tasks),
    }


def explore(module, problem, input_text, penalty, per_union_limit, result_limit):
    deterministic = module.solve_risk_adjusted_problem(problem)
    base_solution = module.render_solution(problem, deterministic)
    base_metrics = evaluate_solution(input_text, base_solution, 0.0)
    selected = list(deterministic.chosen)
    selected_set = set(selected)

    bundles_by_mask = {}
    for cand in problem.candidates:
        if len(cand.tasks) != 2:
            continue
        bundles_by_mask.setdefault(cand.task_mask, []).append(cand)
    for mask in bundles_by_mask:
        bundles_by_mask[mask].sort(key=lambda c: (module.candidate_risk_cost(c, penalty), c.score))

    results = []
    full_courier_mask = all_courier_mask(problem)

    for left_pos in range(len(selected)):
        left = problem.candidates[selected[left_pos]]
        if len(left.tasks) != 1:
            continue
        for right_pos in range(left_pos + 1, len(selected)):
            right = problem.candidates[selected[right_pos]]
            if len(right.tasks) != 1:
                continue
            union_mask = left.task_mask | right.task_mask
            if module.popcount(union_mask) != 2:
                continue

            remaining_courier_mask = deterministic.courier_mask
            remaining_courier_mask &= ~(1 << left.courier_idx)
            remaining_courier_mask &= ~(1 << right.courier_idx)
            remaining_chosen = [
                idx for pos, idx in enumerate(selected) if pos != left_pos and pos != right_pos
            ]

            for bundle in bundles_by_mask.get(union_mask, [])[:per_union_limit]:
                if remaining_courier_mask & (1 << bundle.courier_idx):
                    continue

                chosen = remaining_chosen + [bundle.idx]
                state = state_from_chosen(module, problem, chosen)
                if state.courier_mask != (remaining_courier_mask | (1 << bundle.courier_idx)):
                    continue
                extra, extra_gain = best_extra_single(module, problem, state, selected_set | {bundle.idx}, penalty)
                if extra is not None and extra_gain > 0.0:
                    chosen_with_extra = chosen + [extra.idx]
                else:
                    chosen_with_extra = chosen
                    extra = None
                    extra_gain = 0.0

                trial_state = state_from_chosen(module, problem, chosen_with_extra)
                solution = module.render_prob_solution(problem, trial_state)
                metrics = evaluate_solution(input_text, solution, 0.0)
                if metrics["covered_tasks"] != base_metrics["covered_tasks"]:
                    continue
                results.append(
                    {
                        "delta_penalty90": round(metrics["penalty90_proxy"] - base_metrics["penalty90_proxy"], 6),
                        "delta_score": round(metrics["total_score"] - base_metrics["total_score"], 6),
                        "delta_expected_unaccepted": round(
                            metrics["expected_unaccepted_proxy"] - base_metrics["expected_unaccepted_proxy"], 6
                        ),
                        "metrics": metrics,
                        "removed": [selected_row(module, problem, left.idx), selected_row(module, problem, right.idx)],
                        "bundle": selected_row(module, problem, bundle.idx),
                        "extra": selected_row(module, problem, extra.idx) if extra is not None else None,
                        "extra_gain": round(extra_gain, 6),
                        "unused_couriers_after": module.popcount(full_courier_mask & ~trial_state.courier_mask),
                    }
                )

    results.sort(key=lambda item: (item["delta_penalty90"], item["delta_expected_unaccepted"], item["delta_score"]))
    return {
        "base_metrics": base_metrics,
        "tested_replacements": len(results),
        "best": results[:result_limit],
    }


def main():
    parser = argparse.ArgumentParser(description="Explore scarce-case local bundle replacement plus one overlap courier.")
    parser.add_argument("--solver", default="solver.py")
    parser.add_argument("--case", default="synthetic/scarce_couriers_050.txt")
    parser.add_argument("--penalty", type=float, default=90.0)
    parser.add_argument("--per-union-limit", type=int, default=16)
    parser.add_argument("--limit", type=int, default=8)
    args = parser.parse_args()

    module = load_solver(Path(args.solver))
    input_text = Path(args.case).read_text()
    problem = module.parse_input(input_text)
    result = explore(module, problem, input_text, args.penalty, args.per_union_limit, args.limit)
    result["case"] = args.case
    result["solver"] = args.solver
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
