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


def quantiles(values):
    if not values:
        return {}
    values = sorted(values)
    n = len(values)

    def q(pos):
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


def task_names(problem):
    names = [None] * len(problem.task_to_bit)
    for task, idx in problem.task_to_bit.items():
        names[idx] = task
    return names


def duplicate_task_count(module, problem, chosen):
    counts = [0] * len(problem.task_to_bit)
    for idx in chosen:
        cand = problem.candidates[idx]
        for task_index in module.bit_indices(cand.task_mask):
            counts[task_index] += 1
    return sum(count - 1 for count in counts if count > 1)


def trace_overlap(module, problem, deterministic_state, penalty, max_extra, bundle_limit):
    state = module.make_prob_state(problem, deterministic_state.chosen)
    selected = set(state.chosen)
    extra_by_task = [0] * len(problem.task_to_bit)
    max_add = min(max_extra, max(0, len(problem.couriers) - len(deterministic_state.chosen)))
    added = []
    extra_bundles = 0
    names = task_names(problem)

    while len(added) < max_add:
        best = None
        best_gain = 0.0
        best_q_sum = 0.0
        best_task_reject = []

        for cand in problem.candidates:
            if cand.idx in selected:
                continue
            if state.courier_mask & (1 << cand.courier_idx):
                continue
            if bundle_limit >= 0 and len(cand.tasks) > 1 and extra_bundles >= bundle_limit:
                continue

            blocked = False
            q_sum = 0.0
            task_reject = []
            for task_index in module.bit_indices(cand.task_mask):
                if extra_by_task[task_index] >= 1:
                    blocked = True
                    break
                q = state.reject_prob[task_index]
                q_sum += q
                task_reject.append((names[task_index], round(q, 6)))
            if blocked:
                continue

            gain = penalty * cand.willingness * q_sum - cand.score
            if gain > best_gain:
                best_gain = gain
                best = cand
                best_q_sum = q_sum
                best_task_reject = task_reject

        if best is None:
            break

        before_reject = sum(state.reject_prob)
        module.add_to_prob_state(problem, state, best)
        after_reject = sum(state.reject_prob)
        selected.add(best.idx)
        for task_index in module.bit_indices(best.task_mask):
            extra_by_task[task_index] += 1
        if len(best.tasks) > 1:
            extra_bundles += 1

        added.append(
            {
                "step": len(added) + 1,
                "idx": best.idx,
                "task_key": best.task_key,
                "courier": best.courier,
                "size": len(best.tasks),
                "score": round(best.score, 6),
                "willingness": round(best.willingness, 6),
                "q_sum": round(best_q_sum, 6),
                "gain": round(best_gain, 6),
                "reject_delta": round(before_reject - after_reject, 6),
                "task_reject_before": best_task_reject,
            }
        )

    return state, added, extra_by_task


def parse_variant(text):
    parts = text.split(":")
    if len(parts) != 4:
        raise ValueError("variant must be label:penalty:max_add:bundle_limit")
    label, penalty, max_add, bundle_limit = parts
    return label, float(penalty), int(max_add), int(bundle_limit)


def summarize_variant(module, problem, input_text, deterministic_state, variant, added_limit):
    label, penalty, max_add, bundle_limit = variant
    state, added, extra_by_task = trace_overlap(module, problem, deterministic_state, penalty, max_add, bundle_limit)
    final_solution = module.render_prob_solution(problem, state)
    final_metrics = evaluate_solution(input_text, final_solution, 0.0)
    chosen = state.chosen
    return {
        "label": label,
        "penalty": penalty,
        "max_add": max_add,
        "bundle_limit": bundle_limit,
        "added_count": len(added),
        "added_bundle_count": sum(1 for item in added if item["size"] > 1),
        "added_score_sum": round(sum(item["score"] for item in added), 6),
        "added_reject_delta_sum": round(sum(item["reject_delta"] for item in added), 6),
        "added_gain": quantiles([item["gain"] for item in added]),
        "added_score": quantiles([item["score"] for item in added]),
        "added_willingness": quantiles([item["willingness"] for item in added]),
        "added_reject_delta": quantiles([item["reject_delta"] for item in added]),
        "extra_by_task": quantiles(extra_by_task),
        "duplicate_task_count": duplicate_task_count(module, problem, chosen),
        "final_metrics": final_metrics,
        "first_added": added[:added_limit],
        "last_added": added[-added_limit:] if added_limit else [],
    }


def main():
    parser = argparse.ArgumentParser(description="Trace low-willingness overlap additions and marginal structure.")
    parser.add_argument("--solver", default="solver.py")
    parser.add_argument("--case", default="synthetic/low_willingness_x050.txt")
    parser.add_argument(
        "--variants",
        nargs="+",
        default=["v019:90:24:-1", "score80:80:25:-1", "bundle2:80:26:2"],
        help="Each variant is label:penalty:max_add:bundle_limit. Use -1 for unlimited bundles.",
    )
    parser.add_argument("--added-limit", type=int, default=6)
    args = parser.parse_args()

    module = load_solver(Path(args.solver))
    input_text = Path(args.case).read_text()
    problem = module.parse_input(input_text)
    deterministic_state = module.solve_risk_adjusted_problem(problem)
    base_metrics = evaluate_solution(input_text, module.render_solution(problem, deterministic_state), 0.0)
    variants = [parse_variant(text) for text in args.variants]
    result = {
        "case": args.case,
        "solver": args.solver,
        "base_metrics": base_metrics,
        "variants": [
            summarize_variant(module, problem, input_text, deterministic_state, variant, args.added_limit)
            for variant in variants
        ],
    }
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
