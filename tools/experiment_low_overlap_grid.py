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


def transform_willingness(input_text: str, factor: float, floor: float) -> str:
    lines = input_text.strip().splitlines()
    if not lines:
        return input_text
    out = [lines[0]]
    for line in lines[1:]:
        parts = line.split("\t")
        if len(parts) < 4:
            continue
        try:
            willingness = float(parts[3])
        except ValueError:
            continue
        parts[3] = f"{max(floor, min(0.999, willingness * factor)):.4f}"
        out.append("\t".join(parts))
    return "\n".join(out) + "\n"


def quantiles(values):
    if not values:
        return {}
    values = sorted(values)
    n = len(values)

    def q(pos: float):
        return values[min(n - 1, max(0, int(round((n - 1) * pos))))]

    return {
        "min": round(values[0], 6),
        "p25": round(q(0.25), 6),
        "p50": round(q(0.50), 6),
        "p75": round(q(0.75), 6),
        "max": round(values[-1], 6),
    }


def solve_overlap(
    module,
    problem,
    deterministic_state,
    penalty: float,
    max_add: int,
    task_cap: int,
    tie_break: str,
    mode: str,
    bundle_limit: int,
    tail_weight: float,
    min_gain: float,
):
    state = module.make_prob_state(problem, deterministic_state.chosen)
    selected = set(state.chosen)
    extra_by_task = [0] * len(problem.task_to_bit)
    max_add = min(max_add, max(0, len(problem.couriers) - len(deterministic_state.chosen)))
    added = []
    extra_bundles = 0

    while len(added) < max_add:
        best = None
        best_key = None
        for cand in problem.candidates:
            if cand.idx in selected:
                continue
            if state.courier_mask & (1 << cand.courier_idx):
                continue
            if bundle_limit >= 0 and len(cand.tasks) > 1 and extra_bundles >= bundle_limit:
                continue

            q_sum = 0.0
            weighted_q_sum = 0.0
            blocked = False
            touched = 0
            for task_index in module.bit_indices(cand.task_mask):
                if extra_by_task[task_index] >= task_cap:
                    blocked = True
                    break
                q = state.reject_prob[task_index]
                q_sum += q
                weighted_q_sum += q * (1.0 + tail_weight * q)
                touched += 1
            if blocked or q_sum <= 0.0:
                continue

            gain_q = weighted_q_sum if mode in {"tail", "unit_tail"} else q_sum
            gain = penalty * cand.willingness * gain_q - cand.score
            if gain <= min_gain:
                continue
            if mode in {"unit", "unit_tail"}:
                key = (gain / max(1, touched), gain, q_sum, cand.willingness, -cand.score)
            elif tie_break == "risk":
                key = (gain, q_sum, cand.willingness, -cand.score, touched)
            elif tie_break == "cheap":
                key = (gain, -cand.score, cand.willingness, q_sum, touched)
            elif tie_break == "wide":
                key = (gain, touched, q_sum, cand.willingness, -cand.score)
            else:
                key = (gain, cand.willingness, q_sum, -cand.score, touched)
            if best is None or key > best_key:
                best = cand
                best_key = key

        if best is None:
            break
        before_reject = sum(state.reject_prob)
        module.add_to_prob_state(problem, state, best)
        selected.add(best.idx)
        for task_index in module.bit_indices(best.task_mask):
            extra_by_task[task_index] += 1
        if len(best.tasks) > 1:
            extra_bundles += 1
        added.append(
            {
                "idx": best.idx,
                "task_key": best.task_key,
                "score": round(best.score, 6),
                "willingness": round(best.willingness, 6),
                "tasks": len(best.tasks),
                "reject_delta": round(before_reject - sum(state.reject_prob), 6),
            }
        )

    return state, added, extra_by_task


def summarize_variant(
    module,
    problem,
    deterministic,
    input_text: str,
    label: str,
    penalty: float,
    max_add: int,
    task_cap: int,
    tie_break: str,
    mode: str,
    bundle_limit: int,
    tail_weight: float,
    min_gain: float,
):
    state, added, extra_by_task = solve_overlap(
        module,
        problem,
        deterministic,
        penalty,
        max_add,
        task_cap,
        tie_break,
        mode,
        bundle_limit,
        tail_weight,
        min_gain,
    )
    metrics = evaluate_solution(input_text, module.render_prob_solution(problem, state), 0.0)
    metrics.update(
        {
            "label": label,
            "penalty": penalty,
            "max_add": max_add,
            "task_cap": task_cap,
            "tie_break": tie_break,
            "mode": mode,
            "bundle_limit": bundle_limit,
            "tail_weight": tail_weight,
            "min_gain": min_gain,
            "added_count": len(added),
            "added_score_sum": round(sum(item["score"] for item in added), 6),
            "added_bundle_count": sum(1 for item in added if item["tasks"] > 1),
            "added_willingness_quantiles": quantiles([item["willingness"] for item in added]),
            "added_reject_delta_sum": round(sum(item["reject_delta"] for item in added), 6),
            "extra_by_task_quantiles": quantiles(extra_by_task),
            "first_added": added[:5],
        }
    )
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Sweep low-willingness overlap knobs without editing solver.py.")
    parser.add_argument("--solver", default="solver.py")
    parser.add_argument("--case", default="data/large_seed301.txt")
    parser.add_argument("--factors", nargs="+", type=float, default=[0.30, 0.45, 0.60])
    parser.add_argument("--floor", type=float, default=0.01)
    parser.add_argument("--penalties", nargs="+", type=float, default=[80.0, 90.0, 100.0])
    parser.add_argument("--max-adds", nargs="+", type=int, default=[20, 22, 24, 26, 30])
    parser.add_argument("--task-caps", nargs="+", type=int, default=[1])
    parser.add_argument("--tie-breaks", nargs="+", default=["balanced", "risk", "cheap", "wide"])
    parser.add_argument("--modes", nargs="+", default=["gain"], choices=["gain", "tail", "unit", "unit_tail"])
    parser.add_argument("--bundle-limits", nargs="+", type=int, default=[-1], help="-1 means unlimited extra bundles.")
    parser.add_argument("--tail-weights", nargs="+", type=float, default=[1.0])
    parser.add_argument("--min-gains", nargs="+", type=float, default=[0.0])
    parser.add_argument("--limit", type=int, default=20)
    args = parser.parse_args()

    module = load_solver(Path(args.solver))
    base_text = Path(args.case).read_text()
    rows = []
    for factor in args.factors:
        case_text = transform_willingness(base_text, factor, args.floor)
        problem = module.parse_input(case_text)
        deterministic = module.solve_risk_adjusted_problem(problem)
        current_metrics = evaluate_solution(case_text, module.solve(case_text), 0.0)
        current_metrics.update({"label": f"current_factor_{factor:.2f}", "kind": "current"})
        rows.append(current_metrics)
        for penalty in args.penalties:
            for max_add in args.max_adds:
                for task_cap in args.task_caps:
                    for tie_break in args.tie_breaks:
                        for mode in args.modes:
                            for bundle_limit in args.bundle_limits:
                                for tail_weight in args.tail_weights:
                                    for min_gain in args.min_gains:
                                        metrics = summarize_variant(
                                            module,
                                            problem,
                                            deterministic,
                                            case_text,
                                            f"factor_{factor:.2f}",
                                            penalty,
                                            max_add,
                                            task_cap,
                                            tie_break,
                                            mode,
                                            bundle_limit,
                                            tail_weight,
                                            min_gain,
                                        )
                                        metrics["kind"] = "sweep"
                                        rows.append(metrics)

    rows.sort(key=lambda item: (item["penalty90_proxy"], item["total_score"]))
    print(json.dumps(rows[: args.limit], ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
