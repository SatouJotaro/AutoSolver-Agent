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


def bit_indices(mask: int):
    idx = 0
    while mask:
        if mask & 1:
            yield idx
        mask >>= 1
        idx += 1


def make_offer_lists(problem, chosen):
    offers = [[] for _ in range(len(problem.task_to_bit))]
    for idx in chosen:
        cand = problem.candidates[idx]
        unit_score = cand.score / float(len(cand.tasks))
        for task_idx in bit_indices(cand.task_mask):
            offers[task_idx].append((unit_score, cand.willingness))
    return offers


def expected_reject(problem, chosen):
    total = 0.0
    for offers in make_offer_lists(problem, chosen):
        q = 1.0
        for _, willingness in offers:
            q *= 1.0 - willingness
        total += q
    return total


def accepted_unit_score(problem, chosen):
    total = 0.0
    for offers in make_offer_lists(problem, chosen):
        q_before = 1.0
        for unit_score, willingness in offers:
            total += unit_score * willingness * q_before
            q_before *= 1.0 - willingness
    return total


def accepted_min_unit_score(problem, chosen):
    total = 0.0
    for offers in make_offer_lists(problem, chosen):
        q_before = 1.0
        for unit_score, willingness in sorted(offers):
            total += unit_score * willingness * q_before
            q_before *= 1.0 - willingness
    return total


def offer_score(problem, chosen):
    return sum(problem.candidates[idx].score for idx in chosen)


def objective(problem, chosen, kind, penalty):
    if kind == "offer":
        return offer_score(problem, chosen) + penalty * expected_reject(problem, chosen)
    if kind == "accepted":
        return accepted_unit_score(problem, chosen) + penalty * expected_reject(problem, chosen)
    if kind == "accepted_min":
        return accepted_min_unit_score(problem, chosen) + penalty * expected_reject(problem, chosen)
    if kind == "reject_only":
        return penalty * expected_reject(problem, chosen)
    raise ValueError("unknown objective kind: %s" % kind)


def covered_mask(problem, chosen):
    mask = 0
    for idx in chosen:
        mask |= problem.candidates[idx].task_mask
    return mask


def courier_mask(problem, chosen):
    mask = 0
    for idx in chosen:
        mask |= 1 << problem.candidates[idx].courier_idx
    return mask


def duplicate_task_count(problem, chosen):
    counts = [0] * len(problem.task_to_bit)
    for idx in chosen:
        for task_idx in bit_indices(problem.candidates[idx].task_mask):
            counts[task_idx] += 1
    return sum(count - 1 for count in counts if count > 1)


def top_candidate_pool(module, problem, base_chosen, per_task_limit, max_candidate_size):
    selected = set(base_chosen)
    by_task = {}
    for cand in problem.candidates:
        if max_candidate_size > 0 and len(cand.tasks) > max_candidate_size:
            continue
        for task_idx in bit_indices(cand.task_mask):
            by_task.setdefault(task_idx, []).append(cand)
    pool = set(selected)
    for task_idx, group in by_task.items():
        group.sort(key=lambda c: (module.candidate_risk_cost(c, 90.0) / len(c.tasks), c.score))
        for cand in group[:per_task_limit]:
            pool.add(cand.idx)
    return [problem.candidates[idx] for idx in sorted(pool)]


def greedy_add(problem, candidates, seed_chosen, kind, penalty, max_extra, per_task_cap):
    chosen = list(seed_chosen)
    selected = set(chosen)
    used_couriers = courier_mask(problem, chosen)
    base_counts = [0] * len(problem.task_to_bit)
    for idx in chosen:
        for task_idx in bit_indices(problem.candidates[idx].task_mask):
            base_counts[task_idx] += 1

    trace = []
    while len(trace) < max_extra:
        current_value = objective(problem, chosen, kind, penalty)
        best = None
        best_value = current_value
        for cand in candidates:
            if cand.idx in selected:
                continue
            if used_couriers & (1 << cand.courier_idx):
                continue
            blocked = False
            if per_task_cap >= 0:
                for task_idx in bit_indices(cand.task_mask):
                    if base_counts[task_idx] >= per_task_cap:
                        blocked = True
                        break
            if blocked:
                continue
            trial = chosen + [cand.idx]
            if covered_mask(problem, trial) != problem.full_task_mask:
                continue
            value = objective(problem, trial, kind, penalty)
            if value + 1e-9 < best_value:
                best_value = value
                best = cand
        if best is None:
            break
        chosen.append(best.idx)
        selected.add(best.idx)
        used_couriers |= 1 << best.courier_idx
        for task_idx in bit_indices(best.task_mask):
            base_counts[task_idx] += 1
        trace.append(
            {
                "idx": best.idx,
                "task_key": best.task_key,
                "courier": best.courier,
                "size": len(best.tasks),
                "score": round(best.score, 6),
                "willingness": round(best.willingness, 6),
                "objective_delta": round(best_value - current_value, 6),
            }
        )
    return chosen, trace


def render(module, problem, chosen):
    state = module.make_prob_state(problem, chosen)
    return module.render_prob_solution(problem, state)


def summarize_solution(module, problem, input_text, label, chosen, penalty):
    solution = render(module, problem, chosen)
    metrics = evaluate_solution(input_text, solution, 0.0)
    return {
        "label": label,
        "rows": len(chosen),
        "covered": metrics["covered_tasks"],
        "groups": metrics["assigned_groups"],
        "duplicate_tasks": metrics["duplicate_task_count"],
        "offer_score": round(offer_score(problem, chosen), 6),
        "expected_reject": round(expected_reject(problem, chosen), 6),
        "accepted_unit_score": round(accepted_unit_score(problem, chosen), 6),
        "accepted_min_unit_score": round(accepted_min_unit_score(problem, chosen), 6),
        "offer_objective": round(objective(problem, chosen, "offer", penalty), 6),
        "accepted_objective": round(objective(problem, chosen, "accepted", penalty), 6),
        "accepted_min_objective": round(objective(problem, chosen, "accepted_min", penalty), 6),
        "local_penalty90_proxy": metrics["penalty90_proxy"],
        "selected_bundle_rows": sum(1 for idx in chosen if len(problem.candidates[idx].tasks) > 1),
    }


def analyze_case(module, case_path: Path, penalty, per_task_limit, max_extra, max_candidate_size):
    input_text = case_path.read_text()
    problem = module.parse_input(input_text)
    deterministic = module.solve_risk_adjusted_problem(problem)
    solver_solution = module.solve(input_text)
    solver_chosen = []
    by_key = {}
    for cand in problem.candidates:
        by_key[(cand.task_key, cand.courier)] = cand.idx
    for task_key, couriers in solver_solution:
        if isinstance(couriers, str):
            couriers = [couriers]
        for courier in couriers:
            idx = by_key.get((task_key, str(courier)))
            if idx is not None:
                solver_chosen.append(idx)

    pool = top_candidate_pool(module, problem, deterministic.chosen, per_task_limit, max_candidate_size)
    variants = [
        ("deterministic", list(deterministic.chosen), []),
        ("solver", solver_chosen, []),
    ]
    for kind in ["offer", "accepted", "accepted_min", "reject_only"]:
        for cap in [1, 2, -1]:
            chosen, trace = greedy_add(problem, pool, deterministic.chosen, kind, penalty, max_extra, cap)
            variants.append(("%s_cap%s" % (kind, cap), chosen, trace[:6]))

    return {
        "case": str(case_path),
        "task_count": len(problem.task_to_bit),
        "courier_count": len(problem.couriers),
        "candidate_count": len(problem.candidates),
        "pool_count": len(pool),
        "variants": [
            dict(summarize_solution(module, problem, input_text, label, chosen, penalty), first_added=trace)
            for label, chosen, trace in variants
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Diagnose scoring-model assumptions for overlap assignment.")
    parser.add_argument("--solver", default="solver.py")
    parser.add_argument("--cases", default="synthetic_small/small_t06_*.txt")
    parser.add_argument("--penalty", type=float, default=90.0)
    parser.add_argument("--per-task-limit", type=int, default=24)
    parser.add_argument("--max-extra", type=int, default=20)
    parser.add_argument("--max-candidate-size", type=int, default=0, help="0 keeps all candidate sizes.")
    parser.add_argument("--limit", type=int, default=6)
    args = parser.parse_args()

    module = load_solver(Path(args.solver))
    results = []
    for case in sorted(glob.glob(args.cases))[: args.limit]:
        results.append(
            analyze_case(
                module,
                Path(case),
                args.penalty,
                args.per_task_limit,
                args.max_extra,
                args.max_candidate_size,
            )
        )
    print(json.dumps(results, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
