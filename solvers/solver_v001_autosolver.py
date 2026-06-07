"""
AutoSolver submit entry.

The judge imports this file and calls solve(input_text: str) -> list.
The implementation is self-contained and uses only the Python standard library.
"""

from __future__ import annotations

import random
import time
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


TIME_LIMIT_SECONDS = 8.7
INF = 10**18


def popcount(value: int) -> int:
    return bin(value).count("1")


@dataclass(frozen=True)
class Candidate:
    idx: int
    task_key: str
    tasks: Tuple[str, ...]
    courier: str
    score: float
    willingness: float
    task_mask: int
    courier_idx: int


@dataclass
class Problem:
    candidates: List[Candidate]
    task_to_bit: Dict[str, int]
    couriers: Dict[str, int]
    full_task_mask: int


@dataclass
class SolutionState:
    chosen: List[int]
    task_mask: int
    courier_mask: int
    total_score: float

    @property
    def covered_count(self) -> int:
        return popcount(self.task_mask)


def parse_input(input_text: str) -> Problem:
    lines = input_text.strip().splitlines()
    if not lines:
        return Problem([], {}, {}, 0)

    start = 1 if lines[0].startswith("task_id_list") else 0
    raw_rows: List[Tuple[str, Tuple[str, ...], str, float, float]] = []
    task_ids = set()
    courier_ids = set()

    for line in lines[start:]:
        line = line.strip()
        if not line:
            continue
        parts = line.split("\t")
        if len(parts) < 4:
            continue
        task_key, courier, score_text, willingness_text = parts[:4]
        try:
            score = float(score_text)
            willingness = float(willingness_text)
        except ValueError:
            continue
        tasks = tuple(t.strip() for t in task_key.split(",") if t.strip())
        if not tasks or not courier.strip():
            continue
        task_key = ",".join(tasks)
        courier = courier.strip()
        raw_rows.append((task_key, tasks, courier, score, willingness))
        task_ids.update(tasks)
        courier_ids.add(courier)

    task_to_bit = {task: i for i, task in enumerate(sorted(task_ids))}
    couriers = {courier: i for i, courier in enumerate(sorted(courier_ids))}
    candidates: List[Candidate] = []

    for idx, (task_key, tasks, courier, score, willingness) in enumerate(raw_rows):
        task_mask = 0
        for task in tasks:
            task_mask |= 1 << task_to_bit[task]
        candidates.append(
            Candidate(
                idx=idx,
                task_key=task_key,
                tasks=tasks,
                courier=courier,
                score=score,
                willingness=willingness,
                task_mask=task_mask,
                courier_idx=couriers[courier],
            )
        )

    full_task_mask = (1 << len(task_to_bit)) - 1
    return Problem(candidates, task_to_bit, couriers, full_task_mask)


def is_better(candidate: SolutionState, incumbent: Optional[SolutionState]) -> bool:
    if incumbent is None:
        return True
    if candidate.covered_count != incumbent.covered_count:
        return candidate.covered_count > incumbent.covered_count
    if abs(candidate.total_score - incumbent.total_score) > 1e-9:
        return candidate.total_score < incumbent.total_score
    return len(candidate.chosen) < len(incumbent.chosen)


def greedy_build(problem: Problem, ordered: Sequence[Candidate]) -> SolutionState:
    state = SolutionState([], 0, 0, 0.0)
    for cand in ordered:
        courier_bit = 1 << cand.courier_idx
        if state.task_mask & cand.task_mask:
            continue
        if state.courier_mask & courier_bit:
            continue
        state.chosen.append(cand.idx)
        state.task_mask |= cand.task_mask
        state.courier_mask |= courier_bit
        state.total_score += cand.score
        if state.task_mask == problem.full_task_mask:
            break
    return state


def key_functions() -> List:
    return [
        lambda c: (c.score / len(c.tasks), c.score, -c.willingness),
        lambda c: (-len(c.tasks), c.score / len(c.tasks), c.score),
        lambda c: (c.score - 12.0 * c.willingness, c.score),
        lambda c: (c.score - 25.0 * c.willingness, c.score / len(c.tasks)),
        lambda c: ((c.score / max(c.willingness, 0.01)) / len(c.tasks), c.score),
        lambda c: (len(c.tasks), c.score, -c.willingness),
        lambda c: (c.score, -len(c.tasks), -c.willingness),
    ]


def complete_with_best_singles(problem: Problem, state: SolutionState) -> SolutionState:
    best_single_by_task: Dict[int, List[Candidate]] = {}
    for cand in problem.candidates:
        if len(cand.tasks) != 1:
            continue
        bit = cand.task_mask
        best_single_by_task.setdefault(bit, []).append(cand)

    for cand_list in best_single_by_task.values():
        cand_list.sort(key=lambda c: (c.score - 8.0 * c.willingness, c.score))

    changed = True
    while changed and state.task_mask != problem.full_task_mask:
        changed = False
        missing_bits = problem.full_task_mask & ~state.task_mask
        bit = 1
        while missing_bits:
            if missing_bits & bit:
                for cand in best_single_by_task.get(bit, []):
                    courier_bit = 1 << cand.courier_idx
                    if state.courier_mask & courier_bit:
                        continue
                    state.chosen.append(cand.idx)
                    state.task_mask |= cand.task_mask
                    state.courier_mask |= courier_bit
                    state.total_score += cand.score
                    changed = True
                    break
            missing_bits &= ~bit
            bit <<= 1
    return state


def rebuild_from_seed(
    problem: Problem,
    seed_state: SolutionState,
    ordered: Sequence[Candidate],
    drop_count: int,
    rng: random.Random,
) -> SolutionState:
    chosen = list(seed_state.chosen)
    if not chosen:
        return greedy_build(problem, ordered)

    chosen.sort(key=lambda idx: problem.candidates[idx].score, reverse=True)
    protected = set(chosen[drop_count:])
    if drop_count > 0 and len(chosen) > drop_count:
        sample_pool = chosen[: max(drop_count * 3, drop_count)]
        protected = set(chosen) - set(rng.sample(sample_pool, min(drop_count, len(sample_pool))))

    state = SolutionState([], 0, 0, 0.0)
    for idx in seed_state.chosen:
        if idx not in protected:
            continue
        cand = problem.candidates[idx]
        courier_bit = 1 << cand.courier_idx
        if state.task_mask & cand.task_mask or state.courier_mask & courier_bit:
            continue
        state.chosen.append(cand.idx)
        state.task_mask |= cand.task_mask
        state.courier_mask |= courier_bit
        state.total_score += cand.score

    for cand in ordered:
        courier_bit = 1 << cand.courier_idx
        if state.task_mask & cand.task_mask or state.courier_mask & courier_bit:
            continue
        state.chosen.append(cand.idx)
        state.task_mask |= cand.task_mask
        state.courier_mask |= courier_bit
        state.total_score += cand.score
        if state.task_mask == problem.full_task_mask:
            break
    return state


def local_improve(problem: Problem, state: SolutionState, deadline: float) -> SolutionState:
    """Improve cost without reducing covered task count."""
    candidates_by_task_mask: Dict[int, List[Candidate]] = {}
    for cand in problem.candidates:
        candidates_by_task_mask.setdefault(cand.task_mask, []).append(cand)
    for group in candidates_by_task_mask.values():
        group.sort(key=lambda c: (c.score, -c.willingness))

    improved = True
    while improved and time.perf_counter() < deadline:
        improved = False
        chosen_set = set(state.chosen)
        for pos, idx in enumerate(list(state.chosen)):
            if time.perf_counter() >= deadline:
                break
            old = problem.candidates[idx]
            old_courier_bit = 1 << old.courier_idx
            base_task_mask = state.task_mask & ~old.task_mask
            base_courier_mask = state.courier_mask & ~old_courier_bit
            for new in candidates_by_task_mask.get(old.task_mask, [])[:48]:
                if new.idx in chosen_set:
                    continue
                new_courier_bit = 1 << new.courier_idx
                if base_courier_mask & new_courier_bit:
                    continue
                if new.score + 1e-9 >= old.score:
                    break
                state.chosen[pos] = new.idx
                state.courier_mask = base_courier_mask | new_courier_bit
                state.total_score += new.score - old.score
                improved = True
                break
            if improved:
                break
    return state


def solve_problem(problem: Problem, time_limit: float = TIME_LIMIT_SECONDS) -> SolutionState:
    if not problem.candidates:
        return SolutionState([], 0, 0, 0.0)

    start = time.perf_counter()
    deadline = start + time_limit
    candidates = problem.candidates
    best: Optional[SolutionState] = None
    ordered_variants: List[List[Candidate]] = []

    for key_fn in key_functions():
        ordered = sorted(candidates, key=key_fn)
        ordered_variants.append(ordered)
        state = complete_with_best_singles(problem, greedy_build(problem, ordered))
        state = local_improve(problem, state, min(deadline, time.perf_counter() + 0.2))
        if is_better(state, best):
            best = state
        if time.perf_counter() >= deadline:
            return best or SolutionState([], 0, 0, 0.0)

    assert best is not None
    rng = random.Random(301)
    iteration = 0
    while time.perf_counter() < deadline:
        ordered = ordered_variants[iteration % len(ordered_variants)]
        drop_count = 1 + (iteration % max(1, min(8, len(best.chosen))))
        state = rebuild_from_seed(problem, best, ordered, drop_count, rng)
        state = complete_with_best_singles(problem, state)
        state = local_improve(problem, state, min(deadline, time.perf_counter() + 0.08))
        if is_better(state, best):
            best = state
        iteration += 1

    return best


def validate_solution(problem: Problem, state: SolutionState) -> bool:
    task_mask = 0
    courier_mask = 0
    for idx in state.chosen:
        if idx < 0 or idx >= len(problem.candidates):
            return False
        cand = problem.candidates[idx]
        courier_bit = 1 << cand.courier_idx
        if task_mask & cand.task_mask:
            return False
        if courier_mask & courier_bit:
            return False
        task_mask |= cand.task_mask
        courier_mask |= courier_bit
    return True


def render_solution(problem: Problem, state: SolutionState) -> list:
    result = []
    for idx in state.chosen:
        cand = problem.candidates[idx]
        result.append((cand.task_key, [cand.courier]))
    return result


def solve(input_text: str) -> list:
    problem = parse_input(input_text)
    state = solve_problem(problem)
    if not validate_solution(problem, state):
        state = greedy_build(problem, sorted(problem.candidates, key=lambda c: (c.score, -len(c.tasks))))
    return render_solution(problem, state)
