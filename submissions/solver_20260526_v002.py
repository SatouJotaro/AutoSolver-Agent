"""
Submit entry for the AutoSolver challenge.

The judge imports this file and calls solve(input_text: str) -> list.
This version avoids Python-version-sensitive features such as dataclasses and
future annotations so it can run on older Python 3 environments.
"""

import random
import time


class Candidate(object):
    __slots__ = ("idx", "task_key", "tasks", "courier", "score", "willingness", "task_mask", "courier_idx")

    def __init__(self, idx, task_key, tasks, courier, score, willingness, task_mask, courier_idx):
        self.idx = idx
        self.task_key = task_key
        self.tasks = tasks
        self.courier = courier
        self.score = score
        self.willingness = willingness
        self.task_mask = task_mask
        self.courier_idx = courier_idx


class Problem(object):
    __slots__ = ("candidates", "task_to_bit", "couriers", "full_task_mask")

    def __init__(self, candidates, task_to_bit, couriers, full_task_mask):
        self.candidates = candidates
        self.task_to_bit = task_to_bit
        self.couriers = couriers
        self.full_task_mask = full_task_mask


class SolutionState(object):
    __slots__ = ("chosen", "task_mask", "courier_mask", "total_score")

    def __init__(self, chosen=None, task_mask=0, courier_mask=0, total_score=0.0):
        self.chosen = [] if chosen is None else chosen
        self.task_mask = task_mask
        self.courier_mask = courier_mask
        self.total_score = total_score


def popcount(value):
    return bin(value).count("1")


def covered_count(state):
    return popcount(state.task_mask)


def parse_input(input_text):
    lines = input_text.strip().splitlines()
    if not lines:
        return Problem([], {}, {}, 0)

    start = 1 if lines[0].startswith("task_id_list") else 0
    raw_rows = []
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
        except Exception:
            continue
        tasks = tuple(t.strip() for t in task_key.split(",") if t.strip())
        courier = courier.strip()
        if not tasks or not courier:
            continue
        task_key = ",".join(tasks)
        raw_rows.append((task_key, tasks, courier, score, willingness))
        task_ids.update(tasks)
        courier_ids.add(courier)

    task_to_bit = dict((task, i) for i, task in enumerate(sorted(task_ids)))
    couriers = dict((courier, i) for i, courier in enumerate(sorted(courier_ids)))
    candidates = []

    for idx, row in enumerate(raw_rows):
        task_key, tasks, courier, score, willingness = row
        task_mask = 0
        for task in tasks:
            task_mask |= 1 << task_to_bit[task]
        candidates.append(Candidate(idx, task_key, tasks, courier, score, willingness, task_mask, couriers[courier]))

    full_task_mask = (1 << len(task_to_bit)) - 1
    return Problem(candidates, task_to_bit, couriers, full_task_mask)


def time_budget(problem):
    n = len(problem.candidates)
    task_count = len(problem.task_to_bit)
    if task_count <= 10 or n <= 1500:
        return 0.25
    if task_count <= 25 or n <= 12000:
        return 0.9
    return 2.5


def is_better(candidate, incumbent):
    if incumbent is None:
        return True
    cc = covered_count(candidate)
    ic = covered_count(incumbent)
    if cc != ic:
        return cc > ic
    if abs(candidate.total_score - incumbent.total_score) > 1e-9:
        return candidate.total_score < incumbent.total_score
    return len(candidate.chosen) < len(incumbent.chosen)


def greedy_build(problem, ordered):
    state = SolutionState()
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


def complete_with_singles(problem, state):
    singles = {}
    for cand in problem.candidates:
        if len(cand.tasks) != 1:
            continue
        singles.setdefault(cand.task_mask, []).append(cand)
    for group in singles.values():
        group.sort(key=lambda c: (c.score - 6.0 * c.willingness, c.score))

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


def local_same_task_improve(problem, state, deadline):
    groups = {}
    for cand in problem.candidates:
        groups.setdefault(cand.task_mask, []).append(cand)
    for group in groups.values():
        group.sort(key=lambda c: (c.score, -c.willingness))

    changed = True
    while changed and time.perf_counter() < deadline:
        changed = False
        chosen_set = set(state.chosen)
        for pos, old_idx in enumerate(list(state.chosen)):
            if time.perf_counter() >= deadline:
                break
            old = problem.candidates[old_idx]
            base_courier_mask = state.courier_mask & ~(1 << old.courier_idx)
            for new in groups.get(old.task_mask, [])[:32]:
                if new.idx in chosen_set:
                    continue
                if base_courier_mask & (1 << new.courier_idx):
                    continue
                if new.score + 1e-9 >= old.score:
                    break
                state.chosen[pos] = new.idx
                state.courier_mask = base_courier_mask | (1 << new.courier_idx)
                state.total_score += new.score - old.score
                changed = True
                break
            if changed:
                break
    return state


def rebuild_from_best(problem, best, ordered, drop_count, rng):
    chosen = list(best.chosen)
    if not chosen:
        return greedy_build(problem, ordered)
    chosen.sort(key=lambda idx: problem.candidates[idx].score, reverse=True)
    drop_pool = chosen[:max(drop_count * 3, drop_count)]
    dropped = set(rng.sample(drop_pool, min(drop_count, len(drop_pool))))

    state = SolutionState()
    for idx in best.chosen:
        if idx in dropped:
            continue
        cand = problem.candidates[idx]
        courier_bit = 1 << cand.courier_idx
        if state.task_mask & cand.task_mask or state.courier_mask & courier_bit:
            continue
        state.chosen.append(idx)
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


def solve_problem(problem):
    if not problem.candidates:
        return SolutionState()

    deadline = time.perf_counter() + time_budget(problem)
    candidates = problem.candidates
    key_fns = [
        lambda c: (c.score / len(c.tasks), c.score, -c.willingness),
        lambda c: (-len(c.tasks), c.score / len(c.tasks), c.score),
        lambda c: (c.score, -len(c.tasks), -c.willingness),
        lambda c: (c.score - 12.0 * c.willingness, c.score),
        lambda c: ((c.score / max(c.willingness, 0.01)) / len(c.tasks), c.score),
    ]

    best = None
    ordered_variants = []
    for key_fn in key_fns:
        ordered = sorted(candidates, key=key_fn)
        ordered_variants.append(ordered)
        state = complete_with_singles(problem, greedy_build(problem, ordered))
        if time.perf_counter() < deadline:
            state = local_same_task_improve(problem, state, min(deadline, time.perf_counter() + 0.08))
        if is_better(state, best):
            best = state
        if time.perf_counter() >= deadline:
            return best

    rng = random.Random(301)
    iteration = 0
    while time.perf_counter() < deadline:
        ordered = ordered_variants[iteration % len(ordered_variants)]
        drop_count = 1 + (iteration % max(1, min(5, len(best.chosen))))
        state = rebuild_from_best(problem, best, ordered, drop_count, rng)
        state = complete_with_singles(problem, state)
        if time.perf_counter() < deadline:
            state = local_same_task_improve(problem, state, min(deadline, time.perf_counter() + 0.04))
        if is_better(state, best):
            best = state
        iteration += 1

    return best


def validate_solution(problem, state):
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


def render_solution(problem, state):
    result = []
    for idx in state.chosen:
        cand = problem.candidates[idx]
        result.append((cand.task_key, [cand.courier]))
    return result


def solve(input_text):
    problem = parse_input(input_text)
    state = solve_problem(problem)
    if not validate_solution(problem, state):
        ordered = sorted(problem.candidates, key=lambda c: (c.score, -len(c.tasks), -c.willingness))
        state = greedy_build(problem, ordered)
    return render_solution(problem, state)

