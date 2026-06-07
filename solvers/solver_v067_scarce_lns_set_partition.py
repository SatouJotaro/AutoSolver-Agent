"""
Submit entry for the AutoSolver challenge.

The judge imports this file and calls solve(input_text: str) -> list.
This version avoids Python-version-sensitive features such as dataclasses and
future annotations so it can run on older Python 3 environments.
"""

import random
import time
import heapq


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


class ProbState(object):
    __slots__ = ("chosen", "courier_mask", "reject_prob", "total_score")

    def __init__(self, task_count):
        self.chosen = []
        self.courier_mask = 0
        self.reject_prob = [1.0] * task_count
        self.total_score = 0.0


class BeamState(object):
    __slots__ = ("task_mask", "courier_mask", "cost", "score", "chosen")

    def __init__(self, task_mask, courier_mask, cost, score, chosen):
        self.task_mask = task_mask
        self.courier_mask = courier_mask
        self.cost = cost
        self.score = score
        self.chosen = chosen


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
    if task_count <= 20:
        return 1.15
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


def candidate_risk_cost(cand, penalty):
    return cand.score + penalty * len(cand.tasks) * (1.0 - cand.willingness)


def candidate_accepted_base_cost(cand, penalty):
    return cand.score * cand.willingness + penalty * len(cand.tasks) * (1.0 - cand.willingness)


def state_risk_cost(problem, state, penalty):
    total = 0.0
    for idx in state.chosen:
        total += candidate_risk_cost(problem.candidates[idx], penalty)
    return total


def state_accepted_base_cost(problem, state, penalty):
    total = 0.0
    for idx in state.chosen:
        total += candidate_accepted_base_cost(problem.candidates[idx], penalty)
    return total


def clone_state(state):
    return SolutionState(list(state.chosen), state.task_mask, state.courier_mask, state.total_score)


def state_without(problem, state, remove_positions):
    remove_set = set(remove_positions)
    new_state = SolutionState()
    removed_mask = 0
    removed_cost = 0.0
    for pos, idx in enumerate(state.chosen):
        cand = problem.candidates[idx]
        if pos in remove_set:
            removed_mask |= cand.task_mask
            removed_cost += candidate_risk_cost(cand, 90.0)
            continue
        new_state.chosen.append(idx)
        new_state.task_mask |= cand.task_mask
        new_state.courier_mask |= 1 << cand.courier_idx
        new_state.total_score += cand.score
    return new_state, removed_mask, removed_cost


def try_add_candidate(state, cand):
    if state.task_mask & cand.task_mask:
        return False
    courier_bit = 1 << cand.courier_idx
    if state.courier_mask & courier_bit:
        return False
    state.chosen.append(cand.idx)
    state.task_mask |= cand.task_mask
    state.courier_mask |= courier_bit
    state.total_score += cand.score
    return True


def is_risk_better(problem, candidate, incumbent, objective_penalty):
    if incumbent is None:
        return True
    cc = covered_count(candidate)
    ic = covered_count(incumbent)
    if cc != ic:
        return cc > ic
    cv = state_risk_cost(problem, candidate, objective_penalty)
    iv = state_risk_cost(problem, incumbent, objective_penalty)
    if abs(cv - iv) > 1e-9:
        return cv < iv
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


def complete_with_risk_singles(problem, state, penalty):
    singles = {}
    for cand in problem.candidates:
        if len(cand.tasks) != 1:
            continue
        singles.setdefault(cand.task_mask, []).append(cand)
    for group in singles.values():
        group.sort(key=lambda c: (candidate_risk_cost(c, penalty), c.score))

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


def complete_with_accepted_base_singles(problem, state, penalty):
    singles = {}
    for cand in problem.candidates:
        if len(cand.tasks) != 1:
            continue
        singles.setdefault(cand.task_mask, []).append(cand)
    for group in singles.values():
        group.sort(key=lambda c: (candidate_accepted_base_cost(c, penalty), c.score))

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


def local_same_task_risk_improve(problem, state, penalty, deadline):
    groups = {}
    for cand in problem.candidates:
        groups.setdefault(cand.task_mask, []).append(cand)
    for group in groups.values():
        group.sort(key=lambda c: (candidate_risk_cost(c, penalty), c.score))

    changed = True
    while changed and time.perf_counter() < deadline:
        changed = False
        chosen_set = set(state.chosen)
        for pos, old_idx in enumerate(list(state.chosen)):
            if time.perf_counter() >= deadline:
                break
            old = problem.candidates[old_idx]
            old_cost = candidate_risk_cost(old, penalty)
            base_courier_mask = state.courier_mask & ~(1 << old.courier_idx)
            for new in groups.get(old.task_mask, [])[:48]:
                if new.idx in chosen_set:
                    continue
                if base_courier_mask & (1 << new.courier_idx):
                    continue
                if candidate_risk_cost(new, penalty) + 1e-9 >= old_cost:
                    break
                state.chosen[pos] = new.idx
                state.courier_mask = base_courier_mask | (1 << new.courier_idx)
                state.total_score += new.score - old.score
                changed = True
                break
            if changed:
                break
    return state


def local_same_task_accepted_base_improve(problem, state, penalty, deadline):
    groups = {}
    for cand in problem.candidates:
        groups.setdefault(cand.task_mask, []).append(cand)
    for group in groups.values():
        group.sort(key=lambda c: (candidate_accepted_base_cost(c, penalty), c.score))

    changed = True
    while changed and time.perf_counter() < deadline:
        changed = False
        chosen_set = set(state.chosen)
        for pos, old_idx in enumerate(list(state.chosen)):
            if time.perf_counter() >= deadline:
                break
            old = problem.candidates[old_idx]
            old_cost = candidate_accepted_base_cost(old, penalty)
            base_courier_mask = state.courier_mask & ~(1 << old.courier_idx)
            for new in groups.get(old.task_mask, [])[:48]:
                if new.idx in chosen_set:
                    continue
                if base_courier_mask & (1 << new.courier_idx):
                    continue
                if candidate_accepted_base_cost(new, penalty) + 1e-9 >= old_cost:
                    break
                state.chosen[pos] = new.idx
                state.courier_mask = base_courier_mask | (1 << new.courier_idx)
                state.total_score += new.score - old.score
                changed = True
                break
            if changed:
                break
    return state


def build_repair_candidates(problem, penalty):
    by_mask = {}
    for cand in problem.candidates:
        by_mask.setdefault(cand.task_mask, []).append(cand)
    for mask in by_mask:
        by_mask[mask].sort(key=lambda c: (candidate_risk_cost(c, penalty), c.score))
    return by_mask


def local_reconstruct_risk(problem, state, objective_penalty, deadline):
    penalty = objective_penalty
    by_mask = build_repair_candidates(problem, penalty)

    while time.perf_counter() < deadline:
        improved = False
        ranked_positions = sorted(
            range(len(state.chosen)),
            key=lambda pos: candidate_risk_cost(problem.candidates[state.chosen[pos]], penalty),
            reverse=True,
        )[:18]

        # Replace one selected candidate with one or two candidates covering the same removed tasks.
        for pos in ranked_positions:
            if time.perf_counter() >= deadline:
                break
            base, removed_mask, removed_cost = state_without(problem, state, [pos])
            best_state = None
            best_delta = 0.0

            for cand in by_mask.get(removed_mask, [])[:64]:
                trial = clone_state(base)
                if not try_add_candidate(trial, cand):
                    continue
                delta = removed_cost - candidate_risk_cost(cand, penalty)
                if delta > best_delta + 1e-9:
                    best_delta = delta
                    best_state = trial

            if popcount(removed_mask) == 2:
                bits = list(bit_indices(removed_mask))
                masks = [1 << bits[0], 1 << bits[1]]
                left = by_mask.get(masks[0], [])[:32]
                right = by_mask.get(masks[1], [])[:32]
                for c1 in left:
                    if time.perf_counter() >= deadline:
                        break
                    for c2 in right:
                        trial = clone_state(base)
                        if not try_add_candidate(trial, c1):
                            continue
                        if not try_add_candidate(trial, c2):
                            continue
                        new_cost = candidate_risk_cost(c1, penalty) + candidate_risk_cost(c2, penalty)
                        delta = removed_cost - new_cost
                        if delta > best_delta + 1e-9:
                            best_delta = delta
                            best_state = trial

            if best_state is not None and best_state.task_mask == problem.full_task_mask:
                state = best_state
                improved = True
                break

        if improved:
            continue

        # Replace two selected candidates with one or two candidates covering their union.
        pair_positions = ranked_positions[:10]
        for i in range(len(pair_positions)):
            if improved or time.perf_counter() >= deadline:
                break
            for j in range(i + 1, len(pair_positions)):
                if time.perf_counter() >= deadline:
                    break
                p1 = pair_positions[i]
                p2 = pair_positions[j]
                c_old1 = problem.candidates[state.chosen[p1]]
                c_old2 = problem.candidates[state.chosen[p2]]
                if c_old1.task_mask & c_old2.task_mask:
                    continue
                base, removed_mask, removed_cost = state_without(problem, state, [p1, p2])
                best_state = None
                best_delta = 0.0

                for cand in by_mask.get(removed_mask, [])[:64]:
                    trial = clone_state(base)
                    if not try_add_candidate(trial, cand):
                        continue
                    delta = removed_cost - candidate_risk_cost(cand, penalty)
                    if delta > best_delta + 1e-9:
                        best_delta = delta
                        best_state = trial

                submasks = []
                sub = (removed_mask - 1) & removed_mask
                while sub:
                    other = removed_mask ^ sub
                    if sub < other:
                        submasks.append((sub, other))
                    sub = (sub - 1) & removed_mask
                for m1, m2 in submasks[:3]:
                    for c1 in by_mask.get(m1, [])[:24]:
                        if time.perf_counter() >= deadline:
                            break
                        for c2 in by_mask.get(m2, [])[:24]:
                            trial = clone_state(base)
                            if not try_add_candidate(trial, c1):
                                continue
                            if not try_add_candidate(trial, c2):
                                continue
                            new_cost = candidate_risk_cost(c1, penalty) + candidate_risk_cost(c2, penalty)
                            delta = removed_cost - new_cost
                            if delta > best_delta + 1e-9:
                                best_delta = delta
                                best_state = trial

                if best_state is not None and best_state.task_mask == problem.full_task_mask:
                    state = best_state
                    improved = True
                    break

        if not improved:
            break

    return state


def beam_to_solution(beam_state):
    return SolutionState(list(beam_state.chosen), beam_state.task_mask, beam_state.courier_mask, beam_state.score)


def build_beam_shortlists(problem, penalty, per_task_limit):
    by_task = {}
    for cand in problem.candidates:
        for task_index in bit_indices(cand.task_mask):
            by_task.setdefault(task_index, []).append(cand)
    for task_index in by_task:
        by_task[task_index].sort(key=lambda c: (candidate_risk_cost(c, penalty) / len(c.tasks), candidate_risk_cost(c, penalty), c.score))
        by_task[task_index] = by_task[task_index][:per_task_limit]
    return by_task


def dedupe_beam(states, limit):
    best = {}
    for st in states:
        key = (st.task_mask, st.courier_mask)
        old = best.get(key)
        if old is None or st.cost < old.cost:
            best[key] = st
    values = list(best.values())
    values.sort(key=lambda s: (s.cost, -popcount(s.task_mask), s.score))
    return values[:limit]


def beam_search_risk(problem, incumbent, objective_penalty, deadline):
    task_count = len(problem.task_to_bit)
    if task_count == 0:
        return incumbent
    if task_count <= 10:
        beam_width = 900
        per_task_limit = 80
    elif task_count <= 20:
        beam_width = 700
        per_task_limit = 60
    elif task_count <= 30:
        beam_width = 520
        per_task_limit = 48
    else:
        beam_width = 420
        per_task_limit = 42

    by_task = build_beam_shortlists(problem, objective_penalty, per_task_limit)
    beams = [BeamState(0, 0, 0.0, 0.0, ())]
    best_complete = None
    incumbent_cost = state_risk_cost(problem, incumbent, objective_penalty) if incumbent is not None else None

    while beams and time.perf_counter() < deadline:
        expanded = []
        progressed = False
        for st in beams:
            if st.task_mask == problem.full_task_mask:
                if best_complete is None or st.cost < best_complete.cost:
                    best_complete = st
                continue

            missing = problem.full_task_mask & ~st.task_mask
            best_task = None
            best_count = None
            for task_index in bit_indices(missing):
                count = 0
                for cand in by_task.get(task_index, []):
                    if st.task_mask & cand.task_mask:
                        continue
                    if st.courier_mask & (1 << cand.courier_idx):
                        continue
                    count += 1
                    if count >= 8:
                        break
                if best_count is None or count < best_count:
                    best_count = count
                    best_task = task_index
                if count <= 1:
                    break

            if best_task is None:
                continue

            for cand in by_task.get(best_task, []):
                if st.task_mask & cand.task_mask:
                    continue
                courier_bit = 1 << cand.courier_idx
                if st.courier_mask & courier_bit:
                    continue
                new_cost = st.cost + candidate_risk_cost(cand, objective_penalty)
                if incumbent_cost is not None and new_cost >= incumbent_cost and (st.task_mask | cand.task_mask) != problem.full_task_mask:
                    continue
                expanded.append(
                    BeamState(
                        st.task_mask | cand.task_mask,
                        st.courier_mask | courier_bit,
                        new_cost,
                        st.score + cand.score,
                        st.chosen + (cand.idx,),
                    )
                )
                progressed = True

        if not progressed:
            break
        beams = dedupe_beam(expanded, beam_width)

    for st in beams:
        if st.task_mask == problem.full_task_mask and (best_complete is None or st.cost < best_complete.cost):
            best_complete = st

    if best_complete is None:
        return incumbent
    candidate = beam_to_solution(best_complete)
    if is_risk_better(problem, candidate, incumbent, objective_penalty):
        return candidate
    return incumbent


def restricted_exact_search(problem, incumbent, objective_penalty, deadline):
    task_count = len(problem.task_to_bit)
    if incumbent is None or task_count == 0:
        return incumbent
    if time.perf_counter() >= deadline:
        return incumbent

    if task_count <= 10:
        per_task_limit = 70
        node_limit = 60000
    elif task_count <= 20:
        per_task_limit = 45
        node_limit = 45000
    elif task_count <= 30:
        per_task_limit = 28
        node_limit = 32000
    else:
        per_task_limit = 18
        node_limit = 22000

    by_task = build_beam_shortlists(problem, objective_penalty, per_task_limit)
    min_cost_by_task = []
    for task_index in range(task_count):
        group = by_task.get(task_index, [])
        if not group:
            return incumbent
        min_cost_by_task.append(candidate_risk_cost(group[0], objective_penalty))

    best_cost = [state_risk_cost(problem, incumbent, objective_penalty)]
    best_score = [incumbent.total_score]
    best_chosen = [tuple(incumbent.chosen)]
    nodes = [0]

    def lower_bound(mask):
        missing = problem.full_task_mask & ~mask
        total = 0.0
        for task_index in bit_indices(missing):
            total += min_cost_by_task[task_index]
        # A bundle can cover at most two tasks, so half the independent task sum is admissible.
        return total * 0.5

    def dfs(task_mask, courier_mask, cost, score, chosen):
        if time.perf_counter() >= deadline:
            return
        nodes[0] += 1
        if nodes[0] > node_limit:
            return
        if cost + lower_bound(task_mask) >= best_cost[0] - 1e-9:
            return
        if task_mask == problem.full_task_mask:
            if cost + 1e-9 < best_cost[0] or (abs(cost - best_cost[0]) <= 1e-9 and score < best_score[0]):
                best_cost[0] = cost
                best_score[0] = score
                best_chosen[0] = tuple(chosen)
            return

        missing = problem.full_task_mask & ~task_mask
        best_task = None
        best_options = None
        best_count = None
        for task_index in bit_indices(missing):
            options = []
            for cand in by_task.get(task_index, []):
                if task_mask & cand.task_mask:
                    continue
                courier_bit = 1 << cand.courier_idx
                if courier_mask & courier_bit:
                    continue
                options.append(cand)
                if len(options) >= 12:
                    break
            count = len(options)
            if count == 0:
                return
            if best_count is None or count < best_count:
                best_count = count
                best_task = task_index
                best_options = options
                if count == 1:
                    break

        for cand in best_options:
            cand_cost = candidate_risk_cost(cand, objective_penalty)
            new_cost = cost + cand_cost
            if new_cost >= best_cost[0] - 1e-9:
                continue
            dfs(
                task_mask | cand.task_mask,
                courier_mask | (1 << cand.courier_idx),
                new_cost,
                score + cand.score,
                chosen + (cand.idx,),
            )

    dfs(0, 0, 0.0, 0.0, ())

    if best_chosen[0] == tuple(incumbent.chosen):
        return incumbent
    candidate = SolutionState(list(best_chosen[0]), problem.full_task_mask, 0, best_score[0])
    courier_mask = 0
    task_mask = 0
    for idx in candidate.chosen:
        cand = problem.candidates[idx]
        task_mask |= cand.task_mask
        courier_mask |= 1 << cand.courier_idx
    candidate.task_mask = task_mask
    candidate.courier_mask = courier_mask
    if validate_solution(problem, candidate) and is_risk_better(problem, candidate, incumbent, objective_penalty):
        return candidate
    return incumbent


def min_cost_single_matching(problem, incumbent, objective_penalty):
    task_count = len(problem.task_to_bit)
    courier_count = len(problem.couriers)
    if task_count == 0 or courier_count < task_count:
        return incumbent

    source = 0
    task_offset = 1
    courier_offset = task_offset + task_count
    sink = courier_offset + courier_count
    node_count = sink + 1
    graph = [[] for _ in range(node_count)]

    def add_edge(u, v, cap, cost, cand_idx):
        graph[u].append([v, cap, cost, len(graph[v]), cand_idx])
        graph[v].append([u, 0, -cost, len(graph[u]) - 1, None])

    for task_idx in range(task_count):
        add_edge(source, task_offset + task_idx, 1, 0, None)
    for courier_idx in range(courier_count):
        add_edge(courier_offset + courier_idx, sink, 1, 0, None)

    for cand in problem.candidates:
        if len(cand.tasks) != 1:
            continue
        task_idx = next(bit_indices(cand.task_mask))
        cost = int(round(candidate_risk_cost(cand, objective_penalty) * 1000.0))
        add_edge(task_offset + task_idx, courier_offset + cand.courier_idx, 1, cost, cand.idx)

    flow = 0
    chosen = []
    potential = [0] * node_count

    while flow < task_count:
        dist = [10**30] * node_count
        prev_node = [-1] * node_count
        prev_edge = [-1] * node_count
        dist[source] = 0
        heap = [(0, source)]
        while heap:
            d, u = heapq.heappop(heap)
            if d != dist[u]:
                continue
            for edge_idx, edge in enumerate(graph[u]):
                if edge[1] <= 0:
                    continue
                v = edge[0]
                nd = d + edge[2] + potential[u] - potential[v]
                if nd < dist[v]:
                    dist[v] = nd
                    prev_node[v] = u
                    prev_edge[v] = edge_idx
                    heapq.heappush(heap, (nd, v))

        if dist[sink] >= 10**30:
            return incumbent

        for node in range(node_count):
            if dist[node] < 10**30:
                potential[node] += dist[node]

        v = sink
        path_candidate = None
        while v != source:
            u = prev_node[v]
            edge_idx = prev_edge[v]
            if u < 0 or edge_idx < 0:
                return incumbent
            edge = graph[u][edge_idx]
            if edge[4] is not None:
                path_candidate = edge[4]
            edge[1] -= 1
            graph[edge[0]][edge[3]][1] += 1
            v = u

        if path_candidate is not None:
            chosen.append(path_candidate)
        flow += 1

    if len(chosen) != task_count:
        return incumbent

    state = SolutionState()
    for idx in chosen:
        cand = problem.candidates[idx]
        if state.task_mask & cand.task_mask:
            return incumbent
        courier_bit = 1 << cand.courier_idx
        if state.courier_mask & courier_bit:
            return incumbent
        state.chosen.append(idx)
        state.task_mask |= cand.task_mask
        state.courier_mask |= courier_bit
        state.total_score += cand.score

    if validate_solution(problem, state) and is_risk_better(problem, state, incumbent, objective_penalty):
        return state
    return incumbent


def rebuild_risk_from_seed(problem, seed_state, ordered, drop_count, rng, penalty):
    chosen = list(seed_state.chosen)
    if not chosen:
        return complete_with_risk_singles(problem, greedy_build(problem, ordered), penalty)

    chosen.sort(key=lambda idx: candidate_risk_cost(problem.candidates[idx], penalty), reverse=True)
    pool = chosen[:max(drop_count * 3, drop_count)]
    dropped = set(rng.sample(pool, min(drop_count, len(pool))))

    state = SolutionState()
    for idx in seed_state.chosen:
        if idx in dropped:
            continue
        cand = problem.candidates[idx]
        if state.task_mask & cand.task_mask:
            continue
        courier_bit = 1 << cand.courier_idx
        if state.courier_mask & courier_bit:
            continue
        state.chosen.append(idx)
        state.task_mask |= cand.task_mask
        state.courier_mask |= courier_bit
        state.total_score += cand.score

    for cand in ordered:
        if state.task_mask & cand.task_mask:
            continue
        courier_bit = 1 << cand.courier_idx
        if state.courier_mask & courier_bit:
            continue
        state.chosen.append(cand.idx)
        state.task_mask |= cand.task_mask
        state.courier_mask |= courier_bit
        state.total_score += cand.score
        if state.task_mask == problem.full_task_mask:
            break

    return complete_with_risk_singles(problem, state, penalty)


def profile_objective_penalty(problem):
    if not problem.candidates:
        return 90.0
    task_count = len(problem.task_to_bit)
    courier_count = len(problem.couriers)
    avg_w = sum(c.willingness for c in problem.candidates) / float(len(problem.candidates))
    singles = [c.willingness for c in problem.candidates if len(c.tasks) == 1]
    avg_single_w = sum(singles) / float(len(singles)) if singles else avg_w
    scarcity = float(courier_count) / float(max(1, task_count))

    if task_count >= 25 and (avg_single_w < 0.40 or avg_w < 0.25):
        return 62.0
    if avg_single_w < 0.28 or avg_w < 0.18:
        return 240.0
    if avg_single_w < 0.38 or avg_w < 0.24:
        return 180.0
    if scarcity <= 1.25:
        return 115.0
    return 90.0


def legacy_low_profile_objective_penalty(problem):
    if not problem.candidates:
        return 90.0
    avg_w = sum(c.willingness for c in problem.candidates) / float(len(problem.candidates))
    singles = [c.willingness for c in problem.candidates if len(c.tasks) == 1]
    avg_single_w = sum(singles) / float(len(singles)) if singles else avg_w

    if avg_single_w < 0.28 or avg_w < 0.18:
        return 240.0
    if avg_single_w < 0.38 or avg_w < 0.24:
        return 180.0
    return 90.0


def is_low_willingness_profile(problem):
    if not problem.candidates:
        return False
    avg_w = sum(c.willingness for c in problem.candidates) / float(len(problem.candidates))
    singles = [c.willingness for c in problem.candidates if len(c.tasks) == 1]
    avg_single_w = sum(singles) / float(len(singles)) if singles else avg_w
    return avg_single_w < 0.40 or avg_w < 0.25


def is_scarce_courier_profile(problem):
    task_count = len(problem.task_to_bit)
    if task_count == 0:
        return False
    scarcity = float(len(problem.couriers)) / float(task_count)
    return scarcity <= 1.25 and not is_low_willingness_profile(problem)


def is_near_scarce_courier_profile(problem):
    task_count = len(problem.task_to_bit)
    if task_count < 35:
        return False
    scarcity = float(len(problem.couriers)) / float(task_count)
    return 1.25 < scarcity <= 1.70 and not is_low_willingness_profile(problem)


def quantile_sorted(values, numerator, denominator):
    if not values:
        return 0.0
    pos = int(round((len(values) - 1) * float(numerator) / float(denominator)))
    if pos < 0:
        pos = 0
    if pos >= len(values):
        pos = len(values) - 1
    return values[pos]


def is_high_noise_score_profile(problem):
    task_count = len(problem.task_to_bit)
    if task_count < 25:
        return False
    if is_low_willingness_profile(problem) or is_scarce_courier_profile(problem):
        return False
    single_scores = sorted(c.score for c in problem.candidates if len(c.tasks) == 1)
    if len(single_scores) < task_count * 5:
        return False
    p10 = quantile_sorted(single_scores, 1, 10)
    p25 = quantile_sorted(single_scores, 1, 4)
    return single_scores[0] <= 2.0 and p10 <= 8.0 and p25 <= 22.0


def solve_risk_adjusted_problem(problem, objective_penalty_override=None, deadline_override=None):
    if not problem.candidates:
        return SolutionState()

    deadline = deadline_override
    if deadline is None:
        deadline = time.perf_counter() + time_budget(problem)
    if objective_penalty_override is None:
        objective_penalty = profile_objective_penalty(problem)
    else:
        objective_penalty = objective_penalty_override
    penalties = [objective_penalty, 90.0, 70.0, 110.0, 50.0, 130.0, 160.0, 200.0]
    best = None

    for penalty in penalties:
        key_fns = [
            lambda c, p=penalty: (candidate_risk_cost(c, p) / len(c.tasks), candidate_risk_cost(c, p), c.score),
            lambda c, p=penalty: (candidate_risk_cost(c, p), -len(c.tasks), c.score),
            lambda c, p=penalty: (-len(c.tasks), candidate_risk_cost(c, p) / len(c.tasks), c.score),
            lambda c, p=penalty: (len(c.tasks), candidate_risk_cost(c, p), c.score),
        ]
        for key_fn in key_fns:
            ordered = sorted(problem.candidates, key=key_fn)
            state = complete_with_risk_singles(problem, greedy_build(problem, ordered), penalty)
            if time.perf_counter() < deadline:
                state = local_same_task_risk_improve(problem, state, penalty, min(deadline, time.perf_counter() + 0.04))
            if is_risk_better(problem, state, best, objective_penalty):
                best = state
            if time.perf_counter() >= deadline:
                return best

    if best is not None and time.perf_counter() < deadline:
        best = local_reconstruct_risk(problem, best, objective_penalty, deadline)

    if best is not None and time.perf_counter() < deadline:
        rng = random.Random(907)
        risk_orders = [
            sorted(problem.candidates, key=lambda c, p=objective_penalty: (candidate_risk_cost(c, p) / len(c.tasks), candidate_risk_cost(c, p), c.score)),
            sorted(problem.candidates, key=lambda c, p=objective_penalty: (candidate_risk_cost(c, p), -len(c.tasks), c.score)),
            sorted(problem.candidates, key=lambda c, p=objective_penalty: (-len(c.tasks), candidate_risk_cost(c, p) / len(c.tasks), c.score)),
        ]
        iteration = 0
        beam_reserve = 0.55 if len(problem.task_to_bit) >= 25 else 0.25
        rebuild_deadline = max(time.perf_counter(), deadline - beam_reserve)
        while time.perf_counter() < rebuild_deadline:
            drop_count = 1 + (iteration % max(1, min(6, len(best.chosen))))
            ordered = risk_orders[iteration % len(risk_orders)]
            state = rebuild_risk_from_seed(problem, best, ordered, drop_count, rng, objective_penalty)
            if time.perf_counter() < rebuild_deadline:
                state = local_same_task_risk_improve(problem, state, objective_penalty, min(rebuild_deadline, time.perf_counter() + 0.02))
            if is_risk_better(problem, state, best, objective_penalty):
                best = state
            iteration += 1

    if best is not None and time.perf_counter() < deadline:
        best = beam_search_risk(problem, best, objective_penalty, deadline)
    if best is not None and time.perf_counter() < deadline:
        best = restricted_exact_search(problem, best, objective_penalty, deadline)
    if best is not None:
        best = min_cost_single_matching(problem, best, objective_penalty)
    return best


def solve_accepted_base_problem(problem, objective_penalty, deadline):
    if not problem.candidates:
        return SolutionState()

    penalties = [objective_penalty, 72.0, 90.0, 60.0, 110.0, 130.0]
    best = None

    for penalty in penalties:
        key_fns = [
            lambda c, p=penalty: (candidate_accepted_base_cost(c, p) / len(c.tasks), candidate_accepted_base_cost(c, p), c.score),
            lambda c, p=penalty: (candidate_accepted_base_cost(c, p), -len(c.tasks), c.score),
            lambda c, p=penalty: (-len(c.tasks), candidate_accepted_base_cost(c, p) / len(c.tasks), c.score),
            lambda c, p=penalty: (len(c.tasks), candidate_accepted_base_cost(c, p), c.score),
        ]
        for key_fn in key_fns:
            ordered = sorted(problem.candidates, key=key_fn)
            state = complete_with_accepted_base_singles(problem, greedy_build(problem, ordered), penalty)
            if time.perf_counter() < deadline:
                state = local_same_task_accepted_base_improve(problem, state, penalty, min(deadline, time.perf_counter() + 0.03))
            if validate_solution(problem, state):
                if best is None:
                    best = state
                else:
                    current_value = state_accepted_base_cost(problem, state, objective_penalty)
                    best_value = state_accepted_base_cost(problem, best, objective_penalty)
                    if current_value + 1e-9 < best_value or (
                        abs(current_value - best_value) <= 1e-9 and state.total_score < best.total_score
                    ):
                        best = state
            if time.perf_counter() >= deadline:
                return best

    return best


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


def add_to_prob_state(problem, state, cand):
    state.chosen.append(cand.idx)
    state.courier_mask |= 1 << cand.courier_idx
    state.total_score += cand.score
    bit = 1
    task_index = 0
    mask = cand.task_mask
    factor = 1.0 - cand.willingness
    while mask:
        if mask & bit:
            state.reject_prob[task_index] *= factor
            mask &= ~bit
        bit <<= 1
        task_index += 1


def prob_objective(state, penalty):
    return state.total_score + penalty * sum(state.reject_prob)


def prob_duplicate_task_count(problem, state):
    counts = [0] * len(problem.task_to_bit)
    for idx in state.chosen:
        for task_index in bit_indices(problem.candidates[idx].task_mask):
            counts[task_index] += 1
    return sum(count - 1 for count in counts if count > 1)


def prob_covered_mask(problem, state):
    return covered_mask_from_chosen(problem, state.chosen)


def make_prob_state(problem, chosen):
    state = ProbState(len(problem.task_to_bit))
    seen = set()
    for idx in chosen:
        if idx in seen:
            continue
        cand = problem.candidates[idx]
        if state.courier_mask & (1 << cand.courier_idx):
            continue
        add_to_prob_state(problem, state, cand)
        seen.add(idx)
    return state


def covered_mask_from_chosen(problem, chosen):
    mask = 0
    for idx in chosen:
        mask |= problem.candidates[idx].task_mask
    return mask


def complete_prob_coverage(problem, state):
    selected = set(state.chosen)
    covered = covered_mask_from_chosen(problem, state.chosen)
    while covered != problem.full_task_mask:
        missing = problem.full_task_mask & ~covered
        best = None
        best_key = None
        for cand in problem.candidates:
            if cand.idx in selected:
                continue
            if state.courier_mask & (1 << cand.courier_idx):
                continue
            new_bits = cand.task_mask & missing
            if not new_bits:
                continue
            key = (-popcount(new_bits), cand.score / popcount(new_bits), -cand.willingness, cand.score)
            if best is None or key < best_key:
                best = cand
                best_key = key
        if best is None:
            break
        add_to_prob_state(problem, state, best)
        selected.add(best.idx)
        covered |= best.task_mask
    return state


def prune_prob_state(problem, state, penalty, deadline):
    changed = True
    while changed and time.perf_counter() < deadline:
        changed = False
        current_value = prob_objective(state, penalty)
        for idx in list(state.chosen):
            if time.perf_counter() >= deadline:
                break
            trial_chosen = [x for x in state.chosen if x != idx]
            if covered_mask_from_chosen(problem, trial_chosen) != problem.full_task_mask:
                continue
            trial = make_prob_state(problem, trial_chosen)
            value = prob_objective(trial, penalty)
            if value + 1e-9 < current_value:
                state = trial
                changed = True
                break
    return state


def positive_marginal_search(problem, seed_chosen, penalty, deadline):
    state = make_prob_state(problem, seed_chosen)
    selected = set(state.chosen)
    min_gain = 1e-7

    while time.perf_counter() < deadline:
        best = None
        best_gain = min_gain
        for cand in problem.candidates:
            if cand.idx in selected:
                continue
            if state.courier_mask & (1 << cand.courier_idx):
                continue

            q_sum = 0.0
            mask = cand.task_mask
            bit = 1
            task_index = 0
            while mask:
                if mask & bit:
                    q_sum += state.reject_prob[task_index]
                    mask &= ~bit
                bit <<= 1
                task_index += 1
            gain = penalty * cand.willingness * q_sum - cand.score
            if gain > best_gain:
                best_gain = gain
                best = cand

        if best is None:
            break
        add_to_prob_state(problem, state, best)
        selected.add(best.idx)

    return complete_prob_coverage(problem, state)


def solve_probabilistic(problem, deterministic_state):
    deadline = time.perf_counter() + time_budget(problem)
    penalties = [80.0, 70.0, 50.0, 90.0, 100.0, 120.0, 150.0]
    seeds = [[], deterministic_state.chosen]
    best = None
    best_value = None

    for seed in seeds:
        for penalty in penalties:
            if time.perf_counter() >= deadline:
                break
            state = positive_marginal_search(problem, seed, penalty, deadline)
            if prob_covered_mask(problem, state) != problem.full_task_mask:
                continue
            value = prob_objective(state, 90.0)
            if best is None or value < best_value:
                best = state
                best_value = value

    if best is not None and time.perf_counter() < deadline:
        best = prune_prob_state(problem, best, 90.0, min(deadline, time.perf_counter() + 0.15))
    return best


def solve_low_willingness_probabilistic(problem, deterministic_state):
    deadline = time.perf_counter() + time_budget(problem)
    penalties = [80.0, 90.0]
    best = None
    best_value = None

    for penalty in penalties:
        if time.perf_counter() >= deadline:
            break
        state = positive_marginal_search(problem, deterministic_state.chosen, penalty, deadline)
        if prob_covered_mask(problem, state) != problem.full_task_mask:
            continue
        value = prob_objective(state, 90.0)
        if best is None or value < best_value:
            best = state
            best_value = value

    if best is not None and time.perf_counter() < deadline:
        best = prune_prob_state(problem, best, 90.0, min(deadline, time.perf_counter() + 0.08))
    if best is not None and time.perf_counter() < deadline:
        best = low_tail_risk_overlap(problem, best, min(deadline, time.perf_counter() + 0.15))
    return best


def low_same_task_swap_repair(problem, prob_state, penalty, deadline):
    if len(problem.task_to_bit) < 25:
        return prob_state

    candidates_by_key = {}
    for cand in problem.candidates:
        candidates_by_key.setdefault(cand.task_key, []).append(cand)

    state = prob_state
    selected = set(state.chosen)
    swaps = 0
    max_swaps = 12

    while swaps < max_swaps and time.perf_counter() < deadline:
        best_old = None
        best_new = None
        best_delta = 0.0
        best_delta_score = 0.0
        best_factor = 1.0
        used_mask = state.courier_mask

        for old_idx in list(state.chosen):
            old = problem.candidates[old_idx]
            old_reject_factor = 1.0 - old.willingness
            if old_reject_factor <= 1e-9:
                continue
            used_without_old = used_mask & ~(1 << old.courier_idx)
            for cand in candidates_by_key.get(old.task_key, ()):
                if cand.idx in selected:
                    continue
                if used_without_old & (1 << cand.courier_idx):
                    continue

                delta_score = cand.score - old.score
                delta_reject = 0.0
                for task_index in bit_indices(old.task_mask):
                    delta_reject += state.reject_prob[task_index] * (old.willingness - cand.willingness) / old_reject_factor

                if delta_score + 90.0 * delta_reject > 1e-9:
                    continue

                delta = delta_score + penalty * delta_reject
                if delta < best_delta - 1e-9:
                    best_delta = delta
                    best_old = old
                    best_new = cand
                    best_delta_score = delta_score
                    best_factor = (1.0 - cand.willingness) / old_reject_factor

        if best_old is None:
            break

        for pos, idx in enumerate(state.chosen):
            if idx == best_old.idx:
                state.chosen[pos] = best_new.idx
                break
        selected.remove(best_old.idx)
        selected.add(best_new.idx)
        state.courier_mask &= ~(1 << best_old.courier_idx)
        state.courier_mask |= 1 << best_new.courier_idx
        state.total_score += best_delta_score
        for task_index in bit_indices(best_old.task_mask):
            state.reject_prob[task_index] *= best_factor
        swaps += 1

    return state


def solve_low_willingness_overlap_variant(problem, deterministic_state, max_extra_cap, marginal_penalty, swap_penalty, deadline):
    state = make_prob_state(problem, deterministic_state.chosen)
    if prob_covered_mask(problem, state) != problem.full_task_mask:
        return None
    selected = set(state.chosen)
    extra_by_task = [0] * len(problem.task_to_bit)
    max_add = min(max_extra_cap, max(0, len(problem.couriers) - len(deterministic_state.chosen)))
    added = 0

    while added < max_add and time.perf_counter() < deadline:
        best = None
        best_gain = 0.0
        for cand in problem.candidates:
            if cand.idx in selected:
                continue
            if state.courier_mask & (1 << cand.courier_idx):
                continue
            blocked = False
            q_sum = 0.0
            for task_index in bit_indices(cand.task_mask):
                if extra_by_task[task_index] >= 1:
                    blocked = True
                    break
                q_sum += state.reject_prob[task_index]
            if blocked:
                continue
            gain = marginal_penalty * cand.willingness * q_sum - cand.score
            if gain > best_gain:
                best_gain = gain
                best = cand
        if best is None:
            break
        add_to_prob_state(problem, state, best)
        selected.add(best.idx)
        for task_index in bit_indices(best.task_mask):
            extra_by_task[task_index] += 1
        added += 1

    if added == 0:
        return None
    if swap_penalty is not None and time.perf_counter() < deadline:
        state = low_same_task_swap_repair(problem, state, swap_penalty, deadline)
    return state


def solve_low_willingness_mid_overlap(problem, deterministic_state):
    deadline = time.perf_counter() + time_budget(problem)
    return solve_low_willingness_overlap_variant(problem, deterministic_state, 26, 90.0, 140.0, deadline)


def accepted_min_prob_objective(problem, state, penalty):
    offers_by_task = [[] for _ in range(len(problem.task_to_bit))]
    for idx in state.chosen:
        cand = problem.candidates[idx]
        unit_score = cand.score / float(len(cand.tasks))
        for task_index in bit_indices(cand.task_mask):
            offers_by_task[task_index].append((unit_score, cand.willingness))
    total = 0.0
    for offers in offers_by_task:
        total += accepted_min_task_value(offers, penalty)
    return total


def prob_group_count(problem, state):
    seen = set()
    for idx in state.chosen:
        seen.add(problem.candidates[idx].task_key)
    return len(seen)


def low_portfolio_objective(problem, state):
    task_count = len(problem.task_to_bit)
    missing = task_count - popcount(prob_covered_mask(problem, state))
    if missing > 0:
        return 1000000000.0 + 1000000.0 * missing
    duplicate_tasks = prob_duplicate_task_count(problem, state)
    extra_groups = max(0, prob_group_count(problem, state) - task_count)
    return accepted_min_prob_objective(problem, state, 72.0) + 0.8 * duplicate_tasks + 0.25 * extra_groups


def solve_low_accepted_min_overlap(problem, deterministic_state, penalty, max_extra_cap, per_task_cap, deadline):
    task_count = len(problem.task_to_bit)
    if task_count == 0:
        return None

    state = make_prob_state(problem, deterministic_state.chosen)
    if prob_covered_mask(problem, state) != problem.full_task_mask:
        return None

    selected = set(state.chosen)
    extra_by_task = [0] * task_count
    max_add = min(max_extra_cap, max(0, len(problem.couriers) - len(deterministic_state.chosen)))
    offers_by_task = [[] for _ in range(task_count)]
    for idx in state.chosen:
        cand = problem.candidates[idx]
        unit_score = cand.score / float(len(cand.tasks))
        for task_index in bit_indices(cand.task_mask):
            offers_by_task[task_index].append((unit_score, cand.willingness))
    task_values = [accepted_min_task_value(offers, penalty) for offers in offers_by_task]

    pool = [cand for cand in problem.candidates if len(cand.tasks) == 1]
    added = 0
    while added < max_add and time.perf_counter() < deadline:
        best = None
        best_gain = 0.0
        best_updates = None
        for cand in pool:
            if cand.idx in selected:
                continue
            if state.courier_mask & (1 << cand.courier_idx):
                continue
            unit_score = cand.score / float(len(cand.tasks))
            updates = []
            gain = 0.0
            blocked = False
            for task_index in bit_indices(cand.task_mask):
                if extra_by_task[task_index] >= per_task_cap:
                    blocked = True
                    break
                new_value = accepted_min_task_value(offers_by_task[task_index] + [(unit_score, cand.willingness)], penalty)
                gain += task_values[task_index] - new_value
                updates.append((task_index, new_value))
            if blocked:
                continue
            if gain > best_gain + 1e-9:
                best_gain = gain
                best = cand
                best_updates = updates

        if best is None:
            break
        add_to_prob_state(problem, state, best)
        selected.add(best.idx)
        unit_score = best.score / float(len(best.tasks))
        for task_index, new_value in best_updates:
            offers_by_task[task_index].append((unit_score, best.willingness))
            task_values[task_index] = new_value
            extra_by_task[task_index] += 1
        added += 1

    if added == 0:
        return None
    return state


def solve_low_accepted_min_bundle_overlap(problem, deterministic_state, penalty, max_extra_cap, per_task_cap, max_bundle_add, deadline):
    task_count = len(problem.task_to_bit)
    if task_count == 0:
        return None

    state = make_prob_state(problem, deterministic_state.chosen)
    if prob_covered_mask(problem, state) != problem.full_task_mask:
        return None

    selected = set(state.chosen)
    extra_by_task = [0] * task_count
    max_add = min(max_extra_cap, max(0, len(problem.couriers) - len(deterministic_state.chosen)))
    offers_by_task = [[] for _ in range(task_count)]
    for idx in state.chosen:
        cand = problem.candidates[idx]
        unit_score = cand.score / float(len(cand.tasks))
        for task_index in bit_indices(cand.task_mask):
            offers_by_task[task_index].append((unit_score, cand.willingness))
    task_values = [accepted_min_task_value(offers, penalty) for offers in offers_by_task]

    pool = [cand for cand in problem.candidates if len(cand.tasks) <= 2]
    added = 0
    bundle_added = 0
    while added < max_add and time.perf_counter() < deadline:
        best = None
        best_gain = 0.0
        best_updates = None
        for cand in pool:
            if cand.idx in selected:
                continue
            if state.courier_mask & (1 << cand.courier_idx):
                continue
            is_bundle = len(cand.tasks) > 1
            if is_bundle and bundle_added >= max_bundle_add:
                continue

            unit_score = cand.score / float(len(cand.tasks))
            updates = []
            gain = 0.0
            blocked = False
            for task_index in bit_indices(cand.task_mask):
                if extra_by_task[task_index] >= per_task_cap:
                    blocked = True
                    break
                new_value = accepted_min_task_value(offers_by_task[task_index] + [(unit_score, cand.willingness)], penalty)
                gain += task_values[task_index] - new_value
                updates.append((task_index, new_value))
            if blocked:
                continue
            if gain > best_gain + 1e-9:
                best_gain = gain
                best = cand
                best_updates = updates

        if best is None:
            break
        add_to_prob_state(problem, state, best)
        selected.add(best.idx)
        unit_score = best.score / float(len(best.tasks))
        for task_index, new_value in best_updates:
            offers_by_task[task_index].append((unit_score, best.willingness))
            task_values[task_index] = new_value
            extra_by_task[task_index] += 1
        if len(best.tasks) > 1:
            bundle_added += 1
        added += 1

    if added == 0 or bundle_added == 0:
        return None
    return state


def choose_low_portfolio_state(problem, states):
    best = None
    best_key = None
    for state in states:
        if state is None or not validate_prob_solution(problem, state):
            continue
        key = (
            low_portfolio_objective(problem, state),
            sum(state.reject_prob),
            prob_duplicate_task_count(problem, state),
            state.total_score,
        )
        if best is None or key < best_key:
            best = state
            best_key = key
    return best


def low_tail_selective_deep_overlap(problem, seed_state, max_add, marginal_penalty, deadline):
    state = make_prob_state(problem, seed_state.chosen)
    if prob_covered_mask(problem, state) != problem.full_task_mask:
        return None

    selected = set(state.chosen)
    added_by_task = [0] * len(problem.task_to_bit)
    added = 0

    while added < max_add and time.perf_counter() < deadline:
        high_risk_tasks = set(
            sorted(range(len(state.reject_prob)), key=lambda i: state.reject_prob[i], reverse=True)[:10]
        )
        best = None
        best_gain = 0.0
        best_reduction = 0.0

        for cand in problem.candidates:
            if len(cand.tasks) != 1:
                continue
            if cand.idx in selected:
                continue
            if state.courier_mask & (1 << cand.courier_idx):
                continue
            task_index = next(bit_indices(cand.task_mask))
            if task_index not in high_risk_tasks:
                continue
            if added_by_task[task_index] >= 1:
                continue

            reduction = state.reject_prob[task_index] * cand.willingness
            if reduction <= 1e-9:
                continue
            # Use a harder per-candidate guard than the selection penalty so one
            # expensive tail add cannot dominate the platform score.
            if cand.score / reduction > 122.0:
                continue
            gain = marginal_penalty * reduction - cand.score
            if gain > best_gain:
                best_gain = gain
                best = cand
                best_reduction = reduction

        if best is None or best_reduction <= 0.0:
            break

        add_to_prob_state(problem, state, best)
        selected.add(best.idx)
        task_index = next(bit_indices(best.task_mask))
        added_by_task[task_index] += 1
        added += 1

    return state if added > 0 else None


def choose_low_tail_deep_state(problem, states, deadline):
    best = choose_low_portfolio_state(problem, states)
    if best is None:
        return None

    variants = [best]
    for max_add, penalty in ((3, 115.0), (4, 125.0)):
        if time.perf_counter() >= deadline:
            break
        state = low_tail_selective_deep_overlap(
            problem,
            best,
            max_add,
            penalty,
            min(deadline, time.perf_counter() + 0.18),
        )
        if state is not None and validate_prob_solution(problem, state):
            variants.append(state)

    best_value = low_portfolio_objective(problem, best)
    best_reject = sum(best.reject_prob)
    best_score = best.total_score
    chosen = best
    chosen_key = (best_value, best_reject, best.total_score)

    for state in variants[1:]:
        value = low_portfolio_objective(problem, state)
        reject_reduction = best_reject - sum(state.reject_prob)
        score_cost = state.total_score - best_score
        if reject_reduction <= 0.0 or score_cost <= 0.0:
            continue
        cost_per_reject = score_cost / reject_reduction
        if cost_per_reject > 122.0:
            continue
        if score_cost > 150.0:
            continue

        # Platform feedback says low willingness values reject reduction above
        # p72, but v60 showed that deep overlap must stay tightly capped.
        if value <= best_value + 70.0 and reject_reduction >= 0.35:
            key = (cost_per_reject, value, state.total_score)
            if chosen is best or key < chosen_key:
                chosen = state
                chosen_key = key

    return chosen


def solve_low_willingness_portfolio(problem, deterministic_state, solve_started):
    deadline = solve_started + 8.8
    states = [make_prob_state(problem, deterministic_state.chosen)]

    if time.perf_counter() < deadline:
        states.append(
            solve_low_willingness_overlap_variant(
                problem,
                deterministic_state,
                26,
                90.0,
                140.0,
                min(deadline, time.perf_counter() + 0.9),
            )
        )
    if time.perf_counter() < deadline:
        states.append(
            solve_low_willingness_overlap_variant(
                problem,
                deterministic_state,
                22,
                90.0,
                140.0,
                min(deadline, time.perf_counter() + 0.65),
            )
        )
    if time.perf_counter() < deadline:
        states.append(
            solve_low_accepted_min_overlap(
                problem,
                deterministic_state,
                72.0,
                32,
                1,
                min(deadline, time.perf_counter() + 0.9),
            )
        )
    if time.perf_counter() < deadline:
        states.append(
            solve_low_accepted_min_overlap(
                problem,
                deterministic_state,
                90.0,
                32,
                1,
                min(deadline, time.perf_counter() + 0.7),
            )
        )

    accepted_base_deadline = min(deadline, time.perf_counter() + 0.9)
    if time.perf_counter() < accepted_base_deadline:
        accepted_base = solve_accepted_base_problem(problem, 72.0, accepted_base_deadline)
        if accepted_base is not None and validate_solution(problem, accepted_base):
            states.append(make_prob_state(problem, accepted_base.chosen))
            if time.perf_counter() < deadline:
                states.append(
                    solve_low_accepted_min_overlap(
                        problem,
                        accepted_base,
                        72.0,
                        32,
                        1,
                        min(deadline, time.perf_counter() + 0.65),
                    )
                )
            if time.perf_counter() < deadline:
                states.append(
                    solve_low_accepted_min_overlap(
                        problem,
                        accepted_base,
                        90.0,
                        32,
                        1,
                        min(deadline, time.perf_counter() + 0.45),
                    )
                )

    legacy_deadline = min(deadline, time.perf_counter() + 1.35)
    if time.perf_counter() < legacy_deadline:
        legacy_penalty = legacy_low_profile_objective_penalty(problem)
        legacy_base = solve_risk_adjusted_problem(problem, legacy_penalty, legacy_deadline)
        if validate_solution(problem, legacy_base):
            legacy_state = make_prob_state(problem, legacy_base.chosen)
            states.append(legacy_state)
            if time.perf_counter() < deadline:
                states.append(
                    solve_low_willingness_overlap_variant(
                        problem,
                        legacy_base,
                        26,
                        90.0,
                        140.0,
                        min(deadline, time.perf_counter() + 0.8),
                    )
                )
            if time.perf_counter() < deadline:
                states.append(
                    solve_low_accepted_min_overlap(
                        problem,
                        legacy_base,
                        72.0,
                        32,
                        1,
                        min(deadline, time.perf_counter() + 0.7),
                    )
                )

    return choose_low_tail_deep_state(problem, states, min(deadline, time.perf_counter() + 0.45))


def low_tail_risk_overlap(problem, prob_state, deadline):
    state = make_prob_state(problem, prob_state.chosen)
    selected = set(state.chosen)
    added = 0
    while added < 2 and time.perf_counter() < deadline:
        high_risk_tasks = set(sorted(range(len(state.reject_prob)), key=lambda i: state.reject_prob[i], reverse=True)[:20])
        best = None
        best_gain = 0.0
        for cand in problem.candidates:
            if cand.idx in selected:
                continue
            if state.courier_mask & (1 << cand.courier_idx):
                continue
            q_sum = 0.0
            for task_index in bit_indices(cand.task_mask):
                if task_index in high_risk_tasks:
                    q_sum += state.reject_prob[task_index]
            if q_sum <= 0.0:
                continue
            gain = 90.0 * cand.willingness * q_sum - cand.score
            if gain > best_gain:
                best_gain = gain
                best = cand
        if best is None:
            break
        add_to_prob_state(problem, state, best)
        selected.add(best.idx)
        added += 1
    return state


def solve_scarce_bundle_overlap_repair(problem, deterministic_state, duplicate_penalty=10.0):
    task_count = len(problem.task_to_bit)
    if task_count == 0 or prob_covered_mask(problem, make_prob_state(problem, deterministic_state.chosen)) != problem.full_task_mask:
        return None

    deadline = time.perf_counter() + 0.85
    penalty = 115.0
    base_prob = make_prob_state(problem, deterministic_state.chosen)
    base_value = prob_objective(base_prob, penalty) + duplicate_penalty * prob_duplicate_task_count(problem, base_prob)

    selected = list(deterministic_state.chosen)
    selected_set = set(selected)
    selected_singles = []
    for pos, idx in enumerate(selected):
        cand = problem.candidates[idx]
        if len(cand.tasks) == 1:
            selected_singles.append((pos, cand))
    if len(selected_singles) < 2:
        return None

    selected_singles.sort(key=lambda item: (candidate_risk_cost(item[1], penalty), item[1].score), reverse=True)
    anchor_singles = selected_singles[:28]

    bundles_by_mask = {}
    singles_by_task = {}
    for cand in problem.candidates:
        if len(cand.tasks) == 2:
            bundles_by_mask.setdefault(cand.task_mask, []).append(cand)
        elif len(cand.tasks) == 1:
            task_index = next(bit_indices(cand.task_mask))
            singles_by_task.setdefault(task_index, []).append(cand)

    for mask in bundles_by_mask:
        bundles_by_mask[mask].sort(key=lambda c: (candidate_risk_cost(c, penalty), c.score))
        bundles_by_mask[mask] = bundles_by_mask[mask][:8]

    extra_candidates = []
    for task_index in singles_by_task:
        group = singles_by_task[task_index]
        group.sort(key=lambda c: (c.score - 45.0 * c.willingness, candidate_risk_cost(c, penalty), c.score))
        extra_candidates.extend(group[:8])

    best_state = None
    best_value = base_value

    seen_pairs = set()
    for left_i in range(len(anchor_singles)):
        if time.perf_counter() >= deadline:
            break
        left_pos, left = anchor_singles[left_i]
        for right_i in range(len(selected_singles)):
            if time.perf_counter() >= deadline:
                break
            right_pos, right = selected_singles[right_i]
            if left_pos == right_pos:
                continue
            pair_key = (left_pos, right_pos) if left_pos < right_pos else (right_pos, left_pos)
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)
            union_mask = left.task_mask | right.task_mask
            if popcount(union_mask) != 2:
                continue
            bundles = bundles_by_mask.get(union_mask)
            if not bundles:
                continue

            remaining_courier_mask = deterministic_state.courier_mask
            remaining_courier_mask &= ~(1 << left.courier_idx)
            remaining_courier_mask &= ~(1 << right.courier_idx)
            remaining_chosen = []
            for pos, idx in enumerate(selected):
                if pos != left_pos and pos != right_pos:
                    remaining_chosen.append(idx)

            for bundle in bundles:
                if time.perf_counter() >= deadline:
                    break
                if remaining_courier_mask & (1 << bundle.courier_idx):
                    continue
                chosen = remaining_chosen + [bundle.idx]
                state = make_prob_state(problem, chosen)
                if len(state.chosen) != len(chosen):
                    continue
                if prob_covered_mask(problem, state) == problem.full_task_mask:
                    value = prob_objective(state, penalty) + duplicate_penalty * prob_duplicate_task_count(problem, state)
                    if value + 1e-9 < best_value:
                        best_value = value
                        best_state = state

                best_extra = None
                best_extra_gain = 0.0
                for extra in extra_candidates:
                    if extra.idx in selected_set or extra.idx == bundle.idx:
                        continue
                    if state.courier_mask & (1 << extra.courier_idx):
                        continue
                    task_index = next(bit_indices(extra.task_mask))
                    gain = penalty * extra.willingness * state.reject_prob[task_index] - extra.score
                    if gain > best_extra_gain:
                        best_extra_gain = gain
                        best_extra = extra

                if best_extra is not None and best_extra_gain > 0.0:
                    trial = make_prob_state(problem, chosen + [best_extra.idx])
                    if prob_covered_mask(problem, trial) != problem.full_task_mask:
                        continue
                    value = prob_objective(trial, penalty) + duplicate_penalty * prob_duplicate_task_count(problem, trial)
                    if value + 1e-9 < best_value:
                        best_value = value
                        best_state = trial

    if best_state is not None and validate_prob_solution(problem, best_state):
        return best_state
    return None


def solve_scarce_with_task_drop(problem, deterministic_state, deadline):
    """
    Scarce profile: try omitting high expected-cost tasks when serving them is
    worse than paying the direct rejection penalty. Returned states may be
    partial-cover states.
    """
    task_count = len(problem.task_to_bit)
    if task_count == 0:
        return None

    penalty = 90.0
    base_state = make_prob_state(problem, deterministic_state.chosen)
    if prob_covered_mask(problem, base_state) != problem.full_task_mask:
        return None

    offers_by_task = [[] for _ in range(task_count)]
    for idx in base_state.chosen:
        cand = problem.candidates[idx]
        unit_score = cand.score / float(len(cand.tasks))
        for task_index in bit_indices(cand.task_mask):
            offers_by_task[task_index].append((unit_score, cand.willingness))

    task_costs = []
    for task_index in range(task_count):
        cost = accepted_min_task_value(offers_by_task[task_index], penalty)
        task_costs.append((cost, task_index))
    task_costs.sort(reverse=True)

    best_state = base_state
    best_value = accepted_min_prob_objective(problem, base_state, penalty)
    dropped = set()

    for cost, task_index in task_costs:
        if time.perf_counter() >= deadline:
            break
        if cost <= penalty * 1.05:
            continue

        trial_dropped = set(dropped)
        trial_dropped.add(task_index)
        drop_mask = 0
        for dropped_task in trial_dropped:
            drop_mask |= 1 << dropped_task

        trial_chosen = []
        for idx in base_state.chosen:
            cand = problem.candidates[idx]
            if cand.task_mask & drop_mask:
                continue
            trial_chosen.append(idx)

        trial_state = make_prob_state(problem, trial_chosen)
        trial_value = accepted_min_prob_objective(problem, trial_state, penalty)
        if trial_value + 1e-6 < best_value:
            best_value = trial_value
            best_state = trial_state
            dropped = trial_dropped

    return best_state if best_state is not base_state else None


def solution_state_from_prob(problem, prob_state):
    return SolutionState(list(prob_state.chosen), prob_covered_mask(problem, prob_state), prob_state.courier_mask, prob_state.total_score)


def solve_large_scarce_iterative_bundle_repair(problem, deterministic_state, duplicate_penalty=5.0):
    task_count = len(problem.task_to_bit)
    if task_count < 25:
        return None

    current = solve_scarce_bundle_overlap_repair(problem, deterministic_state, duplicate_penalty)
    if current is None:
        return None

    rounds = 1
    while rounds < 3:
        seed = solution_state_from_prob(problem, current)
        candidate = solve_scarce_bundle_overlap_repair(problem, seed, duplicate_penalty)
        if candidate is None:
            break
        current_value = prob_objective(current, 115.0) + duplicate_penalty * prob_duplicate_task_count(problem, current)
        candidate_value = prob_objective(candidate, 115.0) + duplicate_penalty * prob_duplicate_task_count(problem, candidate)
        if candidate_value + 1e-9 >= current_value:
            break
        current = candidate
        rounds += 1
    return current


def scarce_portfolio_value(problem, state):
    return (
        prob_objective(state, 90.0)
        + 5.0 * prob_duplicate_task_count(problem, state)
        + 0.15 * max(0, len(problem.task_to_bit) - prob_group_count(problem, state))
    )


def scarce_expand_neighborhood_mask(problem, chosen, mask, max_tasks):
    changed = True
    while changed:
        changed = False
        for idx in chosen:
            cand_mask = problem.candidates[idx].task_mask
            if cand_mask & mask and (cand_mask | mask) != mask:
                expanded = mask | cand_mask
                if popcount(expanded) <= max_tasks:
                    mask = expanded
                    changed = True
    return mask


def scarce_lns_neighborhood_masks(problem, state):
    task_count = len(problem.task_to_bit)
    if task_count == 0:
        return []

    offers_by_task = [[] for _ in range(task_count)]
    for idx in state.chosen:
        cand = problem.candidates[idx]
        unit_score = cand.score / float(len(cand.tasks))
        for task_index in bit_indices(cand.task_mask):
            offers_by_task[task_index].append((unit_score, cand.willingness))

    task_order = sorted(
        range(task_count),
        key=lambda task_index: (
            state.reject_prob[task_index],
            accepted_min_task_value(offers_by_task[task_index], 90.0),
        ),
        reverse=True,
    )

    raw_masks = []
    for size in (6, 8):
        limit = min(len(task_order), 12)
        for start in range(0, max(1, limit - size + 1), 2):
            mask = 0
            for task_index in task_order[start:start + size]:
                mask |= 1 << task_index
            raw_masks.append(mask)

    selected = []
    for idx in state.chosen:
        cand = problem.candidates[idx]
        selected.append((candidate_risk_cost(cand, 115.0), cand.score, cand.task_mask))
    selected.sort(reverse=True)
    for start in range(0, min(12, len(selected)), 3):
        mask = 0
        for _, _, cand_mask in selected[start:start + 5]:
            mask |= cand_mask
        raw_masks.append(mask)

    masks = []
    seen = set()
    for mask in raw_masks:
        if mask == 0:
            continue
        expanded = scarce_expand_neighborhood_mask(problem, state.chosen, mask, 9)
        task_size = popcount(expanded)
        if task_size < 3 or task_size > 9:
            continue
        if expanded in seen:
            continue
        seen.add(expanded)
        masks.append(expanded)
        if len(masks) >= 14:
            break
    return masks


def scarce_local_set_partition(problem, base_state, neighborhood_mask, deadline):
    outside_chosen = []
    outside_courier_mask = 0
    for idx in base_state.chosen:
        cand = problem.candidates[idx]
        if cand.task_mask & neighborhood_mask:
            continue
        outside_chosen.append(idx)
        outside_courier_mask |= 1 << cand.courier_idx

    candidate_pool_by_mask = {}
    for cand in problem.candidates:
        if cand.task_mask == 0:
            continue
        if cand.task_mask & ~neighborhood_mask:
            continue
        if len(cand.tasks) > 2:
            continue
        if outside_courier_mask & (1 << cand.courier_idx):
            continue
        candidate_pool_by_mask.setdefault(cand.task_mask, []).append(cand)

    candidate_pool = []
    for mask, group in candidate_pool_by_mask.items():
        group.sort(key=lambda c: (candidate_risk_cost(c, 115.0) / popcount(mask), candidate_risk_cost(c, 115.0), c.score))
        candidate_pool.extend(group[:8])

    if not candidate_pool:
        return None

    options_by_task = {}
    for cand in candidate_pool:
        for task_index in bit_indices(cand.task_mask):
            options_by_task.setdefault(task_index, []).append(cand)
    for task_index in options_by_task:
        options_by_task[task_index].sort(key=lambda c: (candidate_risk_cost(c, 115.0) / len(c.tasks), candidate_risk_cost(c, 115.0), c.score))

    local_solutions = []
    nodes = [0]
    max_nodes = 9000

    def push_solution(chosen, cost, score):
        local_solutions.append((cost, score, list(chosen)))
        local_solutions.sort()
        if len(local_solutions) > 6:
            local_solutions.pop()

    def choose_next_task(uncovered_mask, used_courier_mask):
        best_task = None
        best_count = None
        for task_index in bit_indices(uncovered_mask):
            count = 0
            for cand in options_by_task.get(task_index, ()):
                if cand.task_mask & ~uncovered_mask:
                    continue
                if used_courier_mask & (1 << cand.courier_idx):
                    continue
                count += 1
                if count >= 16:
                    break
            if count == 0:
                return task_index, 0
            if best_count is None or count < best_count:
                best_task = task_index
                best_count = count
        return best_task, best_count

    def dfs(uncovered_mask, used_courier_mask, chosen, cost, score):
        if time.perf_counter() >= deadline or nodes[0] >= max_nodes:
            return
        nodes[0] += 1
        if uncovered_mask == 0:
            push_solution(chosen, cost, score)
            return

        task_index, option_count = choose_next_task(uncovered_mask, used_courier_mask)
        if option_count == 0 or task_index is None:
            return

        options = []
        for cand in options_by_task.get(task_index, ()):
            if cand.task_mask & ~uncovered_mask:
                continue
            courier_bit = 1 << cand.courier_idx
            if used_courier_mask & courier_bit:
                continue
            options.append(cand)
            if len(options) >= 16:
                break

        for cand in options:
            chosen.append(cand.idx)
            dfs(
                uncovered_mask & ~cand.task_mask,
                used_courier_mask | (1 << cand.courier_idx),
                chosen,
                cost + candidate_risk_cost(cand, 115.0),
                score + cand.score,
            )
            chosen.pop()

    dfs(neighborhood_mask, outside_courier_mask, [], 0.0, 0.0)
    if not local_solutions:
        return None

    best_state = None
    best_value = None
    for _, _, local_chosen in local_solutions:
        trial = make_prob_state(problem, outside_chosen + local_chosen)
        if prob_covered_mask(problem, trial) != problem.full_task_mask:
            continue
        if not validate_prob_solution(problem, trial):
            continue
        value = scarce_portfolio_value(problem, trial)
        if best_state is None or value < best_value:
            best_state = trial
            best_value = value

    return best_state


def scarce_add_positive_extras(problem, seed_state, deadline):
    state = make_prob_state(problem, seed_state.chosen)
    selected = set(state.chosen)
    current_value = scarce_portfolio_value(problem, state)
    added = 0
    while added < 2 and time.perf_counter() < deadline:
        best = None
        best_trial = None
        best_value = current_value
        for cand in problem.candidates:
            if len(cand.tasks) != 1:
                continue
            if cand.idx in selected:
                continue
            if state.courier_mask & (1 << cand.courier_idx):
                continue
            trial = make_prob_state(problem, state.chosen + [cand.idx])
            if not validate_prob_solution(problem, trial):
                continue
            value = scarce_portfolio_value(problem, trial)
            if value + 1e-9 < best_value:
                best = cand
                best_trial = trial
                best_value = value
        if best is None:
            break
        state = best_trial
        selected.add(best.idx)
        current_value = best_value
        added += 1
    return state if added > 0 else seed_state


def solve_scarce_lns_set_partition(problem, seed_state, deadline):
    if seed_state is None or prob_covered_mask(problem, seed_state) != problem.full_task_mask:
        return None

    best = make_prob_state(problem, seed_state.chosen)
    if not validate_prob_solution(problem, best):
        return None
    best_value = scarce_portfolio_value(problem, best)

    neighborhoods = scarce_lns_neighborhood_masks(problem, best)
    for mask in neighborhoods:
        if time.perf_counter() >= deadline:
            break
        trial = scarce_local_set_partition(problem, best, mask, min(deadline, time.perf_counter() + 0.22))
        if trial is None:
            continue
        if time.perf_counter() < deadline:
            trial = scarce_add_positive_extras(problem, trial, min(deadline, time.perf_counter() + 0.05))
        value = scarce_portfolio_value(problem, trial)
        if value + 1e-9 < best_value:
            best = trial
            best_value = value

    return best


def solve_scarce_base_penalty_portfolio(problem, deterministic_state, solve_started):
    if len(problem.task_to_bit) < 25:
        return None

    duplicate_penalty = 5.0
    deadline = solve_started + 8.2
    states = []

    current = solve_large_scarce_iterative_bundle_repair(problem, deterministic_state, duplicate_penalty)
    if current is not None and validate_prob_solution(problem, current):
        states.append(current)

    for penalty in (90.0,):
        if time.perf_counter() >= deadline:
            break
        base_deadline = min(deadline, time.perf_counter() + 1.35)
        base = solve_risk_adjusted_problem(problem, penalty, base_deadline)
        if not validate_solution(problem, base):
            continue
        state = solve_large_scarce_iterative_bundle_repair(problem, base, duplicate_penalty)
        if state is None:
            state = make_prob_state(problem, base.chosen)
        if validate_prob_solution(problem, state):
            states.append(state)

    best = None
    best_key = None
    for state in states:
        key = (
            scarce_portfolio_value(problem, state),
            sum(state.reject_prob),
            state.total_score,
            len(state.chosen),
        )
        if best is None or key < best_key:
            best = state
            best_key = key

    if best is not None and time.perf_counter() < deadline:
        lns_state = solve_scarce_lns_set_partition(problem, best, min(deadline, time.perf_counter() + 1.85))
        if lns_state is not None and validate_prob_solution(problem, lns_state):
            lns_key = (
                scarce_portfolio_value(problem, lns_state),
                sum(lns_state.reject_prob),
                lns_state.total_score,
                len(lns_state.chosen),
            )
            if lns_key < best_key:
                best = lns_state
                best_key = lns_key
    return best


def solve_small_iterative_bundle_repair(problem, deterministic_state):
    task_count = len(problem.task_to_bit)
    if task_count <= 10 or task_count > 20:
        return None

    best = solve_scarce_bundle_overlap_repair(problem, deterministic_state)
    if best is None:
        return None

    current = best
    rounds = 1
    while rounds < 3:
        seed = solution_state_from_prob(problem, current)
        candidate = solve_scarce_bundle_overlap_repair(problem, seed)
        if candidate is None:
            break
        current_value = prob_objective(current, 115.0) + 10.0 * prob_duplicate_task_count(problem, current)
        candidate_value = prob_objective(candidate, 115.0) + 10.0 * prob_duplicate_task_count(problem, candidate)
        if candidate_value + 1e-9 >= current_value:
            break
        current = candidate
        rounds += 1
    return current


def solve_normal_single_positive_overlap(problem, deterministic_state):
    task_count = len(problem.task_to_bit)
    if task_count < 25:
        return None
    if is_low_willingness_profile(problem) or is_scarce_courier_profile(problem):
        return None

    deadline = time.perf_counter() + 0.22
    state = make_prob_state(problem, deterministic_state.chosen)
    if prob_covered_mask(problem, state) != problem.full_task_mask:
        return None

    selected = set(state.chosen)
    extra_by_task = [0] * task_count
    max_add = min(10, max(0, len(problem.couriers) - len(state.chosen)))
    added = 0
    penalty = 90.0

    while added < max_add and time.perf_counter() < deadline:
        best = None
        best_gain = 0.0
        for cand in problem.candidates:
            if len(cand.tasks) != 1:
                continue
            if cand.idx in selected:
                continue
            if state.courier_mask & (1 << cand.courier_idx):
                continue
            task_index = next(bit_indices(cand.task_mask))
            if extra_by_task[task_index] >= 1:
                continue
            gain = penalty * cand.willingness * state.reject_prob[task_index] - cand.score
            if gain > best_gain:
                best_gain = gain
                best = cand

        if best is None:
            break
        add_to_prob_state(problem, state, best)
        selected.add(best.idx)
        task_index = next(bit_indices(best.task_mask))
        extra_by_task[task_index] += 1
        added += 1

    if added == 0:
        return None
    return state


def solve_high_noise_bundle_overlap(problem, deterministic_state):
    task_count = len(problem.task_to_bit)
    if not is_high_noise_score_profile(problem):
        return None

    deadline = time.perf_counter() + 0.35
    state = make_prob_state(problem, deterministic_state.chosen)
    if prob_covered_mask(problem, state) != problem.full_task_mask:
        return None

    pool_ids = set(state.chosen)
    by_task = {}
    for cand in problem.candidates:
        if len(cand.tasks) > 2:
            continue
        for task_index in bit_indices(cand.task_mask):
            by_task.setdefault(task_index, []).append(cand)
    for task_index in by_task:
        group = by_task[task_index]
        group.sort(key=lambda c: (candidate_risk_cost(c, 90.0) / len(c.tasks), c.score))
        for cand in group[:24]:
            pool_ids.add(cand.idx)
    pool = [problem.candidates[idx] for idx in sorted(pool_ids)]

    selected = set(state.chosen)
    extra_by_task = [0] * task_count
    max_add = min(10, max(0, len(problem.couriers) - len(state.chosen)))
    added = 0
    penalty = 90.0

    while added < max_add and time.perf_counter() < deadline:
        best = None
        best_gain = 0.0
        for cand in pool:
            if cand.idx in selected:
                continue
            if state.courier_mask & (1 << cand.courier_idx):
                continue

            q_sum = 0.0
            blocked = False
            for task_index in bit_indices(cand.task_mask):
                if extra_by_task[task_index] >= 1:
                    blocked = True
                    break
                q_sum += state.reject_prob[task_index]
            if blocked or q_sum <= 0.0:
                continue

            gain = penalty * cand.willingness * q_sum - cand.score
            if gain > best_gain + 1e-9:
                best_gain = gain
                best = cand

        if best is None:
            break
        add_to_prob_state(problem, state, best)
        selected.add(best.idx)
        for task_index in bit_indices(best.task_mask):
            extra_by_task[task_index] += 1
        added += 1

    if added == 0:
        return None
    return state


def accepted_min_task_value(offers, penalty):
    ordered = sorted(offers)
    reject = 1.0
    value = 0.0
    for unit_score, willingness in ordered:
        value += reject * willingness * unit_score
        reject *= 1.0 - willingness
    return value + reject * penalty


def solve_normal_accepted_single_overlap(problem, deterministic_state):
    task_count = len(problem.task_to_bit)
    if task_count < 25:
        return None
    if is_low_willingness_profile(problem) or is_scarce_courier_profile(problem):
        return None

    deadline = time.perf_counter() + 0.20
    state = make_prob_state(problem, deterministic_state.chosen)
    if prob_covered_mask(problem, state) != problem.full_task_mask:
        return None

    selected = set(state.chosen)
    extra_by_task = [0] * task_count
    if task_count >= 40:
        soft_add_cap = 40
        hard_add_cap = 40
        tail_gain_floor = 0.0
    else:
        soft_add_cap = 20
        hard_add_cap = 25
        tail_gain_floor = 5.0
    max_add = min(hard_add_cap, max(0, len(problem.couriers) - len(state.chosen)))
    added = 0
    penalty = 100.0

    offers_by_task = [[] for _ in range(task_count)]
    for idx in state.chosen:
        cand = problem.candidates[idx]
        unit_score = cand.score / float(len(cand.tasks))
        for task_index in bit_indices(cand.task_mask):
            offers_by_task[task_index].append((unit_score, cand.willingness))
    task_values = [accepted_min_task_value(offers, penalty) for offers in offers_by_task]

    singles = [cand for cand in problem.candidates if len(cand.tasks) == 1]
    while added < max_add and time.perf_counter() < deadline:
        best = None
        best_gain = 0.0
        best_new_value = None
        for cand in singles:
            if cand.idx in selected:
                continue
            if state.courier_mask & (1 << cand.courier_idx):
                continue
            task_index = next(bit_indices(cand.task_mask))
            if extra_by_task[task_index] >= 1:
                continue

            new_value = accepted_min_task_value(offers_by_task[task_index] + [(cand.score, cand.willingness)], penalty)
            gain = task_values[task_index] - new_value
            if added >= soft_add_cap and gain < tail_gain_floor:
                continue
            if gain > best_gain + 1e-9:
                best_gain = gain
                best = cand
                best_new_value = new_value

        if best is None:
            break
        add_to_prob_state(problem, state, best)
        selected.add(best.idx)
        task_index = next(bit_indices(best.task_mask))
        offers_by_task[task_index].append((best.score, best.willingness))
        task_values[task_index] = best_new_value
        extra_by_task[task_index] += 1
        added += 1

    if added == 0:
        return None
    return state


def normal_overlap_selection_value(problem, state):
    return (
        accepted_min_prob_objective(problem, state, 90.0)
        + 0.35 * prob_duplicate_task_count(problem, state)
        + 0.15 * max(0, prob_group_count(problem, state) - len(problem.task_to_bit))
    )


def solve_normal_flexible_single_overlap(problem, deterministic_state):
    task_count = len(problem.task_to_bit)
    if task_count < 40:
        return None
    if is_low_willingness_profile(problem) or is_scarce_courier_profile(problem):
        return None

    best = None
    best_value = None
    best_proxy = None
    max_extra = 40
    for penalty in (80.0, 90.0, 100.0, 108.0, 115.0, 120.0, 122.0, 125.0, 130.0):
        deadline = time.perf_counter() + 0.34
        state = solve_low_accepted_min_overlap(problem, deterministic_state, penalty, max_extra, task_count, deadline)
        if state is None or not validate_prob_solution(problem, state):
            continue
        value = normal_overlap_selection_value(problem, state)
        proxy = prob_objective(state, 90.0)
        if (
            best is None
            or value + 1e-9 < best_value
            or (value <= best_value + 4.0 and proxy + 0.5 < best_proxy)
        ):
            best = state
            best_value = value
            best_proxy = proxy
    return best


def choose_normal_single_portfolio_state(problem, single_state, flexible_state):
    if single_state is None or not validate_prob_solution(problem, single_state):
        return flexible_state
    if flexible_state is None or not validate_prob_solution(problem, flexible_state):
        return single_state

    single_value = normal_overlap_selection_value(problem, single_state)
    flexible_value = normal_overlap_selection_value(problem, flexible_state)
    if flexible_value + 0.25 < single_value:
        return flexible_state
    return single_state


def solve_normal_accepted_single_portfolio(problem, deterministic_state):
    single_state = solve_normal_accepted_single_overlap(problem, deterministic_state)
    flexible_state = solve_normal_flexible_single_overlap(problem, deterministic_state)
    return choose_normal_single_portfolio_state(problem, single_state, flexible_state)


def solve_normal_accepted_overlap_portfolio(problem, deterministic_state):
    single_state = solve_normal_accepted_single_overlap(problem, deterministic_state)
    task_count = len(problem.task_to_bit)
    if task_count < 25 or task_count >= 40:
        return single_state
    if is_low_willingness_profile(problem) or is_scarce_courier_profile(problem):
        return single_state

    deadline = time.perf_counter() + 0.55
    bundle_state = solve_low_accepted_min_bundle_overlap(
        problem,
        deterministic_state,
        90.0,
        30,
        3,
        18,
        deadline,
    )
    if bundle_state is None or not validate_prob_solution(problem, bundle_state):
        return single_state
    if single_state is None or not validate_prob_solution(problem, single_state):
        return bundle_state

    single_value = accepted_min_prob_objective(problem, single_state, 90.0)
    bundle_value = accepted_min_prob_objective(problem, bundle_state, 90.0)
    if bundle_value + 1.0 < single_value:
        return bundle_state
    return single_state


def bit_indices(mask):
    idx = 0
    while mask:
        if mask & 1:
            yield idx
        mask >>= 1
        idx += 1


def controlled_augmentation(problem, deterministic_state):
    task_count = len(problem.task_to_bit)
    courier_count = len(problem.couriers)

    state = make_prob_state(problem, deterministic_state.chosen)
    selected = set(state.chosen)
    extra_by_task = [0] * task_count

    scarcity = float(courier_count) / float(max(1, task_count))
    unused_couriers = max(0, courier_count - len(deterministic_state.chosen))
    if task_count <= 10:
        max_extra_total = min(unused_couriers, task_count)
        penalty = 95.0
    elif task_count <= 20:
        return None
    elif scarcity <= 1.35:
        max_extra_total = min(unused_couriers, max(1, task_count // 5))
        penalty = 90.0
    elif scarcity <= 1.7:
        max_extra_total = min(unused_couriers, max(2, task_count // 4))
        penalty = 88.0
    else:
        max_extra_total = min(unused_couriers, task_count)
        penalty = 90.0

    added = 0
    while added < max_extra_total:
        best = None
        best_gain = 0.0
        for cand in problem.candidates:
            if len(cand.tasks) != 1:
                continue
            if cand.idx in selected:
                continue
            if state.courier_mask & (1 << cand.courier_idx):
                continue

            task_index = next(bit_indices(cand.task_mask))
            if extra_by_task[task_index] >= 1:
                continue

            gain = penalty * cand.willingness * state.reject_prob[task_index] - cand.score
            if gain > best_gain:
                best_gain = gain
                best = cand

        if best is None:
            break
        add_to_prob_state(problem, state, best)
        selected.add(best.idx)
        task_index = next(bit_indices(best.task_mask))
        extra_by_task[task_index] += 1
        added += 1

    if added == 0:
        return None
    return state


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


def validate_prob_solution(problem, state):
    courier_mask = 0
    task_mask = 0
    for idx in state.chosen:
        if idx < 0 or idx >= len(problem.candidates):
            return False
        cand = problem.candidates[idx]
        courier_bit = 1 << cand.courier_idx
        if courier_mask & courier_bit:
            return False
        courier_mask |= courier_bit
        task_mask |= cand.task_mask
    return task_mask == problem.full_task_mask


def relaxed_validate_prob_solution(problem, state):
    courier_mask = 0
    for idx in state.chosen:
        if idx < 0 or idx >= len(problem.candidates):
            return False
        cand = problem.candidates[idx]
        courier_bit = 1 << cand.courier_idx
        if courier_mask & courier_bit:
            return False
        courier_mask |= courier_bit
    return True


def render_solution(problem, state):
    result = []
    for idx in state.chosen:
        cand = problem.candidates[idx]
        result.append((cand.task_key, [cand.courier]))
    return result


def render_prob_solution(problem, state):
    grouped = {}
    group_order_key = {}
    order = []
    for idx in state.chosen:
        cand = problem.candidates[idx]
        unit_score = cand.score / float(len(cand.tasks))
        if cand.task_key not in grouped:
            grouped[cand.task_key] = []
            group_order_key[cand.task_key] = unit_score
            order.append(cand.task_key)
        elif unit_score < group_order_key[cand.task_key]:
            group_order_key[cand.task_key] = unit_score
        grouped[cand.task_key].append((unit_score, -cand.willingness, cand.courier))
    order.sort(key=lambda task_key: (group_order_key[task_key], task_key))
    return [(task_key, [item[2] for item in sorted(grouped[task_key])]) for task_key in order]


def solve(input_text):
    solve_started = time.perf_counter()
    problem = parse_input(input_text)
    deterministic_state = solve_risk_adjusted_problem(problem)
    if not validate_solution(problem, deterministic_state):
        ordered = sorted(problem.candidates, key=lambda c: (c.score, -len(c.tasks), -c.willingness))
        deterministic_state = greedy_build(problem, ordered)
    if is_low_willingness_profile(problem):
        if len(problem.task_to_bit) >= 25:
            prob_state = solve_low_willingness_portfolio(problem, deterministic_state, solve_started)
        else:
            prob_state = solve_low_willingness_mid_overlap(problem, deterministic_state)
        if prob_state is not None and validate_prob_solution(problem, prob_state):
            return render_prob_solution(problem, prob_state)
    if is_near_scarce_courier_profile(problem):
        drop_state = solve_scarce_with_task_drop(
            problem,
            deterministic_state,
            min(solve_started + 8.5, time.perf_counter() + 1.5),
        )
        prob_state = solve_scarce_base_penalty_portfolio(problem, deterministic_state, solve_started)
        if prob_state is None:
            prob_state = solve_scarce_bundle_overlap_repair(problem, deterministic_state, 5.0)
        if drop_state is not None and relaxed_validate_prob_solution(problem, drop_state):
            if prob_state is None:
                prob_state = drop_state
            else:
                drop_value = (
                    accepted_min_prob_objective(problem, drop_state, 90.0)
                    + 5.0 * prob_duplicate_task_count(problem, drop_state)
                )
                current_value = (
                    accepted_min_prob_objective(problem, prob_state, 90.0)
                    + 5.0 * prob_duplicate_task_count(problem, prob_state)
                )
                if drop_value + 1e-6 < current_value:
                    prob_state = drop_state
        if prob_state is not None and (validate_prob_solution(problem, prob_state) or relaxed_validate_prob_solution(problem, prob_state)):
            return render_prob_solution(problem, prob_state)
        return render_solution(problem, deterministic_state)
    prob_state = solve_normal_accepted_single_portfolio(problem, deterministic_state)
    if prob_state is not None and validate_prob_solution(problem, prob_state):
        return render_prob_solution(problem, prob_state)
    prob_state = solve_high_noise_bundle_overlap(problem, deterministic_state)
    if prob_state is not None and validate_prob_solution(problem, prob_state):
        return render_prob_solution(problem, prob_state)
    prob_state = solve_normal_single_positive_overlap(problem, deterministic_state)
    if prob_state is not None and validate_prob_solution(problem, prob_state):
        return render_prob_solution(problem, prob_state)
    if is_scarce_courier_profile(problem):
        prob_state = solve_small_iterative_bundle_repair(problem, deterministic_state)
        if prob_state is None:
            duplicate_penalty = 5.0 if len(problem.task_to_bit) >= 25 else 10.0
            if len(problem.task_to_bit) >= 25:
                prob_state = solve_scarce_base_penalty_portfolio(problem, deterministic_state, solve_started)
            else:
                prob_state = solve_scarce_bundle_overlap_repair(problem, deterministic_state, duplicate_penalty)
        drop_state = None
        if time.perf_counter() < solve_started + 8.7:
            drop_state = solve_scarce_with_task_drop(
                problem,
                deterministic_state,
                min(solve_started + 8.8, time.perf_counter() + 0.35),
            )
        if drop_state is not None and relaxed_validate_prob_solution(problem, drop_state):
            if prob_state is None:
                prob_state = drop_state
            else:
                duplicate_penalty = 5.0 if len(problem.task_to_bit) >= 25 else 10.0
                drop_value = (
                    accepted_min_prob_objective(problem, drop_state, 90.0)
                    + duplicate_penalty * prob_duplicate_task_count(problem, drop_state)
                )
                current_value = (
                    accepted_min_prob_objective(problem, prob_state, 90.0)
                    + duplicate_penalty * prob_duplicate_task_count(problem, prob_state)
                )
                if drop_value + 1e-6 < current_value:
                    prob_state = drop_state
        if prob_state is not None and (validate_prob_solution(problem, prob_state) or relaxed_validate_prob_solution(problem, prob_state)):
            return render_prob_solution(problem, prob_state)
    return render_solution(problem, deterministic_state)
