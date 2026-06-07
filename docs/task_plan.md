# Technical Plan

## Goal

Build a submit-ready AutoSolver Agent for delivery task assignment. The system should autonomously explore solver strategies, evaluate candidate outputs, retain the current best result, and return a valid assignment within the required runtime.

## Solver Interface

- Submit file: `solver.py`
- Required function: `solve(input_text: str) -> list`
- Input columns: `task_id_list`, `courier_id`, `score`, `willingness`
- Return format: `[(task_id_list_str, [courier_id, ...]), ...]`

## Optimization Priorities

1. Maximize covered task count.
2. Avoid invalid records and repeated courier usage.
3. Minimize score under the same coverage level.
4. Use willingness to reduce expected rejection risk.
5. Use duplicate task exposure only when the acceptance benefit is likely to justify the additional offer.

## System Components

- Parser and compact state representation in `solver.py`.
- Candidate ranking and construction heuristics.
- Profile detection for small, normal, low-willingness, and scarce-courier cases.
- Local repair and rematching routines.
- Versioned solver archive in `solvers/`.
- Evaluation scripts in `tools/`.
- Agent demo in `demo/`.

## Evaluation Plan

Local evaluation checks:

- Coverage ratio.
- Invalid assignment count.
- Duplicate courier count.
- Duplicate task exposure count.
- Score and acceptance-risk proxy metrics.
- Runtime.

Demo evaluation checks:

- Strategy registration.
- Per-strategy metrics.
- Objective-based incumbent selection.
- Final trace and solution export.

## Packaging Plan

Recommended public package:

- `solver.py`
- `README.md`
- `docs/submission_package.md`
- `demo/`
- `tools/`
- `experiments/demo_trace.json`
- `experiments/demo_solution.json`
- selected solver archives in `solvers/` and `submissions/`

Generated stress data may be reduced if the submission portal has a file-size limit.
