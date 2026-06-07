# AutoSolver Agent

AutoSolver Agent is a solver system for a delivery assignment challenge. It assigns delivery tasks to couriers under constraints on coverage, score, courier willingness, and multi-offer dispatch.

The repository contains a submit-ready solver, a local Agent demo, reproducible evaluation tools, versioned solver snapshots, and a Chinese submission package.

## Submit Entry

- Submit file: `solver.py`
- Required function: `solve(input_text: str) -> list`
- Return format: `[(task_id_list_str, [courier_id, ...]), ...]`
- Runtime target: within 10 seconds per test case
- Dependency policy: Python standard library only for `solver.py`

The solver does not write files during judging.

## Demo

List registered strategies:

```bash
python3 demo/autosolver_agent_demo.py --list-strategies
```

Run the local AutoSolver Agent demo:

```bash
python3 demo/autosolver_agent_demo.py --cases data/large_seed301.txt
```

Run a multi-profile demo and export artifacts:

```bash
python3 demo/autosolver_agent_demo.py \
  --cases data/large_seed301.txt synthetic/low_willingness_x050.txt synthetic/scarce_couriers_050.txt \
  --trace-out experiments/demo_trace.json \
  --solution-out experiments/demo_solution.json
```

The demo shows strategy registration, automatic evaluation, incumbent retention, and final solution export.

## Local Checks

Compile the key Python files:

```bash
PYTHONPYCACHEPREFIX=/private/tmp/auto_solver_pycache python3 -m py_compile solver.py demo/autosolver_agent_demo.py tools/run_case.py
```

Run the current solver on the sample case:

```bash
python3 tools/run_case.py --solver solver.py --case data/large_seed301.txt --no-log
```

Compare archived solvers on local cases:

```bash
python3 tools/compare_solvers_on_cases.py \
  --baseline solvers/solver_v070_restore_v064_platform_floor.py \
  --candidate solver.py \
  --cases 'synthetic/*.txt'
```

## Directory Layout

- `solver.py`: submit-ready solver entry.
- `demo/`: local AutoSolver Agent orchestration demo.
- `docs/submission_package.md`: Chinese submission text, technical overview, demo guidance, and team roles.
- `docs/process.md`: public progress summary.
- `docs/task_plan.md`: public technical plan.
- `docs/next_todo.md`: final submission checklist.
- `tools/`: local evaluation and analysis scripts.
- `experiments/`: demo artifacts and experiment records.
- `solvers/`: archived solver versions used during strategy exploration.
- `submissions/`: frozen solver files prepared during past submission rounds.
- `data/`, `synthetic/`, `synthetic_small/`: sample and generated local test cases.

## Public Submission Notes

For a public package, include `solver.py`, `README.md`, `docs/submission_package.md`, `demo/`, `tools/`, and representative experiment artifacts. If package size is limited, the generated `synthetic/` and `synthetic_small/` directories can be reduced to a few representative cases.
