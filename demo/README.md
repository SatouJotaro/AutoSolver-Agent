# AutoSolver Agent Demo

This demo is a local orchestration layer. It is not part of the platform submission path.

## What It Shows
- Strategy registration from the current `solver.py` and selected archived solver versions.
- Automatic evaluation on one or more TSV cases.
- Objective-based incumbent retention after each strategy attempt.
- Iteration trace output that explains whether each strategy was kept or discarded.
- Optional final solution export.

## Run
```bash
python3 demo/autosolver_agent_demo.py --cases data/large_seed301.txt
```

Run a small multi-profile demo:
```bash
python3 demo/autosolver_agent_demo.py \
  --cases data/large_seed301.txt synthetic/low_willingness_x050.txt synthetic/scarce_couriers_050.txt \
  --trace-out experiments/demo_trace.json \
  --solution-out experiments/demo_solution.json
```

List registered strategies:
```bash
python3 demo/autosolver_agent_demo.py --list-strategies
```

## Objective Modes
- `accepted-min`: maximize coverage first, then minimize invalid records, duplicate courier usage, accepted-min objective, and conservative penalty proxy.
- `conservative`: maximize coverage first, then minimize invalid records, duplicate courier usage, conservative `penalty90_proxy`, and accepted-min objective.

Duplicate task exposure is reported but not treated as invalid because the challenge allows assigning the same order to multiple couriers.

## Submission Boundary
The platform still receives only `solver.py`, which must expose:
```python
solve(input_text: str) -> list
```
