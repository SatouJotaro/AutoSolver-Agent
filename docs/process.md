# Process Summary

This document is a public-facing summary of the solver development process.

## Development Approach

The project was built as an iterative AutoSolver system rather than a single fixed heuristic. Each candidate solver was evaluated locally, compared with previous versions, and archived when it represented a distinct strategy.

The main iteration loop was:

1. Propose a strategy change.
2. Implement it in `solver.py` or a versioned solver file.
3. Run local validity, coverage, objective, and runtime checks.
4. Compare the candidate with previous versions.
5. Keep, discard, or refine the candidate based on measured results.
6. Archive meaningful versions in `solvers/` and `submissions/`.

## Strategy Families Explored

- Greedy full-coverage assignment with conflict checks.
- Risk-adjusted scoring that combines task score and courier willingness.
- Local repair and destroy/rebuild around the incumbent solution.
- Restricted exact search on shortlisted candidates.
- Probability-aware duplicate task offers for low-willingness cases.
- Accepted-cost and accepted-min objective variants.
- Profile-specific handling for small, normal, low-willingness, high-noise, and scarce-courier cases.
- Flow-style rematching for selected low-willingness assignment shapes.

## Current Solver Characteristics

- `solver.py` is the final submit path.
- It uses only the Python standard library.
- It prioritizes full task coverage, then optimizes score and acceptance risk.
- It keeps each courier assigned at most once.
- It allows task-level duplicate exposure only in controlled scenarios where the acceptance-risk tradeoff is useful.
- It uses dynamic time budgets to stay under the 10-second per-case requirement.

## Demo Evidence

The Agent demo in `demo/autosolver_agent_demo.py` demonstrates the required autonomous workflow:

- Register multiple strategies.
- Evaluate each strategy automatically.
- Rank outputs by coverage, validity, objective value, and runtime.
- Keep the best incumbent.
- Emit a trace explaining each keep/discard decision.

Run:

```bash
python3 demo/autosolver_agent_demo.py --cases data/large_seed301.txt
```

## Publicity Note

Detailed historical score logs and low-level experiment notes are kept as reproducibility artifacts. The recommended public narrative is the higher-level design in `docs/submission_package.md`.
