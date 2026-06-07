# Tools

This directory contains local scripts for evaluating solver behavior and comparing strategy versions. These files are not required by the judging runtime; the submit path is `solver.py`.

## Evaluation

- `evaluate.py`: shared parser, loader, and conservative local metrics.
- `run_case.py`: run one solver on one case and print metrics.
- `compare_solvers_on_cases.py`: compare a candidate solver against an archived baseline.
- `compare_objectives.py`: compare deterministic objective variants.
- `stochastic_model_diagnostic.py`: inspect probability-aware assignment assumptions.

## Data Generation And Stress Tests

- `make_synthetic_cases.py`: generate low-willingness, scarce-courier, and high-noise local stress cases.
- `make_small_subcases.py`: generate tiny and small task subsets.
- `search_stress_cases.py`: generate temporary stress cases and compare solver behavior.

## Analysis

- `analyze_solution_structure.py`: summarize selected singles/bundles, duplicate exposure, willingness, score, and reject distributions.
- `audit_candidate_structure.py`, `audit_low_overlap_trace.py`, `experiment_low_overlap_grid.py`, and `explore_scarce_bundle_overlap.py`: targeted diagnostics used during solver development.
- `platform_history_analyze.py`, `analyze_platform_scores.py`, `infer_platform_terms.py`, `platform_fit.py`, and `calibrate_surrogate.py`: experiment-history and surrogate-analysis helpers.

## Notes

Local objective values are diagnostic metrics. They are useful for comparing candidates consistently, but the final solver choice should also consider validity, runtime, and robustness across case profiles.
