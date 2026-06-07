# Experiments

This directory stores reproducibility artifacts from local runs and demo executions.

## Files

- `demo_trace.json`: trace from the AutoSolver Agent demo.
- `demo_solution.json`: final solution export from the demo.
- `*_runs.jsonl`: local `tools/run_case.py` outputs.
- `platform_runs.csv`, `platform_results.csv`, and `version_tags.csv`: historical experiment records used for internal comparison.

## Public Use

The demo JSON files are useful for showing the Agent workflow without rerunning the scripts. The CSV and JSONL files are optional reproducibility artifacts; they can be omitted from a compact public package if size or clarity matters.
