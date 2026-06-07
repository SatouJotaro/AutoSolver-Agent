# Final Submission Checklist

## Required Items

- `solver.py` exists and exposes `solve(input_text: str) -> list`.
- The submit solver uses only the Python standard library.
- The solver runs within the 10-second per-case target on local sample cases.
- `README.md` explains the project structure and run commands.
- `docs/submission_package.md` contains the Chinese work description, technical design, demo guidance, and team roles.
- `demo/autosolver_agent_demo.py` demonstrates strategy exploration, automatic evaluation, incumbent selection, and final output.

## Suggested Validation Commands

```bash
PYTHONPYCACHEPREFIX=/private/tmp/auto_solver_pycache python3 -m py_compile solver.py demo/autosolver_agent_demo.py tools/run_case.py
python3 tools/run_case.py --solver solver.py --case data/large_seed301.txt --no-log
python3 demo/autosolver_agent_demo.py --list-strategies
python3 demo/autosolver_agent_demo.py --cases data/large_seed301.txt
```

## Demo Recording Checklist

1. Show the repository root and explain that `solver.py` is the submit entry.
2. Run `python3 demo/autosolver_agent_demo.py --list-strategies`.
3. Run `python3 demo/autosolver_agent_demo.py --cases data/large_seed301.txt`.
4. Point out the keep/discard decisions in the trace.
5. Point out the final best strategy, coverage, validity, and runtime metrics.
6. Open `docs/submission_package.md` and show the technical design summary.

## Public Package Notes

- Do not include `.DS_Store` in a public upload.
- Avoid publishing local machine paths in generated JSON artifacts.
- If the package is too large, keep representative synthetic cases only.
- Keep the public narrative focused on algorithm design and Agent workflow.
