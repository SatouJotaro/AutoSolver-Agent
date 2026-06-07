from __future__ import annotations

import argparse
import importlib.util
import json
import random
from pathlib import Path

from evaluate import evaluate_solution


def load_solver(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_case(path: Path):
    lines = path.read_text().strip().splitlines()
    return lines[0], [line.split("\t")[:4] for line in lines[1:] if line.strip()]


def render_case(header, rows):
    return "\n".join([header] + ["\t".join(row) for row in rows]) + "\n"


def scarce_rows(rows, ratio, seed):
    rng = random.Random(seed)
    couriers = sorted(set(row[1] for row in rows))
    keep_count = max(1, int(round(len(couriers) * ratio)))
    keep = set(rng.sample(couriers, keep_count))
    return [row for row in rows if row[1] in keep]


def low_rows(rows, factor, floor):
    out = []
    for row in rows:
        copied = list(row)
        copied[3] = f"{max(floor, min(0.999, float(row[3]) * factor)):.4f}"
        out.append(copied)
    return out


def evaluate_solver(module, case_text):
    return evaluate_solution(case_text, module.solve(case_text), 0.0)


def main() -> int:
    parser = argparse.ArgumentParser(description="Search synthetic stress cases where a candidate solver beats a baseline.")
    parser.add_argument("--base-case", default="data/large_seed301.txt")
    parser.add_argument("--baseline", default="solvers/solver_v070_restore_v064_platform_floor.py")
    parser.add_argument("--candidate", default="solver.py")
    parser.add_argument("--limit", type=int, default=12)
    parser.add_argument("--seeds", type=int, default=3, help="Number of random seeds per scarce ratio.")
    args = parser.parse_args()

    baseline = load_solver(Path(args.baseline))
    candidate = load_solver(Path(args.candidate))
    header, rows = parse_case(Path(args.base_case))

    case_specs = []
    for ratio in [0.48, 0.55, 0.65]:
        for seed in range(900, 900 + args.seeds):
            case_specs.append((f"scarce_{ratio:.2f}_{seed}", scarce_rows(rows, ratio, seed)))
    for factor in [0.30, 0.45, 0.60]:
        case_specs.append((f"low_{factor:.2f}", low_rows(rows, factor, 0.01)))
    for ratio in [0.50]:
        for factor in [0.35, 0.50]:
            for seed in range(900, 900 + args.seeds):
                case_specs.append((f"scarce_low_{ratio:.2f}_{factor:.2f}_{seed}", low_rows(scarce_rows(rows, ratio, seed), factor, 0.01)))

    results = []
    for name, case_rows in case_specs:
        case_text = render_case(header, case_rows)
        base_metrics = evaluate_solver(baseline, case_text)
        cand_metrics = evaluate_solver(candidate, case_text)
        delta = cand_metrics["penalty90_proxy"] - base_metrics["penalty90_proxy"]
        if abs(delta) > 1e-9:
            results.append(
                {
                    "name": name,
                    "delta_penalty90_candidate_minus_baseline": round(delta, 6),
                    "baseline": {
                        "covered": base_metrics["covered_tasks"],
                        "score": base_metrics["total_score"],
                        "proxy": base_metrics["penalty90_proxy"],
                    },
                    "candidate": {
                        "covered": cand_metrics["covered_tasks"],
                        "score": cand_metrics["total_score"],
                        "proxy": cand_metrics["penalty90_proxy"],
                    },
                }
            )

    results.sort(key=lambda item: item["delta_penalty90_candidate_minus_baseline"])
    print(json.dumps(results[: args.limit], ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
