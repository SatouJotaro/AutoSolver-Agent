from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

from analyze_platform_scores import PLATFORM
from evaluate import evaluate_solution


EXTRA_PLATFORM = {
    "v012": {
        "avg": 1163.87,
        "scores": {
            "large_seed301": 1315.06,
            "low_willingness_seed501": 2811.94,
            "scarce_couriers_seed401": 1606.74,
        },
    },
    "v013": {
        "avg": 902.80,
        "scores": {
            "low_willingness_seed501": 2030.86,
            "small_seed100": 400.78,
        },
    },
    "v014": {
        "avg": 898.10,
        "scores": {
            "low_willingness_seed501": 1983.89,
        },
    },
    "v016": {
        "avg": 903.26,
        "scores": {
            "low_willingness_seed501": 2035.50,
        },
    },
    "v017": {
        "avg": 898.10,
        "scores": {
            "low_willingness_seed501": 1983.89,
        },
    },
    "v018": {
        "avg": 898.10,
        "scores": {
            "low_willingness_seed501": 1983.89,
            "scarce_couriers_seed401": 1606.74,
        },
    },
    "v019": {
        "avg": 897.97,
        "scores": {
            "low_willingness_seed501": 1982.54,
            "scarce_couriers_seed401": 1606.74,
            "large_seed301": 964.94,
        },
    },
    "v022": {
        "avg": 901.94,
        "scores": {
            "tiny_seed42": 202.41,
            "small_seed100": 400.78,
            "medium_seed201": 690.70,
            "medium_seed202": 771.54,
            "medium_seed203": 722.64,
            "high_noise_seed601": 725.51,
            "large_seed301": 964.94,
            "large_seed302": 911.88,
            "scarce_couriers_seed401": 1606.74,
            "low_willingness_seed501": 2022.23,
        },
    },
    "v037": {
        "avg": 796.92,
        "scores": {
            "tiny_seed42": 202.41,
            "small_seed100": 400.78,
            "medium_seed201": 562.70,
            "medium_seed202": 605.97,
            "medium_seed203": 576.62,
            "high_noise_seed601": 557.63,
            "large_seed301": 775.96,
            "large_seed302": 697.82,
            "scarce_couriers_seed401": 1606.74,
            "low_willingness_seed501": 1982.54,
        },
    },
    "v038": {
        "avg": 784.88,
        "scores": {
            "tiny_seed42": 202.41,
            "small_seed100": 400.78,
            "medium_seed201": 541.43,
            "medium_seed202": 585.71,
            "medium_seed203": 544.62,
            "high_noise_seed601": 538.50,
            "large_seed301": 744.31,
            "large_seed302": 701.74,
            "scarce_couriers_seed401": 1606.74,
            "low_willingness_seed501": 1982.54,
        },
    },
    "v040": {
        "avg": 784.87,
        "scores": {
            "tiny_seed42": 202.41,
            "small_seed100": 400.71,
            "medium_seed201": 541.43,
            "medium_seed202": 585.71,
            "medium_seed203": 544.62,
            "high_noise_seed601": 538.50,
            "large_seed301": 744.31,
            "large_seed302": 701.74,
            "scarce_couriers_seed401": 1606.74,
            "low_willingness_seed501": 1982.54,
        },
    },
    "v041": {
        "avg": 784.87,
        "scores": {
            "tiny_seed42": 202.41,
            "small_seed100": 400.71,
            "medium_seed201": 541.43,
            "medium_seed202": 585.71,
            "medium_seed203": 544.62,
            "high_noise_seed601": 538.50,
            "large_seed301": 744.31,
            "large_seed302": 701.74,
            "scarce_couriers_seed401": 1606.74,
            "low_willingness_seed501": 1982.54,
        },
    },
    "v043": {
        "avg": 768.88,
        "scores": {
            "tiny_seed42": 202.41,
            "small_seed100": 400.71,
            "medium_seed201": 541.43,
            "medium_seed202": 585.71,
            "medium_seed203": 544.62,
            "high_noise_seed601": 538.50,
            "large_seed301": 744.31,
            "large_seed302": 701.74,
            "scarce_couriers_seed401": 1606.74,
            "low_willingness_seed501": 1822.67,
        },
    },
}


SOLVER_FILES = {
    "v002": "solvers/solver_v002_compatible_fast.py",
    "v006": "solvers/solver_v006_risk_adjusted_deterministic.py",
    "v007": "solvers/solver_v007_profiled_risk_reconstruct.py",
    "v011": "solvers/solver_v011_restricted_exact_search.py",
    "v012": "solvers/solver_v012_bundle_shape_diagnostic.py",
    "v013": "solvers/solver_v013_low_willingness_overlap.py",
    "v014": "solvers/solver_v014_low_focused_overlap.py",
    "v015": "solvers/solver_v015_low_fast_overlap.py",
    "v016": "solvers/solver_v016_low_capped_overlap.py",
    "v017": "solvers/solver_v017_low_tail_overlap.py",
    "v018": "solvers/solver_v018_scarce_single_matching.py",
    "v019": "solvers/solver_v019_low_mid_overlap.py",
    "v020": "solvers/solver_v020_low_score_balanced_overlap.py",
    "v021": "solvers/solver_v021_low_overlap_portfolio.py",
    "v022": "solvers/solver_v022_low_overlap_portfolio_bundle_limited.py",
    "v037": "solvers/solver_v037_low_cap26.py",
    "v038": "solvers/solver_v038_normal_accepted_min_overlap.py",
    "v039": "solvers/solver_v039_low_same_task_swap.py",
    "v040": "solvers/solver_v040_scarce_overlap_dup5.py",
    "v041": "solvers/solver_v041_near_scarce_threshold.py",
    "v042": "solvers/solver_v042_low_base_penalty62.py",
    "v043": "solvers/solver_v043_low_accepted_min_portfolio.py",
    "v044": "solvers/solver_v044_low_accepted_min_cap2.py",
}


def load_solver(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def platform_data():
    data = dict(PLATFORM)
    data.update(EXTRA_PLATFORM)
    return data


def local_metrics(solver_path: Path, case_text: str):
    module = load_solver(solver_path)
    solution = module.solve(case_text)
    metrics = evaluate_solution(case_text, solution, 0.0)
    metrics["selected_bundle_rows"] = sum(1 for task_key, _ in solution if "," in task_key)
    metrics["solution_rows"] = len(solution)
    return metrics


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare platform deltas with local structural terms.")
    parser.add_argument("--case", default="data/large_seed301.txt")
    parser.add_argument("--case-name", default="large_seed301")
    parser.add_argument("--versions", nargs="+", default=["v002", "v006", "v011", "v012", "v019"])
    args = parser.parse_args()

    case_text = Path(args.case).read_text()
    data = platform_data()
    rows = []
    for version in args.versions:
        solver_file = SOLVER_FILES.get(version)
        platform_score = data.get(version, {}).get("scores", {}).get(args.case_name)
        if solver_file is None or platform_score is None or not Path(solver_file).exists():
            rows.append({"version": version, "status": "missing_solver_or_platform_case"})
            continue
        metrics = local_metrics(Path(solver_file), case_text)
        expected = metrics["expected_unaccepted_proxy"]
        implied_penalty = None
        if expected > 1e-9:
            implied_penalty = round((platform_score - metrics["total_score"]) / expected, 6)
        rows.append(
            {
                "version": version,
                "platform_score": platform_score,
                "local_score": metrics["total_score"],
                "expected_unaccepted_proxy": expected,
                "penalty90_proxy": metrics["penalty90_proxy"],
                "implied_expected_unaccepted_penalty": implied_penalty,
                "assigned_groups": metrics["assigned_groups"],
                "duplicate_task_count": metrics["duplicate_task_count"],
                "duplicate_courier_count": metrics["duplicate_courier_count"],
                "selected_bundle_rows": metrics["selected_bundle_rows"],
                "solution_rows": metrics["solution_rows"],
            }
        )

    deltas = []
    valid_rows = [row for row in rows if "platform_score" in row]
    by_version = {row["version"]: row for row in valid_rows}
    for before, after in zip(args.versions, args.versions[1:]):
        if before not in by_version or after not in by_version:
            continue
        left = by_version[before]
        right = by_version[after]
        deltas.append(
            {
                "from": before,
                "to": after,
                "platform_delta": round(right["platform_score"] - left["platform_score"], 6),
                "local_score_delta": round(right["local_score"] - left["local_score"], 6),
                "expected_unaccepted_delta": round(
                    right["expected_unaccepted_proxy"] - left["expected_unaccepted_proxy"], 6
                ),
                "duplicate_task_delta": right["duplicate_task_count"] - left["duplicate_task_count"],
                "bundle_row_delta": right["selected_bundle_rows"] - left["selected_bundle_rows"],
                "assigned_group_delta": right["assigned_groups"] - left["assigned_groups"],
            }
        )

    print(json.dumps({"rows": rows, "deltas": deltas}, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
