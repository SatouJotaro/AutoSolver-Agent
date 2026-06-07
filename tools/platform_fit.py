from __future__ import annotations

import argparse
import csv
import importlib.util
import math
import sys
import time
from pathlib import Path

from evaluate import evaluate_solution, parse_input


DEFAULT_FEATURES = [
    "total_score",
    "expected_unaccepted_proxy",
    "accepted_min_72",
    "accepted_min_90",
    "accepted_min_115",
    "duplicate_task_count",
    "assigned_offers",
    "selected_singles",
    "selected_bundles",
    "task_reject_p90",
    "task_reject_max",
]


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows, fieldnames):
    with Path(path).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def version_number(version):
    text = version.lower().strip()
    if text.startswith("v"):
        text = text[1:]
    return int(text)


def find_solver(version, solver_dirs):
    num = version_number(version)
    patterns = [
        f"solver_v{num:03d}_*.py",
        f"solver_{num:03d}_*.py",
        f"solver_*_v{num:03d}.py",
        f"solver_*_v{num:03d}_*.py",
    ]
    for solver_dir in solver_dirs:
        root = Path(solver_dir)
        for pattern in patterns:
            matches = sorted(root.glob(pattern))
            if matches:
                return matches[-1]
    return None


def find_case(case_name, case_dirs, explicit_case_files):
    if case_name in explicit_case_files:
        path = Path(explicit_case_files[case_name])
        return path if path.exists() else None
    for case_dir in case_dirs:
        root = Path(case_dir)
        for suffix in (".txt", ".tsv", ".csv"):
            path = root / (case_name + suffix)
            if path.exists():
                return path
    return None


def load_solver(path):
    name = "platform_fit_" + path.stem.replace("-", "_")
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    if not hasattr(module, "solve"):
        raise RuntimeError(f"{path} does not define solve(input_text)")
    return module.solve


def q(values, p):
    if not values:
        return 0.0
    values = sorted(values)
    pos = int(round((len(values) - 1) * p))
    if pos < 0:
        pos = 0
    if pos >= len(values):
        pos = len(values) - 1
    return values[pos]


def accepted_min_task_value(offers, penalty):
    reject = 1.0
    value = 0.0
    for unit_score, willingness in sorted(offers):
        value += reject * willingness * unit_score
        reject *= 1.0 - willingness
    return value + reject * penalty


def accepted_min_total(all_tasks, offers_by_task, penalty):
    return sum(accepted_min_task_value(offers_by_task.get(task, []), penalty) for task in all_tasks)


def profile_for_case(case_name):
    if "low_willingness" in case_name:
        return "low_willingness"
    if "scarce" in case_name:
        return "scarce"
    if "high_noise" in case_name:
        return "high_noise"
    if "large" in case_name:
        return "large"
    if "medium" in case_name:
        return "medium"
    if "small" in case_name:
        return "small"
    if "tiny" in case_name:
        return "tiny"
    return "unknown"


def extract_features(input_text, solution):
    rows = parse_input(input_text)
    row_index = {(row.task_key, row.courier): row for row in rows}
    all_tasks = sorted({task for row in rows for task in row.tasks})
    all_couriers = sorted({row.courier for row in rows})

    selected = []
    invalid = 0
    used_tasks = []
    used_couriers = []
    task_reject = dict((task, 1.0) for task in all_tasks)
    offers_by_task = dict((task, []) for task in all_tasks)

    for item in solution:
        if not isinstance(item, (tuple, list)) or len(item) != 2:
            invalid += 1
            continue
        task_key, couriers = item
        if isinstance(couriers, str):
            couriers = [couriers]
        if not isinstance(task_key, str) or not isinstance(couriers, list):
            invalid += 1
            continue
        tasks = tuple(t.strip() for t in task_key.split(",") if t.strip())
        normalized_task_key = ",".join(tasks)
        for courier in couriers:
            row = row_index.get((normalized_task_key, str(courier)))
            if row is None:
                invalid += 1
                continue
            selected.append(row)
            used_couriers.append(row.courier)
            unit_score = row.score / float(len(row.tasks))
            for task in row.tasks:
                used_tasks.append(task)
                task_reject[task] *= 1.0 - row.willingness
                offers_by_task.setdefault(task, []).append((unit_score, row.willingness))

    metrics = evaluate_solution(input_text, solution, 0.0)
    scores = [row.score for row in selected]
    willingness = [row.willingness for row in selected]
    reject_values = list(task_reject.values())
    duplicate_couriers = len(used_couriers) - len(set(used_couriers))
    assigned_offers = len(selected)

    features = {
        "rows": len(rows),
        "task_count": len(all_tasks),
        "courier_count": len(all_couriers),
        "assigned_groups": metrics["assigned_groups"],
        "assigned_offers": assigned_offers,
        "covered_tasks": metrics["covered_tasks"],
        "coverage_ratio": metrics["coverage_ratio"],
        "total_score": metrics["total_score"],
        "expected_unaccepted_proxy": metrics["expected_unaccepted_proxy"],
        "penalty90_proxy": metrics["penalty90_proxy"],
        "duplicate_task_count": metrics["duplicate_task_count"],
        "duplicate_courier_count": duplicate_couriers,
        "invalid_count": metrics["invalid_count"] + invalid,
        "selected_singles": sum(1 for row in selected if len(row.tasks) == 1),
        "selected_bundles": sum(1 for row in selected if len(row.tasks) == 2),
        "selected_larger_bundles": sum(1 for row in selected if len(row.tasks) > 2),
        "avg_selected_score": sum(scores) / float(len(scores) or 1),
        "avg_selected_willingness": sum(willingness) / float(len(willingness) or 1),
        "score_p50": q(scores, 0.50),
        "score_p90": q(scores, 0.90),
        "willingness_p10": q(willingness, 0.10),
        "willingness_p50": q(willingness, 0.50),
        "willingness_p90": q(willingness, 0.90),
        "task_reject_p50": q(reject_values, 0.50),
        "task_reject_p75": q(reject_values, 0.75),
        "task_reject_p90": q(reject_values, 0.90),
        "task_reject_max": q(reject_values, 1.00),
    }
    for penalty in (50, 72, 90, 115, 150, 200):
        features[f"accepted_min_{penalty}"] = accepted_min_total(all_tasks, offers_by_task, float(penalty))
    return features


def build_feature_rows(results, args):
    solver_dirs = [Path(p) for p in args.solver_dirs]
    case_dirs = [Path(p) for p in args.case_dirs]
    explicit_case_files = {}
    for spec in args.case_file:
        if "=" not in spec:
            raise ValueError("--case-file must use case=path")
        case, path = spec.split("=", 1)
        explicit_case_files[case] = path

    solver_cache = {}
    input_cache = {}
    output_rows = []
    missing_cases = set()
    missing_solvers = set()

    for result in results:
        version = result["version"]
        case_name = result["case"]
        solver_path = find_solver(version, solver_dirs)
        case_path = find_case(case_name, case_dirs, explicit_case_files)
        if solver_path is None:
            missing_solvers.add(version)
            continue
        if case_path is None:
            missing_cases.add(case_name)
            continue
        if version not in solver_cache:
            solver_cache[version] = (solver_path, load_solver(solver_path))
        if case_name not in input_cache:
            input_cache[case_name] = case_path.read_text()

        _, solve = solver_cache[version]
        input_text = input_cache[case_name]
        started = time.perf_counter()
        solution = solve(input_text)
        elapsed = time.perf_counter() - started
        features = extract_features(input_text, solution)
        row = {
            "version": version,
            "solver_path": str(solver_path),
            "case": case_name,
            "case_path": str(case_path),
            "profile": profile_for_case(case_name),
            "platform_score": float(result["platform_score"]),
            "platform_covered_tasks": int(result["covered_tasks"]),
            "platform_total_tasks": int(result["total_tasks"]),
            "platform_runtime_ms": int(result["runtime_ms"]),
            "local_elapsed_seconds": elapsed,
        }
        row.update(features)
        output_rows.append(row)

    return output_rows, sorted(missing_cases), sorted(missing_solvers)


def solve_linear_system(a, b):
    n = len(b)
    aug = [list(a[i]) + [b[i]] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            continue
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
        div = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= div
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if abs(factor) < 1e-12:
                continue
            for j in range(col, n + 1):
                aug[r][j] -= factor * aug[col][j]
    return [aug[i][n] for i in range(n)]


def ridge_fit(rows, feature_names, ridge):
    if not rows:
        return None
    columns = ["bias"] + feature_names
    x = []
    y = []
    means = {}
    scales = {}
    for name in feature_names:
        values = [float(row[name]) for row in rows]
        mean = sum(values) / float(len(values))
        var = sum((value - mean) * (value - mean) for value in values) / float(len(values) or 1)
        scale = math.sqrt(var) or 1.0
        means[name] = mean
        scales[name] = scale
    for row in rows:
        x.append([1.0] + [(float(row[name]) - means[name]) / scales[name] for name in feature_names])
        y.append(float(row["platform_score"]))

    n_cols = len(columns)
    xtx = [[0.0] * n_cols for _ in range(n_cols)]
    xty = [0.0] * n_cols
    for xi, yi in zip(x, y):
        for i in range(n_cols):
            xty[i] += xi[i] * yi
            for j in range(n_cols):
                xtx[i][j] += xi[i] * xi[j]
    for i in range(1, n_cols):
        xtx[i][i] += ridge
    coef = solve_linear_system(xtx, xty)
    preds = [sum(coef[i] * xi[i] for i in range(n_cols)) for xi in x]
    mae = sum(abs(pred - yi) for pred, yi in zip(preds, y)) / float(len(y))
    rmse = math.sqrt(sum((pred - yi) ** 2 for pred, yi in zip(preds, y)) / float(len(y)))
    return {
        "columns": columns,
        "coef": coef,
        "means": means,
        "scales": scales,
        "mae": mae,
        "rmse": rmse,
        "predictions": preds,
    }


def fit_and_print(rows, feature_names, ridge):
    if not rows:
        print("No feature rows available for fitting.")
        return
    groups = {"all": rows}
    for row in rows:
        groups.setdefault(row["profile"], []).append(row)

    for profile, profile_rows in sorted(groups.items()):
        varying_features = []
        for name in feature_names:
            values = {round(float(row[name]), 9) for row in profile_rows}
            if len(values) > 1:
                varying_features.append(name)
        if len(profile_rows) < 3 or not varying_features:
            print(f"\n[{profile}] insufficient variation: rows={len(profile_rows)}, varying_features={len(varying_features)}")
            continue
        use_features = varying_features[: min(len(varying_features), max(1, len(profile_rows) - 1))]
        fit = ridge_fit(profile_rows, use_features, ridge)
        print(f"\n[{profile}] rows={len(profile_rows)} features={','.join(use_features)}")
        print(f"  train_mae={fit['mae']:.3f} train_rmse={fit['rmse']:.3f}")
        for name, coef in zip(fit["columns"], fit["coef"]):
            print(f"  {name:>28}: {coef: .6f}")
        residuals = []
        for row, pred in zip(profile_rows, fit["predictions"]):
            residuals.append((abs(pred - float(row["platform_score"])), row["version"], row["case"], pred, float(row["platform_score"])))
        residuals.sort(reverse=True)
        print("  largest residuals:")
        for _, version, case, pred, actual in residuals[:5]:
            print(f"    {version} {case}: pred={pred:.2f} actual={actual:.2f} diff={pred - actual:+.2f}")


def main():
    parser = argparse.ArgumentParser(description="Join platform scores with local solution features and fit a surrogate scorer.")
    parser.add_argument("--results", default="experiments/platform_results.csv")
    parser.add_argument("--features-out", default="experiments/platform_features.csv")
    parser.add_argument("--case-dirs", nargs="+", default=["data", "synthetic"])
    parser.add_argument("--solver-dirs", nargs="+", default=["solvers", "submissions"])
    parser.add_argument("--case-file", action="append", default=[], help="Explicit mapping: case_name=/path/to/input.txt")
    parser.add_argument("--features", nargs="+", default=DEFAULT_FEATURES)
    parser.add_argument("--ridge", type=float, default=1.0)
    parser.add_argument("--fit-only", action="store_true", help="Fit from --features-out without recomputing solver outputs.")
    args = parser.parse_args()

    if args.fit_only:
        feature_rows = read_csv(args.features_out)
        missing_cases = []
        missing_solvers = []
    else:
        results = read_csv(args.results)
        feature_rows, missing_cases, missing_solvers = build_feature_rows(results, args)
        if feature_rows:
            fieldnames = list(feature_rows[0].keys())
            write_csv(args.features_out, feature_rows, fieldnames)
            print(f"Wrote {len(feature_rows)} feature rows to {args.features_out}")
        else:
            print("No feature rows written.")

    if missing_cases:
        print("\nMissing case files:")
        for case in missing_cases:
            print(f"  {case}")
    if missing_solvers:
        print("\nMissing solver files:")
        for version in missing_solvers:
            print(f"  {version}")

    fit_and_print(feature_rows, args.features, args.ridge)


if __name__ == "__main__":
    main()
