from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path


CASE_COLUMNS = [
    "tiny_seed42",
    "small_seed100",
    "medium_seed201",
    "medium_seed202",
    "medium_seed203",
    "high_noise_seed601",
    "large_seed301",
    "large_seed302",
    "scarce_couriers_seed401",
    "low_willingness_seed501",
]


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def version_number(version):
    text = version.lower().strip()
    if text.startswith("v"):
        text = text[1:]
    try:
        return int(text)
    except ValueError:
        return 10**9


def parse_float(value):
    value = (value or "").strip()
    if not value:
        return None
    return float(value)


def load_runs(path):
    runs = []
    for row in read_csv(path):
        scores = {}
        for case in CASE_COLUMNS:
            value = parse_float(row.get(case))
            if value is not None:
                scores[case] = value
        reported = parse_float(row.get("reported_avg"))
        computed = None
        if len(scores) == len(CASE_COLUMNS):
            computed = sum(scores.values()) / float(len(CASE_COLUMNS))
        runs.append(
            {
                "version": row["version"],
                "status": row.get("status", ""),
                "reported_avg": reported,
                "computed_avg": computed,
                "scores": scores,
                "notes": row.get("notes", ""),
            }
        )
    runs.sort(key=lambda r: version_number(r["version"]))
    return runs


def load_tags(path):
    tags = {}
    if not Path(path).exists():
        return tags
    for row in read_csv(path):
        version = row["version"]
        tag_list = [tag.strip() for tag in row.get("tags", "").split(",") if tag.strip()]
        tags[version] = {
            "parent": row.get("parent", "").strip(),
            "tags": tag_list,
            "summary": row.get("summary", ""),
        }
    return tags


def avg_for(run):
    return run["reported_avg"] if run["reported_avg"] is not None else run["computed_avg"]


def format_delta(value):
    if value is None:
        return "n/a"
    return f"{value:+.2f}"


def print_top_runs(ok_runs, limit):
    print("# Best versions")
    ranked = sorted(ok_runs, key=lambda r: avg_for(r))
    for run in ranked[:limit]:
        gap = None
        if run["computed_avg"] is not None and run["reported_avg"] is not None:
            gap = run["reported_avg"] - run["computed_avg"]
        gap_text = "" if gap is None or abs(gap) < 0.015 else f" computed_gap={gap:+.3f}"
        print(f"{run['version']:>5} avg={avg_for(run):8.2f}{gap_text}  {run['notes']}")
    print()


def print_case_floors(ok_runs, current_version):
    by_version = {run["version"]: run for run in ok_runs}
    current = by_version.get(current_version)
    print("# Per-case floors")
    total_floor = 0.0
    total_current = 0.0
    for case in CASE_COLUMNS:
        candidates = [run for run in ok_runs if case in run["scores"]]
        best = min(candidates, key=lambda r: r["scores"][case])
        best_score = best["scores"][case]
        total_floor += best_score
        current_score = current["scores"][case] if current and case in current["scores"] else None
        if current_score is not None:
            total_current += current_score
            gap = current_score - best_score
            print(f"{case:28} floor={best_score:8.2f} at {best['version']:>5}  {current_version}_gap={gap:+7.2f}")
        else:
            print(f"{case:28} floor={best_score:8.2f} at {best['version']:>5}")
    print(f"composed_floor_avg={total_floor / len(CASE_COLUMNS):.2f}")
    if current:
        print(f"{current_version}_computed_avg={total_current / len(CASE_COLUMNS):.2f}")
    print()


def print_transition_deltas(ok_runs, tags, limit):
    print("# Largest adjacent displayed changes")
    deltas = []
    for before, after in zip(ok_runs, ok_runs[1:]):
        before_avg = avg_for(before)
        after_avg = avg_for(after)
        if before_avg is None or after_avg is None:
            continue
        common = sorted(set(before["scores"]) & set(after["scores"]))
        moved = []
        for case in common:
            delta = after["scores"][case] - before["scores"][case]
            if abs(delta) >= 0.005:
                moved.append((case, delta))
        deltas.append((abs(after_avg - before_avg), before, after, after_avg - before_avg, moved))
    deltas.sort(reverse=True, key=lambda x: x[0])
    for _, before, after, avg_delta, moved in deltas[:limit]:
        tag_text = ",".join(tags.get(after["version"], {}).get("tags", []))
        if not tag_text:
            tag_text = "-"
        moved_text = "; ".join(f"{case}:{delta:+.2f}" for case, delta in sorted(moved, key=lambda x: abs(x[1]), reverse=True)[:5])
        if not moved_text:
            moved_text = "no displayed case moved"
        print(f"{before['version']:>5}->{after['version']:<5} avg {avg_delta:+8.2f} tags={tag_text}  {moved_text}")
    print()


def print_tag_summary(ok_by_version, tags):
    print("# Tagged experiment outcomes")
    by_tag = defaultdict(list)
    for version, meta in tags.items():
        run = ok_by_version.get(version)
        parent = ok_by_version.get(meta.get("parent", ""))
        if not run or not parent:
            continue
        delta = avg_for(run) - avg_for(parent)
        moved_cases = []
        for case in CASE_COLUMNS:
            if case in run["scores"] and case in parent["scores"]:
                case_delta = run["scores"][case] - parent["scores"][case]
                if abs(case_delta) >= 0.005:
                    moved_cases.append((case, case_delta))
        for tag in meta["tags"]:
            by_tag[tag].append((version, delta, moved_cases, meta["summary"]))

    for tag, items in sorted(by_tag.items(), key=lambda kv: min(x[1] for x in kv[1])):
        best = min(items, key=lambda x: x[1])
        worst = max(items, key=lambda x: x[1])
        improved = sum(1 for _, delta, _, _ in items if delta < -0.005)
        regressed = sum(1 for _, delta, _, _ in items if delta > 0.005)
        tied = len(items) - improved - regressed
        print(
            f"{tag:28} n={len(items):2d} improved={improved:2d} tied={tied:2d} regressed={regressed:2d} "
            f"best={best[0]}({best[1]:+.2f}) worst={worst[0]}({worst[1]:+.2f})"
        )
    print()


def print_rules(all_runs, ok_runs):
    by_version = {run["version"]: run for run in ok_runs}
    print("# Empirical rules from recorded submissions")
    rules = []
    if "v064" in by_version and "v069" in by_version:
        scarce_gap = by_version["v069"]["scores"]["scarce_couriers_seed401"] - by_version["v064"]["scores"]["scarce_couriers_seed401"]
        rules.append(f"Current v069 is not the displayed floor: v064 is lower by {avg_for(by_version['v069']) - avg_for(by_version['v064']):.2f} avg, almost entirely scarce ({scarce_gap:+.2f}).")
    if "v043" in by_version and "v040" in by_version:
        low_gain = by_version["v043"]["scores"]["low_willingness_seed501"] - by_version["v040"]["scores"]["low_willingness_seed501"]
        rules.append(f"Low willingness has one confirmed jump: accepted-min portfolio v043 moved low by {low_gain:.2f}; later cap/bundle/base tweaks mostly tied or regressed.")
    if "v060" in by_version and "v058" in by_version:
        low_loss = by_version["v060"]["scores"]["low_willingness_seed501"] - by_version["v058"]["scores"]["low_willingness_seed501"]
        scarce_gain = by_version["v060"]["scores"]["scarce_couriers_seed401"] - by_version["v058"]["scores"]["scarce_couriers_seed401"]
        rules.append(f"Aggressive low overlap is dominated: v060 gained scarce {scarce_gain:.2f} but lost low {low_loss:+.2f}.")
    if "v028" in by_version and "v027" in by_version:
        rules.append("Normal profiles responded to accepted-cost/accepted-min modeling; old penalty90 proxy is structurally wrong for duplicate-offer normal cases.")
    failed = [run["version"] for run in all_runs if run["status"] == "failed"]
    if failed:
        rules.append(f"Submission size is a hard operational constraint: {', '.join(failed)} failed at job creation, consistent with files above about 100KB.")
    for rule in rules:
        print(f"- {rule}")
    print()


def main():
    parser = argparse.ArgumentParser(description="Analyze recorded result history and version metadata.")
    parser.add_argument("--runs", default="experiments/platform_runs.csv")
    parser.add_argument("--tags", default="experiments/version_tags.csv")
    parser.add_argument("--current", default="v064")
    parser.add_argument("--limit", type=int, default=12)
    args = parser.parse_args()

    runs = load_runs(args.runs)
    tags = load_tags(args.tags)
    ok_runs = [run for run in runs if run["status"] == "ok" and avg_for(run) is not None]
    ok_by_version = {run["version"]: run for run in ok_runs}

    print_top_runs(ok_runs, args.limit)
    print_case_floors(ok_runs, args.current)
    print_transition_deltas(ok_runs, tags, args.limit)
    print_tag_summary(ok_by_version, tags)
    print_rules(runs, ok_runs)


if __name__ == "__main__":
    main()
