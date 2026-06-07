from __future__ import annotations

import argparse
import random
from pathlib import Path


def parse_rows(input_text: str):
    lines = input_text.strip().splitlines()
    if not lines:
        return "", []
    header = lines[0]
    rows = []
    for line in lines[1:]:
        parts = line.strip().split("\t")
        if len(parts) >= 4:
            rows.append(parts[:4])
    return header, rows


def row_tasks(row):
    return tuple(task.strip() for task in row[0].split(",") if task.strip())


def write_case(path: Path, header: str, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join([header] + ["\t".join(row) for row in rows]) + "\n")


def make_subcase(rows, task_count: int, courier_factor: float, seed: int):
    rng = random.Random(seed)
    tasks = sorted({task for row in rows for task in row_tasks(row)})
    couriers = sorted({row[1] for row in rows})
    chosen_tasks = set(rng.sample(tasks, min(task_count, len(tasks))))
    courier_count = max(task_count, int(round(task_count * courier_factor)))
    chosen_couriers = set(rng.sample(couriers, min(courier_count, len(couriers))))
    out = []
    for row in rows:
        tasks_in_row = row_tasks(row)
        if row[1] in chosen_couriers and all(task in chosen_tasks for task in tasks_in_row):
            out.append(row)
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Create small/tiny subcases from a larger TSV case.")
    parser.add_argument("--input", default="data/large_seed301.txt")
    parser.add_argument("--output-dir", default="synthetic_small")
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args()

    header, rows = parse_rows(Path(args.input).read_text())
    out_dir = Path(args.output_dir)
    for task_count in [6, 10, 15, 20]:
        for courier_factor in [1.0, 1.2, 1.5, 2.0]:
            for offset in range(args.seeds):
                seed = 1100 + task_count * 10 + int(courier_factor * 10) + offset
                sub_rows = make_subcase(rows, task_count, courier_factor, seed)
                name = f"small_t{task_count:02d}_c{courier_factor:.1f}_s{offset}.txt"
                write_case(out_dir / name, header, sub_rows)
    print(f"Wrote small subcases to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
