from __future__ import annotations

import argparse
import random
from pathlib import Path


def parse_rows(input_text: str):
    lines = input_text.strip().splitlines()
    if not lines:
        return [], []
    header = lines[0]
    rows = []
    for line in lines[1:]:
        parts = line.split("\t")
        if len(parts) < 4:
            continue
        rows.append(parts[:4])
    return header, rows


def write_case(path: Path, header: str, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [header]
    lines.extend("\t".join(row) for row in rows)
    path.write_text("\n".join(lines) + "\n")


def make_low_willingness(rows, factor: float, floor: float):
    out = []
    for task_key, courier, score, willingness in rows:
        w = max(floor, min(0.999, float(willingness) * factor))
        out.append([task_key, courier, score, f"{w:.4f}"])
    return out


def make_low_willingness_shaped(rows, factor: float, floor: float, seed: int, mode: str):
    rng = random.Random(seed)
    scores = sorted(float(row[2]) for row in rows)
    if not scores:
        return []

    def score_rank(value: float) -> float:
        lo = 0
        hi = len(scores)
        while lo < hi:
            mid = (lo + hi) // 2
            if scores[mid] <= value:
                lo = mid + 1
            else:
                hi = mid
        return lo / float(len(scores))

    out = []
    for task_key, courier, score, willingness in rows:
        base = float(willingness) * factor
        rank = score_rank(float(score))
        if mode == "cheap_low":
            # Stress cases where cheap candidates are also less willing.
            shaped = base * (0.72 + 0.56 * rank)
        elif mode == "expensive_low":
            # Stress cases where high-score fallbacks are less willing.
            shaped = base * (1.18 - 0.46 * rank)
        elif mode == "heterogeneous":
            # Preserve the mean roughly while widening the per-candidate spread.
            shaped = base * rng.uniform(0.55, 1.45)
        else:
            raise ValueError(f"unknown shaped low mode: {mode}")
        w = max(floor, min(0.999, shaped))
        out.append([task_key, courier, score, f"{w:.4f}"])
    return out


def make_scarce_couriers(rows, keep_ratio: float, seed: int):
    rng = random.Random(seed)
    couriers = sorted(set(row[1] for row in rows))
    keep_count = max(1, int(round(len(couriers) * keep_ratio)))
    keep = set(rng.sample(couriers, keep_count))
    return [row for row in rows if row[1] in keep]


def make_high_noise(rows, score_sigma: float, seed: int):
    rng = random.Random(seed)
    out = []
    for task_key, courier, score, willingness in rows:
        s = float(score)
        noisy = max(1.0, min(100.0, s + rng.gauss(0.0, score_sigma)))
        out.append([task_key, courier, f"{noisy:.3f}", willingness])
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Create synthetic challenge cases from a base TSV case.")
    parser.add_argument("--input", default="data/large_seed301.txt")
    parser.add_argument("--output-dir", default="synthetic")
    parser.add_argument("--seed", type=int, default=907)
    args = parser.parse_args()

    header, rows = parse_rows(Path(args.input).read_text())
    out_dir = Path(args.output_dir)
    write_case(out_dir / "low_willingness_x035.txt", header, make_low_willingness(rows, 0.35, 0.01))
    write_case(out_dir / "low_willingness_x050.txt", header, make_low_willingness(rows, 0.50, 0.01))
    write_case(
        out_dir / "low_willingness_cheap_low_x045.txt",
        header,
        make_low_willingness_shaped(rows, 0.45, 0.01, args.seed, "cheap_low"),
    )
    write_case(
        out_dir / "low_willingness_expensive_low_x045.txt",
        header,
        make_low_willingness_shaped(rows, 0.45, 0.01, args.seed, "expensive_low"),
    )
    write_case(
        out_dir / "low_willingness_heterogeneous_x045.txt",
        header,
        make_low_willingness_shaped(rows, 0.45, 0.01, args.seed, "heterogeneous"),
    )
    write_case(out_dir / "scarce_couriers_050.txt", header, make_scarce_couriers(rows, 0.50, args.seed))
    write_case(out_dir / "scarce_couriers_060.txt", header, make_scarce_couriers(rows, 0.60, args.seed))
    write_case(out_dir / "high_noise_sigma15.txt", header, make_high_noise(rows, 15.0, args.seed))
    print(f"Wrote synthetic cases to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
