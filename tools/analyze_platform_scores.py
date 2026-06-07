from __future__ import annotations

import json


PLATFORM = {
    "v002": {
        "avg": 2104.72,
        "scores": {
            "high_noise_seed601": 2170.48,
            "large_seed301": 2924.03,
            "large_seed302": 2756.77,
            "low_willingness_seed501": 2827.77,
            "medium_seed201": 1860.52,
            "medium_seed202": 2005.83,
            "medium_seed203": 2109.94,
            "scarce_couriers_seed401": 3172.46,
            "small_seed100": 827.49,
            "tiny_seed42": 391.94,
        },
    },
    "v006": {
        "avg": 932.01,
        "scores": {
            "high_noise_seed601": 725.51,
            "large_seed301": 964.94,
            "large_seed302": 911.88,
            "low_willingness_seed501": 2298.21,
            "medium_seed201": 690.70,
            "medium_seed202": 771.54,
            "medium_seed203": 722.64,
            "scarce_couriers_seed401": 1606.74,
            "small_seed100": 419.37,
            "tiny_seed42": 208.52,
        },
    },
    "v007": {
        "avg": 928.40,
        "scores": {
            "high_noise_seed601": 725.51,
            "large_seed301": 964.94,
            "large_seed302": 911.88,
            "low_willingness_seed501": 2281.55,
            "medium_seed201": 690.70,
            "medium_seed202": 771.54,
            "medium_seed203": 722.64,
            "scarce_couriers_seed401": 1606.74,
            "small_seed100": 400.78,
            "tiny_seed42": 207.70,
        },
    },
    "v011": {
        "avg": 927.86,
        "scores": {
            "high_noise_seed601": 725.51,
            "large_seed301": 964.94,
            "large_seed302": 911.88,
            "low_willingness_seed501": 2281.55,
            "medium_seed201": 690.70,
            "medium_seed202": 771.54,
            "medium_seed203": 722.64,
            "scarce_couriers_seed401": 1606.74,
            "small_seed100": 400.71,
            "tiny_seed42": 202.41,
        },
    },
}


LOCAL_LARGE = {
    "v002": {"score": 399.904, "expected_unaccepted": 28.0416},
    "v006": {"score": 597.952, "expected_unaccepted": 4.311},
    "v007": {"score": 597.952, "expected_unaccepted": 4.311},
    "v011": {"score": 597.952, "expected_unaccepted": 4.311},
}


def implied_penalty(platform_score, local_score, expected_unaccepted):
    if expected_unaccepted <= 1e-9:
        return None
    return (platform_score - local_score) / expected_unaccepted


def main() -> int:
    rows = []
    for version, data in PLATFORM.items():
        scores = data["scores"]
        arithmetic_avg = sum(scores.values()) / len(scores)
        row = {
            "version": version,
            "reported_avg": data["avg"],
            "arithmetic_avg": round(arithmetic_avg, 6),
            "avg_gap_reported_minus_arithmetic": round(data["avg"] - arithmetic_avg, 6),
            "scores": scores,
        }
        if version in LOCAL_LARGE:
            local = LOCAL_LARGE[version]
            row["large_seed301_implied_penalty"] = round(
                implied_penalty(scores["large_seed301"], local["score"], local["expected_unaccepted"]),
                6,
            )
        rows.append(row)

    deltas = []
    versions = ["v002", "v006", "v007", "v011"]
    for before, after in zip(versions, versions[1:]):
        delta = {}
        for case, score in PLATFORM[after]["scores"].items():
            delta[case] = round(score - PLATFORM[before]["scores"][case], 6)
        deltas.append({"from": before, "to": after, "delta_after_minus_before": delta})

    print(json.dumps({"summary": rows, "deltas": deltas}, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

