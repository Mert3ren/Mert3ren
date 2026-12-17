"""Count calls that fit a sequential pipeline's per-frame budget."""

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import median


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path(__file__).parent / "example/samples.csv")
    parser.add_argument("--fps", type=float, default=30)
    parser.add_argument("--overhead", nargs="+", type=float, default=[0, 8, 12])
    args = parser.parse_args()
    if (
        args.fps <= 0
        or not math.isfinite(args.fps)
        or any(v < 0 or not math.isfinite(v) for v in args.overhead)
    ):
        parser.error("Use a positive frame rate and nonnegative finite costs")
    groups = defaultdict(list)
    with args.csv.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["case"], row["backend"], row["width"], row["height"])
            latency = float(row["latency_ms"])
            if not math.isfinite(latency) or latency <= 0:
                parser.error("Each latency must be positive and finite")
            groups[key].append(latency)
    if not groups:
        parser.error("No measurements")
    for (case, backend, w, h), samples in groups.items():
        print(f"Case {case} / {backend} / {w}x{h}")
        mid = len(samples) // 2
        if mid:
            print(
                f"  Median by half: {median(samples[:mid]):.2f} -> {median(samples[mid:]):.2f} ms"
            )
        for extra in args.overhead:
            budget = 1000 / args.fps - extra
            count = sum(v <= budget for v in samples)
            print(
                f"  Extra {extra:g} ms | budget {budget:.2f} ms | {count}/{len(samples)} on time"
            )


if __name__ == "__main__":
    main()
