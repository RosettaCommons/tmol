"""Compare matched benchmark_scoring runs on one device before promotion."""

import argparse
from math import isfinite
from pathlib import Path
from statistics import median


def measurements(path):
    results = {}
    for line in path.read_text().splitlines():
        if " median_ms=" not in line:
            continue
        backend, batch, operation, *values = line.split()
        fields = dict(item.split("=", 1) for item in values)
        for metric in ("median_ms", "extra_peak_bytes", "process_peak_bytes"):
            if metric not in fields:
                continue
            key = (backend, batch, operation, metric)
            value = float(fields[metric])
            if (
                not isfinite(value)
                or value < 0
                or key in results
                or (metric == "median_ms" and value == 0)
            ):
                raise ValueError(f"{path} has invalid or duplicate measurement {key}")
            results[key] = value
    if not results:
        raise ValueError(f"{path} has no benchmark results")
    return results


def compare(reference, candidate, tolerance):
    if len(reference) != len(candidate) or len(reference) < 3:
        raise ValueError("Provide at least three matched runs for each build")
    if not isfinite(tolerance) or tolerance < 0:
        raise ValueError("Tolerance must be finite and nonnegative")
    runs = [measurements(p) for p in (*reference, *candidate)]
    if any(run.keys() != runs[0].keys() for run in runs):
        raise ValueError(
            "Every run must have the same backend, batches, operations and metrics"
        )
    failures = []
    for key in sorted(runs[0]):
        base = median(run[key] for run in runs[: len(reference)])
        trial = median(run[key] for run in runs[len(reference) :])
        delta = f"{(trial / base - 1):+.2%}" if base else "zero baseline"
        print(*key, base, trial, delta)
        if trial > base * (1 + tolerance / 100):
            failures.append(" ".join(key))
    return failures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, nargs="+", required=True)
    parser.add_argument("--candidate", type=Path, nargs="+", required=True)
    parser.add_argument("--tolerance-percent", type=float, required=True)
    args = parser.parse_args()
    failures = compare(args.reference, args.candidate, args.tolerance_percent)
    if failures:
        raise SystemExit("Outside tolerance\n" + "\n".join(failures))
