"""Repeat the financial benchmarks in fresh processes. Requires Python 3.9+."""

import argparse
import csv
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import random
from statistics import median, quantiles
import subprocess
import sys


CASES = ("curves", "calibration", "cva", "bermudan", "portfolio")
IDENTITY = ("case", "method", "workers", "backend", "compiled", "width", "rows", "values_count",
            "risks_count", "nodes", "workspace_bytes", "code_bytes", "map_bytes")


def configurations(cases):
    for case in cases:
        yield case, "analytic" if case == "calibration" else "price", 1
        yield case, "bumps", 1
        for method in ("scalar", "simd", "jit", "vector"):
            for workers in (1, 2, 4):
                yield case, method, workers


def orders(cases, rounds, seed):
    """Shuffle each pair of rounds, reversing the sequence in the second."""
    randomizer = random.Random(seed)
    order = list(configurations(cases))
    for index in range(rounds):
        if index % 2:
            order.reverse()
        else:
            randomizer.shuffle(order)
        yield tuple(order)


def check(record, request, smoke):
    if (not isinstance(record, dict) or record.get("suite") != "finance" or
            record.get("smoke") is not smoke or
            tuple(record[k] for k in IDENTITY[:3]) != request):
        raise ValueError(f"Unexpected result for {request}")
    samples = record["samples_ms"]
    if (len(samples) != (1 if smoke else 7) or
            not all(math.isfinite(x) and x > 0 for x in samples + [record["first_ms"]]) or
            not math.isfinite(record["setup_ms"]) or record["setup_ms"] < 0 or
            median(samples) != record["median_ms"]):
        raise ValueError(f"Invalid timings for {request}")
    if (record["value_checks"] != record["values_count"] or record["value_checks"] <= 0 or
            not 0 <= record["risk_checks"] <= record["risks_count"] or
            (record["risks_count"] > 0) != (request[1] != "price") or
            (record["risk_checks"] > 0) != (request[1] != "price") or
            not all(math.isfinite(record[k]) for k in ("value_sum", "risk_sum"))):
        raise ValueError(f"Incomplete validation for {request}")
    for field in ("peak_bytes", "code_bytes", "map_bytes", "workspace_bytes"):
        if type(record[field]) is not int or record[field] < 0:
            raise ValueError(f"Invalid {field} for {request}")


def summarize(records, cases, rounds, smoke):
    """Give each fresh process equal weight, even for the first call."""
    configs = list(configurations(cases))
    groups = defaultdict(list)
    for record in records:
        key = tuple(record[k] for k in IDENTITY[:3])
        check(record, key, smoke)
        groups[key].append(record)
    if set(groups) != set(configs):
        raise ValueError("Missing or unexpected configurations")

    result = {}
    for key in configs:
        batch = groups[key]
        if sorted(r["round"] for r in batch) != list(range(1, rounds+1)):
            raise ValueError(f"Missing or duplicate round for {key}")
        row = {field: batch[0][field] for field in IDENTITY}
        reference = groups[key[0], "bumps", 1][0]
        for r in batch:
            if any(row[k] != r[k] for k in IDENTITY):
                raise ValueError(f"Execution plan changed for {key}")
            if not math.isclose(r["value_sum"], reference["value_sum"], rel_tol=1e-10, abs_tol=1e-9):
                raise ValueError(f"Value checksums disagree for {key}")
            if key[1] != "price" and not math.isclose(r["risk_sum"], reference["risk_sum"],
                                                      rel_tol=1e-7, abs_tol=1e-5):
                raise ValueError(f"Risk checksums disagree for {key}")
        times = [r["median_ms"] for r in batch]
        q1, _, q3 = quantiles(times, n=4, method="inclusive") if rounds > 1 else times*3
        peaks = [r["peak_bytes"] for r in batch]
        if any(peaks) and not all(peaks):
            raise ValueError(f"Inconsistent availability of process peaks for {key}")
        row.update(processes=len(batch), warm_calls=sum(len(r["samples_ms"]) for r in batch),
                   setup_ms=median(r["setup_ms"] for r in batch),
                   first_ms=median(r["first_ms"] for r in batch),
                   cold_ms=median(r["setup_ms"]+r["first_ms"] for r in batch),
                   median_ms=median(times), p25_ms=q1, p75_ms=q3,
                   peak_bytes=median(peaks) if all(peaks) else "",
                   max_peak_bytes=max(peaks) if all(peaks) else "")
        result[key] = row
    for (case, method, workers), row in result.items():
        row["vs_bumps"] = (result[case, "bumps", 1]["median_ms"]/row["median_ms"]
                           if method != "price" else "")
        row["vs_one_worker"] = (result[case, method, 1]["median_ms"]/row["median_ms"]
                                if workers > 1 else "")
    return list(result.values())


def sweep(executable, destination, cases, rounds, seed, smoke):
    program = executable.resolve(strict=True)
    metadata = dict(executable=program.name, sha256=hashlib.sha256(program.read_bytes()).hexdigest(),
                    os=platform.platform(), cpu=platform.processor() or platform.machine(),
                    affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                    cases=list(cases), rounds=rounds, seed=seed, smoke=smoke)
    destination.mkdir(parents=True, exist_ok=True)
    if any((destination / name).exists() for name in ("run.json", "raw.jsonl", "summary.csv")):
        raise ValueError("Choose an output directory without previous sweep files")
    with (destination / "run.json").open("x", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
        f.write("\n")
    records = []
    with (destination / "raw.jsonl").open("x", encoding="utf-8") as f:
        for index, order in enumerate(orders(cases, rounds, seed), 1):
            for position, request in enumerate(order, 1):
                args = [str(program), *map(str, request)]
                if smoke:
                    args.append("--smoke")
                child = subprocess.run(args, stdout=subprocess.PIPE, text=True, check=True)
                record = json.loads(child.stdout)
                check(record, request, smoke)
                record.update(round=index, position=position)
                records.append(record)
                print(json.dumps(record, allow_nan=False), file=f, flush=True)
            print(f"Finished round {index}/{rounds}", flush=True)
    rows = summarize(records, cases, rounds, smoke)
    with (destination / "summary.csv").open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("executable", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--seed", type=int, default=1729)
    parser.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args(argv)
    if args.rounds < 1 or len(args.cases) != len(set(args.cases)):
        parser.error("Use a positive round count and distinct cases")
    try:
        sweep(args.executable, args.output, args.cases, args.rounds, args.seed, args.smoke)
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as error:
        print(f"Financial sweep failed: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
