"""Track median latency from a full adjointforge_measure run. Requires Python 3.9+."""

import argparse
import json
import math
import os
from pathlib import Path
import re


# Bump the schema when the workloads, units or timing method change.
SCHEMA = 1
SAMPLES = 7
LANES = {"scalar": 1, "SSE2": 2, "AVX2": 4, "AVX-512": 8}
RUNNERS = {"Serial": "serial", "Pool 1": "pool_1", "Pool 2": "pool_2", "Pool 4": "pool_4"}
PRICE = ("price_ns", "price_gradient_ns")
SCALAR = "vector_math/scalar/interpreted/standard/"
SERIAL = "parallel_sparse/serial/portfolio_us"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def table(lines, prefix, *headers):
    starts = [i for i, line in enumerate(lines) if line.startswith(prefix)]
    require(len(starts) == 1, f"Expected one '{prefix}' table, found {len(starts)}")
    rows = iter(lines[starts[0]:])
    for pattern in headers:
        line = next(rows, "")
        require(re.fullmatch(pattern, line), f"Expected full {prefix} benchmark, got {line!r}")
    return rows


def numbers(fields):
    values = [float(field) for field in fields]
    require(all(math.isfinite(x) for x in values), f"Nonfinite benchmark data {fields}")
    return values


def parse_log(text):
    # MSBuild indents the tables. Other benchmarks reuse column headings.
    lines = [" ".join(line.split()) for line in text.splitlines() if line.strip()]
    rows = table(lines, "Log-return options",
                 rf"Log-return options, rows 2051, inputs 51, nodes [1-9][0-9]*, samples {SAMPLES}",
                 r"Backend Compilation Math Lanes Price ns Price\+g ns Price err Grad err Checksum")
    times = {}
    line = next(rows, "")
    for backend, width in LANES.items():
        scalar = backend == "scalar"
        if not scalar and line == f"{backend} skipped (backend unavailable)":
            line = next(rows, "")
            continue
        for mode in (["interpreted"] if scalar else ["interpreted", "JIT"]):
            if mode == "JIT" and line == f"{backend} JIT pair skipped (native code unavailable)":
                line = next(rows, "")
                continue
            for policy in (["standard"] if scalar else ["standard", "vectorMath"]):
                name = f"{backend} {mode} {policy} {width}"
                fields = line.split()
                require(len(fields) == 9 and line.startswith(name + " "),
                        f"Expected {name}, got {line!r}")
                price, gradient, p_error, g_error, _ = numbers(fields[4:])
                require(0 <= p_error <= 2e-11 and 0 <= g_error <= 2e-11,
                        f"Invalid pricing errors in {line!r}")
                for operation, median in zip(PRICE, (price, gradient)):
                    times[f"vector_math/{backend}/{mode}/{policy}/{operation}"] = median
                line = next(rows, "")
    require(line.partition(" ")[0] not in LANES, f"Unexpected vector math row {line!r}")

    rows = table(lines, "Issuers ",
                 r"Issuers 128, bonds per issuer 49, years 20, nodes [1-9][0-9]*",
                 rf"Inputs 2560, prices 6272, entries 65804, sweeps 49, scenarios 8, samples {SAMPLES}",
                 "Runner Workspace bytes us/portfolio Speedup Checksum")
    for runner, key in RUNNERS.items():
        line = next(rows, "")
        fields = line.removeprefix(runner + " ").split()
        require(line.startswith(runner + " ") and len(fields) == 4 and fields[2].endswith("x"),
                f"Expected {runner}, got {line!r}")
        median, speedup, _ = numbers([fields[1], fields[2][:-1], fields[3]])
        require(int(fields[0]) > 0 and speedup >= 0, f"Invalid sparse result {line!r}")
        times[f"parallel_sparse/{key}/portfolio_us"] = median
    line = next(rows, "")
    require(line.partition(" ")[0] not in ("Pool", "Serial"), f"Unexpected sparse row {line!r}")
    return times


def speedups(times):
    """Validate a complete run and normalize to its own scalar and serial medians."""
    require(isinstance(times, dict), "Missing benchmark times")
    expected = {f"parallel_sparse/{key}/portfolio_us" for key in RUNNERS.values()}
    expected.update(SCALAR + op for op in PRICE)
    for backend in LANES:
        prefix = f"vector_math/{backend}/"
        if backend == "scalar" or not any(key.startswith(prefix) for key in times):
            continue
        for mode in ["interpreted", "JIT"]:
            if mode == "JIT" and not any(key.startswith(prefix + mode + "/") for key in times):
                continue
            expected.update(f"{prefix}{mode}/{policy}/{op}"
                            for policy in ["standard", "vectorMath"] for op in PRICE)
    require(expected == times.keys(), f"Missing or unexpected metrics {expected ^ times.keys()}")
    for key, value in times.items():
        require(type(value) in (float, int) and math.isfinite(value) and value > 0,
                f"Expected a positive finite median for {key}")
    result = {}
    for key, value in times.items():
        reference = SCALAR + key.split("/")[-1] if key.startswith("vector_math/") else SERIAL
        ratio = times[reference] / value
        require(math.isfinite(ratio) and ratio > 0, f"Invalid speedup for {key}")
        result[key] = ratio
    return result


def label(value):
    require(isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}", value),
            f"Invalid platform or revision label {value!r}")
    return value


def report(text, platform, revision, baseline=None, threshold=20.0):
    require(math.isfinite(threshold) and threshold >= 0, "Invalid threshold percent")
    times = parse_log(text)
    result = {"schema": SCHEMA, "platform": label(platform), "revision": label(revision),
              "samples": SAMPLES, "times": times, "speedups": speedups(times)}
    if baseline is None:
        return result

    require(isinstance(baseline, dict) and type(baseline.get("schema")) is int
            and baseline["schema"] == SCHEMA
            and baseline.get("samples") == SAMPLES, "Incompatible baseline schema or sample count")
    require(baseline.get("platform") == platform, "Incompatible baseline platform")
    previous = baseline.get("times")
    previous_speedups = speedups(previous)
    changes = {}
    for key in times.keys() & previous.keys():
        delta = 100 * (times[key] / previous[key] - 1)
        require(math.isfinite(delta), f"Invalid latency change for {key}")
        changes[key] = round(delta, 6)
    result["comparison"] = {
        "baseline_revision": label(baseline.get("revision")),
        "threshold_percent": threshold,
        "change_percent": changes,
        "regressions": sorted(key for key, delta in changes.items() if delta > threshold),
        "added": sorted(times.keys() - previous.keys()),
        "dropped": sorted(previous.keys() - times.keys()),
        "baseline_speedups": previous_speedups,
    }
    return result


def summary(data):
    lines = [f"### Benchmark medians for `{data['platform']}` at `{data['revision']}`", ""]
    comparison = data.get("comparison")
    if comparison:
        lines.append(f"Against `{comparison['baseline_revision']}`, "
                     f"**{len(comparison['regressions'])} of {len(comparison['change_percent'])}** "
                     f"matched timings increased by more than {comparison['threshold_percent']:g}%.")
    else:
        lines.append("No baseline supplied.")
    lines.extend(["", "Speedups use the scalar price or gradient and the serial portfolio "
                  "from each run. Higher speedups and lower medians are better.", "",
                  "| Metric | Median | Speedup | Prior speedup | Latency change |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    for key, value in data["times"].items():
        prior = change = "-"
        if comparison:
            if key in comparison["added"]:
                change = "Added"
            else:
                prior = f"{comparison['baseline_speedups'][key]:.2f}x"
                change = f"{comparison['change_percent'][key]:+.2f}%"
                if key in comparison["regressions"]:
                    change = f"**{change} slower**"
        lines.append(f"| `{key}` | {value:.2f} | {data['speedups'][key]:.2f}x | {prior} | {change} |")
    if comparison:
        for key in comparison["dropped"]:
            lines.append(f"| `{key}` | - | - | {comparison['baseline_speedups'][key]:.2f}x | Dropped |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--platform", required=True, help="Target label such as Windows-Win32")
    parser.add_argument("--revision", default="local")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--threshold-percent", type=float, default=20.0)
    parser.add_argument("--strict", action="store_true", help="Exit 1 on a regression")
    parser.add_argument("--no-summary", action="store_true", help="Skip GITHUB_STEP_SUMMARY")
    args = parser.parse_args(argv)
    try:
        require(not args.strict or args.baseline, "--strict requires --baseline")
        for source in (args.log, args.baseline):
            if source and args.output.exists() and args.output.samefile(source):
                raise ValueError("Choose an output file distinct from the log and baseline")
        baseline = None
        if args.baseline:
            baseline = json.loads(args.baseline.read_text(encoding="utf-8-sig"))
            require(isinstance(baseline, dict), "Invalid baseline JSON")
        data = report(args.log.read_text(encoding="utf-8-sig"), args.platform, args.revision,
                      baseline, args.threshold_percent)
        args.output.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n",
                               encoding="utf-8")
        markdown = summary(data)
        print(markdown)
        path = os.environ.get("GITHUB_STEP_SUMMARY")
        if path and not args.no_summary:
            with open(path, "a", encoding="utf-8") as file:
                file.write(markdown + "\n")
        return int(args.strict and bool(data["comparison"]["regressions"]))
    except (OSError, ValueError, OverflowError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    raise SystemExit(main())
