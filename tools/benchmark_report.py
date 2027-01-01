"""Track median latency from a full adjointforge_measure run. Requires Python 3.9+."""

import argparse
import json
import math
import os
from pathlib import Path
import re


# Bump the schema when the workloads, units or timing method change.
SCHEMA = 2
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


PROJECTIONS = {"values": ("Ordinary", "Compact"), "jvp": ("Ordinary JVP", "Compact JVP"),
               "gradient": ("Full reverse", "Checkpoint"), "hvp": ("Ordinary HVP", "Checkpoint HVP")}
GRAPHS = {"Arithmetic": 16387, "Mixed": 18435}
SWEEPS = ("Gradient", "JVP", "HVP")
CODE_LIMIT = 16 * 1024 * 1024


def row(rows, pattern):
    line = next(rows, "")
    fields = re.fullmatch(pattern, line)
    require(fields, f"Malformed benchmark row {line!r}, expected {pattern!r}")
    return fields.groups()


def timed(rows, name, key, times, comma=""):
    latency, checksum = numbers(row(rows, rf"{name} (\S+) us/scenario{comma} checksum (\S+)"))
    times[key + "_us"] = latency
    return checksum


PROJECTION_TABLES = (
    ("Dense projection,", "Dense projection, inputs 4, outputs 5, Hessian output 2",
     (("jacobian", "Jacobian", "gradient"), ("hessian", "Hessian", "hvp"))),
    ("Intermediate projection,", "Intermediate projection, day 5475, output 3",
     (("midpoint_gradient", "Gradient", "gradient"), ("midpoint_hvp", "HVP", "hvp"))),
    ("Intermediate Hessian,", "Intermediate Hessian, day 5475, output 3",
     (("midpoint_hessian", "Hessian", "hvp"),)),
)


def projection(lines, times, sizes):
    rows = table(lines, "Days ")
    setup, = numbers(row(rows, rf"Days 10950, scenarios 8, samples {SAMPLES}, plan construction (\S+) ms"))
    require(setup >= 0, "Invalid projection construction time")
    nodes, slots = map(int, row(rows, r"Nodes (\d+), outputs 5, compact slots (\d+)"))
    require(nodes == 153316 and 0 < slots <= nodes, "Unexpected projection graph")
    full, slim = map(int, row(rows, r"Scratch bytes per worker, ordinary (\d+), compact (\d+)"))
    shared, = map(int, row(rows, r"Shared slot map bytes (\d+)"))
    require(full == nodes*8 and slim == slots*8 and shared in (nodes, 2*nodes, 4*nodes),
            "Inconsistent projection storage")
    sizes["projection/slot_map"] = shared
    row(rows, "Workers Ordinary bytes Compact bytes including map")
    for workers in (1, 4, 16):
        row(rows, f"{workers} {workers*full} {shared+workers*slim}")
    if full > slim:
        row(rows, f"First worker count with lower total bytes {1 + shared // (full-slim)}")

    for op, (ordinary, compact) in PROJECTIONS.items():
        name = "compact" if op in ("values", "jvp") else "checkpoint"
        if op == "gradient":
            setup, = numbers(row(rows, r"Reverse blocks [1-9]\d*, nodes per block [1-9]\d*, "
                                       r"plan construction (\S+) ms"))
            require(setup >= 0, "Invalid reverse construction time")
        if op != "values":
            label = "Reverse" if op == "gradient" else op.upper()
            full, slim = map(int, row(rows, rf"{label} scratch bytes per worker, ordinary (\d+), "
                                           rf"{name} (\d+), shared map {shared}"))
            require(full == nodes*(32 if op == "hvp" else 16), "Inconsistent derivative storage")
        key = f"projection/{op}/"
        sizes[key+"ordinary_scratch"] = full
        sizes[key+name+"_scratch"] = slim
        ref = timed(rows, ordinary, key+"ordinary", times)
        test = timed(rows, compact, key+name, times)
        require(math.isclose(ref, test, rel_tol=1e-10, abs_tol=1e-9), f"{op} checksum mismatch")

    for prefix, header, operations in PROJECTION_TABLES:
        if not any(line.startswith(prefix) for line in lines):
            continue
        rows = table(lines, prefix, header)
        for op, label, source in operations:
            key = f"projection/{op}/"
            reference = timed(rows, "Ordinary " + label, key + "ordinary", times)
            result = timed(rows, "Checkpoint " + label, key + "checkpoint", times)
            require(math.isclose(reference, result, rel_tol=1e-10, abs_tol=1e-9),
                    f"{op} checksum mismatch")
            for mode in ("ordinary", "checkpoint"):
                sizes[key+mode+"_scratch"] = sizes[f"projection/{source}/{mode}_scratch"]
        require(next(rows, "").partition(" ")[0] not in ("Ordinary", "Checkpoint"),
                "Unexpected projection row")


def custom_calls(lines, times, sizes, target):
    rows = table(lines, "Call strip,", rf"Call strip, strikes 32, rows 257, samples {SAMPLES}")
    checks = []
    for case, rules in (("Expanded", 0), ("Custom", 32)):
        nodes, scratch = map(int, row(rows, rf"{case} nodes (\d+), rules {rules}, "
                                            r"scalar HVP scratch bytes (\d+)"))
        require(scratch == 32*nodes, "Inconsistent call strip storage")
        key = f"calls/scalar/{case.lower()}"
        sizes[key+"_scratch"] = scratch
        checks.append(timed(rows, case+" scalar", key, times, ","))
        key = f"calls/packed-{target}/{case.lower()}"
        scratch, code = map(int, row(rows, rf"{case} packed HVP scratch bytes (\d+), native code bytes (\d+)"))
        sizes[key+"_scratch"] = scratch
        sizes[key+"_code"] = code
        checks.append(timed(rows, case+" "+target, key, times, ","))
    require(next(rows, "").partition(" ")[0] not in ("Expanded", "Custom"), "Unexpected call strip row")
    require(all(math.isclose(checks[0], v, rel_tol=1e-9, abs_tol=1e-7) for v in checks),
            "Call strip checksum mismatch")


WORKER_CASES = {"Partial": (64, 4096), "Full": (128, 4096),
                "Skew": (8192, 16), "Groups": (262144, 16)}


def worker_times(target, mode):
    for case in WORKER_CASES:
        device = f"{target}/{mode}" if case == "Groups" else "scalar/interpreted"
        for k in (1, 4):
            yield f"workers/{device}/{case.lower()}/pool_{k}_us"


def worker_dispatch(lines, times, target):
    prefix = "Worker dispatch,"
    rows = table(lines, prefix, rf"{prefix} samples {SAMPLES}", "Case Rows Workers Calls Median_us")
    observed = []
    for case, (count, calls) in WORKER_CASES.items():
        if case == "Groups":
            mode, = row(rows, rf"Group plan, {target} (JIT|interpreted)")
            require(target != "scalar" or mode == "interpreted", "Invalid worker group compilation")
        for workers in (1, 4):
            median, = numbers(row(rows, rf"{case} {count} {workers} {calls} (\S+)"))
            observed.append(median)
    require(next(rows, "").partition(" ")[0] not in WORKER_CASES, "Unexpected worker row")
    times.update(zip(worker_times(target, mode), observed))


FINANCE_TITLE = "Financial workloads, fresh processes"
# Full rows, values, sensitivities and checked sensitivities per report.
FINANCE_CASES = {"curves": (4097, 4097, 147492, 144), "calibration": (567, 567, 3402, 3402),
                 "cva": (65536, 21, 10, 10), "bermudan": (513, 513, 11286, 88),
                 "portfolio": (129, 129, 2064, 64)}


def finance_runs():
    for case in FINANCE_CASES:
        yield case, "analytic" if case == "calibration" else "price", 1
        yield case, "bumps", 1
        for method in ("jit", "vector"):
            for workers in (1, 4):
                yield case, method, workers


def finance_key(case, method, workers, target, compiled):
    if method in ("jit", "vector"):
        mode = "JIT" if compiled else "interpreted"
        math_mode = "standard" if method == "jit" else "vectorMath"
        return f"finance/{case}/{target}/{mode}/{math_mode}/pool_{workers}_ms"
    return f"finance/{case}/double/{method}_ms"


def finance(lines, times, sizes, target):
    rows = table(lines, "Financial workloads,", FINANCE_TITLE)
    peaks = set()
    for case, method, workers in finance_runs():
        item = json.loads(next(rows, ""))
        require(isinstance(item, dict), "Expected a financial benchmark record")
        count, values, risks, checks = FINANCE_CASES[case]
        if method == "price":
            risks = checks = 0
        reverse = method in ("jit", "vector")
        backend = target if reverse else "double"
        expected = dict(suite="finance", case=case, method=method, backend=backend,
                        width=LANES.get(backend, 1), workers=workers, rows=count, smoke=False,
                        values_count=values, risks_count=risks, value_checks=values, risk_checks=checks)
        for field, value in expected.items():
            require(type(item.get(field)) is type(value) and item[field] == value,
                    f"Invalid {field} for {case} {method} {workers}")
        compiled = item.get("compiled")
        require(type(compiled) is bool and (not compiled or (reverse and target != "scalar")),
                f"Invalid compilation mode for {case}")
        key = finance_key(case, method, workers, target, compiled)
        samples = item.get("samples_ms")
        require(isinstance(samples, list) and len(samples) == SAMPLES, f"Invalid sample count for {key}")
        for value in samples + [item.get(field) for field in ("first_ms", "median_ms")]:
            require(type(value) in (float, int) and math.isfinite(value) and value > 0,
                    f"Invalid financial duration for {key}")
        require(item["median_ms"] == sorted(samples)[SAMPLES//2], f"Wrong median for {key}")
        for field in ("setup_ms", "max_value_error", "max_risk_error", "value_sum", "risk_sum"):
            value = item.get(field)
            require(type(value) in (float, int) and math.isfinite(value)
                    and (field.endswith("_sum") or value >= 0), f"Invalid {field} for {key}")
        if method in ("price", "analytic"):
            value_sum = item["value_sum"]
            risk_sum = item["risk_sum"]
        if method == "price":
            require(risk_sum == item["max_risk_error"] == 0, f"Unexpected price-only risk for {key}")
        if method == "bumps":
            if case == "calibration":
                require(math.isclose(item["risk_sum"], risk_sum, rel_tol=1e-7, abs_tol=1e-5),
                        "Inconsistent analytic calibration sensitivity checksum")
            risk_sum = item["risk_sum"]
        require(math.isclose(item["value_sum"], value_sum, rel_tol=1e-10, abs_tol=1e-9),
                f"Inconsistent value checksum for {key}")
        if reverse:
            require(math.isclose(item["risk_sum"], risk_sum, rel_tol=1e-7, abs_tol=1e-5),
                    f"Inconsistent sensitivity checksum for {key}")
        for field in ("nodes", "workspace_bytes", "code_bytes", "map_bytes", "peak_bytes"):
            require(type(item.get(field)) is int and item[field] >= 0, f"Invalid {field} for {key}")
        mapping = 4*item["nodes"] if reverse and target != "scalar" else 0
        require((item["nodes"] > 0) == reverse and (item["workspace_bytes"] > 0) == reverse
                and (item["code_bytes"] > 0) == compiled
                and (item["map_bytes"] in (0, mapping) or
                     (item["width"] >= 4 and item["map_bytes"] == 2*mapping)),
                f"Inconsistent plan storage for {key}")
        times[key] = item["median_ms"]
        peaks.add(bool(item["peak_bytes"]))
        if item["peak_bytes"]:
            sizes[key[:-3] + "_peak"] = item["peak_bytes"]
        if reverse:
            for field, suffix in (("workspace", "scratch"), ("code", "code"), ("map", "map")):
                sizes[key[:-3] + "_" + suffix] = item[field + "_bytes"]
    row(rows, "End financial workloads")
    require(len(peaks) == 1, "Incomplete financial process peaks")


def finance_times(times, target):
    for case, method, workers in finance_runs():
        native = finance_key(case, method, 1, target, True)
        yield finance_key(case, method, workers, target, target != "scalar" and native in times)


PROCESS_CASES = ("values", "reverse", "jvp", "hvp")
PROCESS_TITLE = "Process peaks, nodes 131075, fresh processes"


def projection_layouts(nodes):
    # Three inputs and one balance per step. Older compact reports
    # also reserved half a region for the intermediate products.
    balances = 3 + (nodes - 3)//2
    return balances, balances + 128


def process_peaks(lines, sizes, target):
    """Check individual process records, leaving single-run timings in the log."""
    rows = table(lines, "Process peaks,", PROCESS_TITLE)
    prefix = f"process/{target}/"
    nodes = 131075
    width = LANES[target]
    mapping = 4*nodes if width > 1 else 0
    # Older builds retain all primal vectors. Detect the layout once
    # and enforce it throughout the process table, including cold plans.
    values = nodes
    if width >= 4:
        for slots in projection_layouts(nodes):
            start = f"values {target} 1 129 {8*width*slots} {8*nodes} "
            if any(line.startswith(start) for line in lines):
                values = slots
                mapping *= 2
                break
    # The uncompiled reverse sweep stores the three inputs plus two
    # intermediate seeds on SIMD. Scalar replay uses direct indexing.
    slots = dict(values=values, reverse=values + (5 if width > 1 else nodes),
                 jvp=2*nodes, hvp=4*nodes)
    available = set()

    def record(label, peak, *durations):
        require(all(v > 0 for v in numbers(durations)), "Invalid process benchmark duration")
        available.add(peak != "unavailable")
        if peak != "unavailable":
            sizes[prefix + label + "_peak"] = int(peak)

    for op in PROCESS_CASES:
        for workers in (1, 4):
            row(rows, "Operation Backend Workers Rows Workspace_bytes Map_bytes Peak_process_bytes Median_ms")
            scratch = workers * 8 * width * slots[op]
            shared = mapping if op in ("values", "reverse") else 0
            record(f"{op}/pool_{workers}", *row(rows,
                   rf"{op} {target} {workers} 129 {scratch} {shared} (\d+|unavailable) (\S+)"))

    setup, = numbers(row(rows, r"Pool_ms (\S+)"))
    require(setup >= 0, "Invalid process pool setup time")
    row(rows, "Backend Workers Active Rows Workspace_bytes Peak_process_bytes First_ms Median_ms")
    scratch = 4 * 8 * width * slots["reverse"]
    for active in (1, 2, 4):
        record(f"ramp/active_{active}", *row(rows,
               rf"{target} 4 {active} {32*active} {scratch} (\d+|unavailable) (\S+) (\S+)"))

    plans = set()
    for workers in (1, 4):
        header = next(rows, "")
        if header == "Native compilation unavailable":
            continue
        require(width > 1 and header ==
                "Operation Backend Workers Nodes Code_bytes Map_bytes Peak_process_bytes Build_ms",
                "Missing compilation memory measurement")
        code, peak, elapsed = row(rows, rf"compile {target} {workers} {nodes} (\d+) "
                                       rf"{mapping*workers} (\d+|unavailable) (\S+)")
        require(0 < int(code) <= workers*CODE_LIMIT and int(code) % workers == 0,
                "Invalid compiled image size")
        plans.add(int(code) // workers)
        record(f"compile/plans_{workers}", peak, elapsed)
    row(rows, "End process peaks")
    require(len(plans) <= 1, "Inconsistent compiled image size")
    require(len(available) == 1, "Incomplete process peaks")


def process_keys(target):
    prefix = f"process/{target}/"
    for op in PROCESS_CASES:
        for count in (1, 4):
            yield prefix + f"{op}/pool_{count}_peak"
    for count in (1, 2, 4):
        yield prefix + f"ramp/active_{count}_peak"


def packed_reverse(lines, times, sizes, target):
    prefix = "Packed reverse,"
    rows = table(lines, prefix)
    mode, = row(rows, rf"{prefix} {target} (JIT|interpreted), rows 4096, nodes 8195, samples {SAMPLES}")
    key = f"reverse/{target}/{mode}/"
    mapping, code = map(int, row(rows, r"Shared map bytes (\d+), code bytes (\d+)"))
    sizes[key + "map"] = mapping
    sizes[key + "native_code"] = code
    row(rows, "Workers Workspace_bytes Median_ms Total")
    for workers in (1, 4):
        scratch, latency, checksum = row(rows, rf"{workers} (\d+) (\S+) (\S+)")
        times[key + f"pool_{workers}_ms"], total = numbers([latency, checksum])
        require(total == 3704832, "Incorrect balance sum")
        sizes[key + f"pool_{workers}_scratch"] = int(scratch)
    require(not next(rows, "").partition(" ")[0].isdigit(), "Unexpected reverse row")


def discount_exposure(lines, times, sizes, target):
    for groups in (8, 5):
        prefix = f"Discount exposure, groups {groups},"
        rows = table(lines, prefix, rf"{prefix} paths 8195, nodes 7031, samples {SAMPLES}",
                     "Math Engine Backend Workers Groups Paths Nodes Code_bytes Map_bytes Workspace_bytes Median_ms")
        for policy in ("Standard", "Vector"):
            for workers in (1, 4):
                mode, code, mapping, scratch, elapsed = row(
                    rows, rf"{policy} (JIT|interpreted) {target} {workers} {groups} 8195 7031 (\d+) (\d+) (\d+) (\S+)")
                key = f"discount/{target}/{mode}/{groups}/{policy.lower()}/"
                for label, value in (("native_code", code), ("map", mapping)):
                    require(sizes.setdefault(key + label, int(value)) == int(value),
                            f"Worker count changed {label}")
                sizes[key + f"pool_{workers}_scratch"] = int(scratch)
                times[key + f"pool_{workers}_ms"], = numbers([elapsed])
        require(next(rows, "").partition(" ")[0] not in ("Standard", "Vector"), "Unexpected exposure row")


def check_discount_sizes(key, sizes):
    _, backend, mode, groups, _, _ = key.split("/")
    prefix = key.rsplit("/", 1)[0] + "/"
    mapping = 0 if backend == "scalar" else 7031 * (4 if backend == "SSE2" else 8)
    require(sizes.get(prefix + "map") == mapping and
            bool(sizes.get(prefix + "native_code")) == (mode == "JIT"), "Invalid exposure plan size")
    # Each group and the final fold hold 33 statistics and four gradients.
    shared = (int(groups) + 1) * (33 + 4) * 8
    worker = sizes.get(prefix + "pool_1_scratch", 0) - shared
    require(worker > 0 and worker % 8 == 0 and sizes.get(prefix + "pool_4_scratch") == shared + 4*worker,
            "Incorrect exposure workspace scaling")
    return {prefix + "map", prefix + "native_code", key[:-3] + "_scratch"}


def check_reverse_sizes(key, sizes, check_scratch):
    _, backend, mode, label = key.split("/")
    prefix = key.rsplit("/", 1)[0] + "/"
    width = LANES[backend] if backend != "scalar" else 0
    compiled = mode == "JIT"
    workers = 4 if label == "pool_4_ms" else 1
    # Three inputs, one live seed and one incoming intermediate. The
    # JIT reserves sign and unit vectors. Older reports also include a
    # zero vector. Only the current primal layout uses register zero.
    nodes = 8195
    compact = width >= 4 and sizes.get(prefix + "map") == 8*nodes
    values = projection_layouts(nodes) if compact else (nodes,)
    scratch = {workers*(16*nodes + 8*width*(v + 5 + 3*compiled)) for v in values}
    if compiled:
        scratch.add(workers*(16*nodes + 8*width*(min(values) + 5 + 2)))
    require(sizes.get(prefix + "pool_4_scratch") == 4*sizes.get(prefix + "pool_1_scratch", 0),
            "Inconsistent packed reverse pool sizes")
    check_scratch(key, scratch, 16*nodes*workers if width else 0)
    require(sizes.get(prefix + "map") == (8*nodes if compact else 4*nodes if width else 0) and
            (sizes.get(prefix + "native_code") != 0) == compiled,
            "Incorrect packed reverse storage")
    return {prefix + "map", prefix + "native_code", key[:-3] + "_scratch"}


AGGREGATIONS = ("Expanded", "Manual", "Native", "Native4")


def aggregation(lines, times, sizes, target):
    prefix = "Compact aggregation,"
    rows = table(lines, prefix, rf"{prefix} {target}, rows 16384, groups 8, samples {SAMPLES}",
                 "Method Nodes Outputs Workspace_bytes Code_bytes Median_ms Total")
    for method in AGGREGATIONS:
        nodes, outputs = (2677, 553) if method == "Expanded" else (181, 25)
        fields = row(rows, rf"{method} {nodes} {outputs} (\d+) (\d+) (\S+) (\S+)")
        scratch, code = map(int, fields[:2])
        latency, total = numbers(fields[2:])
        require(total == 87265.769653, "Incorrect aggregation checksum")
        mode = "JIT" if code else "interpreted"
        key = f"aggregation/{target}/{mode}/{method.lower()}"
        times[key + "_ms"] = latency
        sizes[key + "_scratch"] = scratch
        sizes[key + "_code"] = code
    require(next(rows, "").partition(" ")[0] not in AGGREGATIONS, "Unexpected aggregation row")


def check_aggregation_size(key, sizes, check_scratch):
    _, backend, mode, label = key.split("/")
    lanes = LANES[backend]
    packed = lanes if backend != "scalar" else 0
    compiled = mode == "JIT"
    expanded = label == "expanded_ms"
    nodes = 2677 if expanded else 181
    workspace = 16 * (nodes*(1+packed) + (packed if compiled else 0))
    worker = workspace + 8*(36+12*lanes)
    workers = 4 if label == "native4_ms" else 1
    scratch = workers*worker + 8*9*589
    if label == "manual_ms":
        scratch = workspace + 8*(32*121+589)
    code = sizes.get(key[:-3] + "_code")
    allowed = {scratch}
    if expanded and packed:
        # Conditions of fixed indicators share the zero seed. Older
        # schema-2 runs used 1,060 live slots or a dense layout.
        # Current 602-slot images construct zero in a register.
        allowed.add(scratch - 8*packed*(nodes - 602))
        for live in (602, 1060):
            allowed.add(scratch - 8*packed*(nodes - live - compiled))
    check_scratch(key, allowed, 16*nodes*workers if packed else 0)
    require((code != 0) == compiled, "Incorrect aggregation code size")
    if not expanded:
        require(code == sizes.get(key.rsplit("/", 1)[0] + "/manual_code"), "Inconsistent compact plan")


REDUCTIONS = ("Tiled", "Reduced", "Reduced4")


def loop_reduction(lines, times, sizes, target):
    prefix = "Loop reduction,"
    rows = table(lines, prefix)
    mode, = row(rows, rf"{prefix} {target} (JIT|interpreted), rows 32768, groups 8, samples {SAMPLES}")
    require(target != "scalar" or mode == "interpreted", "Invalid scalar loop compilation")
    row(rows, "Method Workspace_bytes Median_ms Total")
    for method in REDUCTIONS:
        scratch, latency, checksum = row(rows, rf"{method} (\d+) (\S+) (\S+)")
        key = f"reduction/{target}/{mode}/{method.lower()}"
        times[key + "_ms"], total = numbers([latency, checksum])
        require(total == 90538.553760, "Incorrect loop reduction checksum")
        sizes[key + "_scratch"] = int(scratch)
    require(next(rows, "").partition(" ")[0] not in REDUCTIONS, "Unexpected loop reduction row")


def reduction_sizes(key):
    _, backend, mode, _ = key.split("/")
    lanes = LANES[backend]
    packed = lanes if backend != "scalar" else 0
    workspace = 16 * (353*(1+packed) + (packed if mode == "JIT" else 0))
    worker = workspace + 8*(96+lanes*16)
    fold = 8*9*113
    return {"tiled": workspace + 8*(32*241+113), "reduced": worker+fold, "reduced4": 4*worker+fold}


def repeated_projection(lines, times, sizes, target):
    prefix = "Repeated projection, requested "
    require(sum(s.startswith("Repeated projection,") for s in lines) == 2,
            "Expected both repeated projection runs")
    key = f"repeated/{target}/"
    count = 262145
    factor = 1 - 1/1048576
    slope = -math.expm1(count*math.log(factor))/(count*(1-factor))
    for mode in ("interpreted", "JIT"):
        label = prefix + mode
        rows = table(lines, label)
        compiled, = row(rows, label + rf", steps 262144, rows 8, block 64, backend {target}, "
                                    r"block HVP JIT (yes|no)")
        code, workspace = map(int, row(rows, r"Recorded nodes 134, code bytes (\d+), "
                                            r"workspace bytes (\d+), batch bytes 704"))
        setup, seconds = numbers(row(rows, rf"Plan setup us (\S+), samples {SAMPLES}, "
                                           r"median replay seconds (\S+)"))
        require(setup >= 0 and seconds > 0, "Invalid repeated projection timing")
        active = compiled == "yes"
        require(not active or (mode == "JIT" and target != "scalar"), "Unexpected compiled block")
        require((code > 0) == active, "Inconsistent repeated projection code size")
        row(rows, "Payment Direction Loss Gradient HVP")
        for i in range(8):
            x, v = 0.875 + i/8, i/4 - 0.75
            residual = slope*x - 0.125
            expected = (x, v, 0.5*residual*residual, slope*residual, slope*slope*v)
            actual = numbers(next(rows, "").split())
            require(len(actual) == 5 and all(math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
                                             for a, b in zip(actual, expected)),
                    "Incorrect repeated projection scenario")
        following = next(rows, "").split()
        require(len(following) != 5 or not re.fullmatch(r"[0-9.]+", following[0]),
                "Unexpected repeated projection scenario")
        if mode == "JIT" and not active:
            require(workspace == sizes[key+"interpreted_scratch"], "Inconsistent fallback size")
            continue
        times[key+mode+"_ms"] = 1000*seconds
        sizes[key+mode+"_scratch"] = workspace
        if active:
            sizes[key+"JIT_code"] = code
    sizes["repeated/batch"] = 704


def compilation(lines, times, sizes, backends):
    rows = table(lines, "JIT construction,", rf"JIT construction, steps 8192, samples {SAMPLES}",
                 "Model Backend Sweep Nodes CodeBytes MedianUs NsPerNode")
    for graph, nodes in GRAPHS.items():
        for backend in backends:
            for sweep in SWEEPS:
                name = f"{graph} {backend} {sweep}"
                line = next(rows, "")
                if line == name + " skipped (native code unavailable)":
                    continue
                fields = line.split()
                require(len(fields) == 7 and line.startswith(f"{name} {nodes} "),
                        f"Expected {name}, got {line!r}")
                code = int(fields[4])
                latency, per_node = numbers(fields[5:])
                require(0 < code <= CODE_LIMIT and per_node > 0 and
                        abs(1000*latency/nodes - per_node) < 0.01, f"Invalid JIT row {line!r}")
                key = f"jit/{graph.lower()}/{backend}/{sweep.lower()}"
                times[key+"_us"] = latency
                sizes[key+"_code"] = code
    require(next(rows, "").partition(" ")[0] not in GRAPHS, "Unexpected JIT row")


# New logs identify the preparation sample count. Older schema 2 logs
# still supply all of the original metrics and serve as partial baselines.
PREPARATION = {"Record": 524293, "Reserved": 524293, "Composed": 524293,
               "Snapshot": 524294, "Prefix": 3, "Schedule": 524294, "Save": 524294,
               "SaveInto": 524294, "Load": 524294, "Optimize": 262149,
               "Unique": 262147, "Constants": 5}
TRANSFER = ("Ordered", "Interleaved")
SPARSE_LAYOUTS = {"Complete": 524290, "Unused": 524291}
POOLS = ("Values", "JVP", "Gradient", "HVP")
COLD = ((4, 1), (4, 4), (1, 4))
BUDGET = "jit_budget/SSE2/"


def sparse_projection(lines, times, sizes):
    rows = table(lines, "Sparse projection,",
                 rf"Sparse projection, accounts 8, observations 9, days per period 1024, samples {SAMPLES}",
                 "Nodes 147473, entries 144, sweeps 9, shared map 147473")
    slots, blocks, width = map(int, row(rows, r"Slots (\d+), blocks (\d+), block size (\d+)"))
    require(0 < slots <= 256 and width > 0 and blocks == (147456+width-1)//width,
            "Inconsistent sparse checkpoint schedule")
    sizes["sparse_projection/slot_map"] = 147473
    row(rows, "Mode Workers WorkspaceBytes MedianUs")
    for n in (1, 4):
        for mode in ("Ordinary", "Checkpoint"):
            size, duration = row(rows, rf"{mode} {n} (\d+) (\S+)")
            key = f"sparse_projection/workers_{n}/{mode.lower()}"
            sizes[key+"_scratch"] = int(size)
            times[key+"_us"], = numbers([duration])
            words = (n+1)*147473
            if mode == "Checkpoint":
                words = slots*blocks + width + (n-1)*(slots + (width if blocks > 1 else 0))
            require(int(size) == 8*words, "Inconsistent sparse projection storage")
    require(next(rows, "").partition(" ")[0] not in ("Ordinary", "Checkpoint"),
            "Unexpected sparse projection row")


def extended(lines, times, sizes, backends):
    rows = table(lines, "Graph preparation,", rf"Graph preparation, steps 262144, samples {SAMPLES}",
                 "Operation ResultNodes PeakAdditionalBytes MedianMs")
    for name, nodes in PREPARATION.items():
        peak, duration = row(rows, rf"{name} {nodes} (\d+) (\S+)")
        key = "preparation/" + name.lower()
        sizes[key + "_peak"] = int(peak)
        latency, = numbers([duration])
        require(latency >= 0, "Invalid graph preparation time")
        if name != "Prefix":  # Can round to zero at millisecond precision.
            times[key + "_ms"] = latency
    require(next(rows, "").partition(" ")[0] not in PREPARATION, "Unexpected preparation row")

    if any(line.startswith("Sparse planning,") for line in lines):
        rows = table(lines, "Sparse planning,", rf"Sparse planning, steps 262144, samples {SAMPLES}",
                     "Layout Nodes PeakAdditionalBytes MedianUs")
        for layout, nodes in SPARSE_LAYOUTS.items():
            peak, duration = row(rows, rf"{layout} {nodes} (\d+) (\S+)")
            key = "sparse_planning/" + layout.lower()
            sizes[key + "_peak"] = int(peak)
            times[key + "_us"], = numbers([duration])
        require(next(rows, "").partition(" ")[0] not in SPARSE_LAYOUTS, "Unexpected sparse planning row")

    if any(line.startswith("Sparse projection,") for line in lines):
        sparse_projection(lines, times, sizes)

    if any(line.startswith("Recording transfer,") for line in lines):
        rows = table(lines, "Recording transfer,", rf"Recording transfer, steps 262144, samples {SAMPLES}",
                     "Operation ResultNodes PeakAdditionalBytes MedianMs")
        for layout in TRANSFER:
            peak, duration = row(rows, rf"{layout} 524294 (\d+) (\S+)")
            key = "transfer/" + layout.lower()
            sizes[key + "_peak"] = int(peak)
            times[key + "_ms"], = numbers([duration])
        require(next(rows, "").partition(" ")[0] not in TRANSFER, "Unexpected transfer row")

    rows = table(lines, "Parallel projection,",
                 f"Parallel projection, shared map bytes {sizes['projection/slot_map']}",
                 "Operation Workers PoolScratchBytes MedianUsPerScenario")
    for workers in (1, 4):
        for op in POOLS:
            size, duration = row(rows, rf"{op} {workers} (\d+) (\S+)")
            key = f"projection_pool/{op.lower()}/pool_{workers}"
            sizes[key + "_scratch"] = int(size)
            times[key + "_us"], = numbers([duration])
    require(next(rows, "").partition(" ")[0] not in POOLS, "Unexpected pool row")

    rows = table(lines, "Call strip archives", "Call strip archives", "Model Bytes SaveUs LoadUs")
    for case in ("Expanded", "Custom"):
        size, save, load = row(rows, rf"{case} (\d+) (\S+) (\S+)")
        key = "archive/" + case.lower()
        sizes[key] = int(size)
        times[key + "/save_us"], times[key + "/load_us"] = numbers([save, load])
    require(next(rows, "").partition(" ")[0] not in ("Expanded", "Custom"), "Unexpected archive row")

    rows = table(lines, "Cold HVP cache,")
    backend = backends[-1] if backends else "scalar"
    mode, = row(rows, rf"Cold HVP cache, 4 requests, 12289 nodes per model, samples {SAMPLES}, "
                      rf"{backend} (JIT|interpreted)")
    row(rows, "Keys Callers MedianUs")
    for keys, callers in COLD:
        key = f"cold_cache/{backend}/{mode}/keys_{keys}_callers_{callers}_us"
        times[key], = numbers(row(rows, rf"{keys} {callers} (\S+)"))
    require(not re.match(r"\d+ \d+ ", next(rows, "")), "Unexpected cache row")

    rows = table(lines, "Shared JIT preparation,", rf"Shared JIT preparation, steps 8192, samples {SAMPLES}",
                 "Model Backend SeparateBytes SharedBytes SeparateUs SharedUs")
    for graph in GRAPHS:
        for target in backends:
            name = f"{graph} {target}"
            line = next(rows, "")
            if line == name + " skipped (native code unavailable)":
                continue
            fields = line.removeprefix(name + " ").split()
            require(len(fields) == 4 and line.startswith(name + " "), f"Invalid shared JIT row {line!r}")
            key = f"jit_group/{graph.lower()}/{target}/"
            sizes[key + "separate_code"], sizes[key + "shared_code"] = map(int, fields[:2])
            times[key + "separate_us"], times[key + "shared_us"] = numbers(fields[2:])
    require(next(rows, "").partition(" ")[0] not in GRAPHS, "Unexpected shared JIT row")

    if "jit/arithmetic/SSE2/hvp_us" in times or any(s.startswith("SSE2 HVP budget,") for s in lines):
        rows = table(lines, "SSE2 HVP budget,", "SSE2 HVP budget, nodes 180001",
                     "Operation CodeBytes MedianUs")
        for op in ("Product", "Difference"):
            code, duration = row(rows, rf"{op} (\d+) (\S+)")
            sizes[BUDGET + op.lower() + "_code"] = int(code)
            times[BUDGET + op.lower() + "_us"], = numbers([duration])
        require(next(rows, "").partition(" ")[0] not in ("Product", "Difference"), "Unexpected budget row")


def extended_times(times, backends):
    expected = {f"preparation/{name.lower()}_ms" for name in PREPARATION if name != "Prefix"}
    if "transfer/ordered_ms" in times:
        expected.update(f"transfer/{name.lower()}_ms" for name in TRANSFER)
    if "sparse_planning/complete_us" in times:
        expected.update(f"sparse_planning/{name.lower()}_us" for name in SPARSE_LAYOUTS)
    if "sparse_projection/workers_1/ordinary_us" in times:
        expected.update(f"sparse_projection/workers_{n}/{mode}_us"
                        for n in (1, 4) for mode in ("ordinary", "checkpoint"))
    expected.update(f"projection_pool/{op.lower()}/pool_{n}_us" for op in POOLS for n in (1, 4))
    expected.update(f"archive/{case}/{op}_us" for case in ("expanded", "custom") for op in ("save", "load"))
    backend = backends[-1] if backends else "scalar"
    prefix = f"cold_cache/{backend}/"
    mode = "JIT" if backends and any(k.startswith(prefix + "JIT/") for k in times) else "interpreted"
    expected.update(f"{prefix}{mode}/keys_{k}_callers_{n}_us" for k, n in COLD)
    for graph in GRAPHS:
        for target in backends:
            if all(f"jit/{graph.lower()}/{target}/{s.lower()}_us" in times for s in SWEEPS):
                expected.update(f"jit_group/{graph.lower()}/{target}/{case}_us"
                                for case in ("shared", "separate"))
    if "jit/arithmetic/SSE2/hvp_us" in times:
        expected.update(BUDGET + op + "_us" for op in ("product", "difference"))
    return expected


def check_extended_sizes(sizes):
    require(sizes["preparation/saveinto_peak"] == 0, "Unexpected allocation with reusable storage")
    require(sizes.get(BUDGET + "product_code", 0) == 0, "Expected native code fallback")
    for case in ("expanded", "custom"):
        nodes = sizes[f"calls/scalar/{case}_scratch"] // 32
        require(sizes[f"archive/{case}"] == 16*nodes + 28, "Inconsistent call strip archive")
    for op in PROJECTIONS:
        mode = "compact" if op in ("values", "jvp") else "checkpoint"
        for n in (1, 4):
            require(sizes[f"projection_pool/{op}/pool_{n}_scratch"] ==
                    n * sizes[f"projection/{op}/{mode}_scratch"], "Inconsistent pool storage")
    for key in sizes:
        if key.startswith("jit_group/") and key.endswith("shared_code"):
            group = key.removesuffix("shared_code")
            single = group.replace("jit_group/", "jit/")
            codes = [sizes.get(single + sweep.lower() + "_code", 0) for sweep in SWEEPS]
            require(all(codes) and sizes[key] == codes[-1] and sizes[group + "separate_code"] == sum(codes),
                    "Inconsistent shared plan sizes")


def simd_backends(times):
    return [b for b in LANES if b != "scalar" and any(k.startswith(f"vector_math/{b}/") for k in times)]


def validate_sizes(times, sizes):
    require(isinstance(sizes, dict), "Missing benchmark byte counts")
    expected = {"projection/slot_map"}
    # Earlier schema-2 builds allocated separate scalar recovery arrays.
    # Require one consistent layout across all methods and worker counts.
    layouts = {False, True}

    def check_scratch(key, separate, saved):
        observed = sizes.get(key[:-3] + "_scratch")
        valid = {reuse for reuse in layouts if observed in {n - reuse*saved for n in separate}}
        require(valid, f"Incorrect or inconsistent workspace size for {key}")
        layouts.intersection_update(valid)

    peaks = any(key.startswith("finance/") and key.endswith("_peak") for key in sizes)
    for key in times:
        if not key.startswith("finance/"):
            continue
        if peaks:
            expected.add(key[:-3] + "_peak")
        if "/double/" not in key:
            expected.update(key[:-3] + tag for tag in ("_scratch", "_code", "_map"))
            require(bool(sizes.get(key[:-3] + "_code")) == ("/JIT/" in key),
                    f"Inconsistent financial code size for {key}")
    if any(key.startswith("process/") for key in sizes):
        backends = simd_backends(times)
        target = backends[-1] if backends else "scalar"
        expected.update(process_keys(target))
        if backends:
            for n in (1, 4):
                key = f"process/{target}/compile/plans_{n}_peak"
                if key in sizes:
                    expected.add(key)
    if any(key.startswith("repeated/") for key in times):
        expected.add("repeated/batch")
        require(sizes.get("repeated/batch") == 704, "Incorrect recurrence batch size")
        for key in times:
            if key.startswith("repeated/"):
                scratch = key[:-3] + "_scratch"
                expected.add(scratch)
                target = key.split("/")[1]
                width = LANES[target] if target != "scalar" else 0
                workspace = 134*32*(1+width)
                if key.endswith("/JIT_ms"):
                    expected.add(key[:-3] + "_code")
                    workspace += 16*width
                check_scratch(key, {workspace}, 134*32 if width else 0)
    for key in times:
        if key.startswith("discount/"):
            expected.update(check_discount_sizes(key, sizes))
        if key.startswith("reverse/"):
            expected.update(check_reverse_sizes(key, sizes, check_scratch))
        if key.startswith("aggregation/"):
            expected.update({key[:-3] + "_scratch", key[:-3] + "_code"})
            check_aggregation_size(key, sizes, check_scratch)
        if key.startswith("reduction/"):
            scratch = key[:-3] + "_scratch"
            expected.add(scratch)
            method = key[:-3].split("/")[-1]
            workers = 4 if method == "reduced4" else 1
            saved = 16*353*workers if key.split("/")[1] != "scalar" else 0
            check_scratch(key, {reduction_sizes(key)[method]}, saved)
        if key.startswith(("projection/", "calls/", "sparse_projection/")):
            expected.add(key[:-3] + "_scratch")
        if key.startswith(("jit/", "calls/packed-", "jit_group/", "jit_budget/")):
            expected.add(key[:-3] + "_code")
        if key.startswith("projection_pool/"):
            expected.add(key[:-3] + "_scratch")
    if "preparation/record_ms" in times:
        expected.update(f"preparation/{name.lower()}_peak" for name in PREPARATION)
        expected.update({"archive/expanded", "archive/custom"})
        if "sparse_planning/complete_us" in times:
            expected.update(f"sparse_planning/{name.lower()}_peak" for name in SPARSE_LAYOUTS)
        if "sparse_projection/workers_1/ordinary_us" in times:
            expected.add("sparse_projection/slot_map")
        if "transfer/ordered_ms" in times:
            expected.update(f"transfer/{name.lower()}_peak" for name in TRANSFER)
    require(expected == sizes.keys(), "Missing or unexpected byte counts")
    for key, value in sizes.items():
        optional = ((key.startswith("finance/") and key.endswith(("_map", "_code"))) or
                    (key.startswith(("reverse/", "discount/")) and key.endswith(("_code", "/map"))) or
                    (key.startswith(("calls/", "aggregation/")) and key.endswith("_code")) or
                    key in ("preparation/saveinto_peak", BUDGET + "product_code"))
        require(type(value) is int and value >= (0 if optional else 1), f"Invalid byte count for {key}")
        if key.endswith("_code"):
            limit = 3*CODE_LIMIT if key.endswith("separate_code") else CODE_LIMIT
            require(value <= limit, f"Invalid native code budget for {key}")
    if "preparation/record_ms" in times:
        check_extended_sizes(sizes)
    for _, _, operations in PROJECTION_TABLES:
        for op, _, source in operations:
            for mode in ("ordinary", "checkpoint"):
                key = f"projection/{op}/{mode}_scratch"
                if key in sizes:
                    require(sizes[key] == sizes[f"projection/{source}/{mode}_scratch"],
                            "Inconsistent projection scratch")


def reference_key(key):
    if key.startswith("finance/"):
        if key.endswith("/price_ms"):
            return None
        return "/".join(key.split("/")[:2]) + "/double/bumps_ms"
    if key.startswith("vector_math/"):
        return SCALAR + key.split("/")[-1]
    if key.startswith(("projection/", "sparse_projection/")):
        return key.rsplit("/", 1)[0] + "/ordinary_us"
    if key.startswith("workers/"):
        return key.rsplit("/", 1)[0] + "/pool_1_us"
    if key.startswith(("reverse/", "discount/")):
        return key.rsplit("/", 1)[0] + "/pool_1_ms"
    if key.startswith("aggregation/"):
        return None if key.endswith("/expanded_ms") else key.rsplit("/", 1)[0] + "/manual_ms"
    if key.startswith("reduction/"):
        return key.rsplit("/", 1)[0] + "/tiled_ms"
    if key.startswith("repeated/"):
        return key.rsplit("/", 1)[0] + "/interpreted_ms"
    if key.startswith("calls/"):
        return key.rsplit("/", 1)[0] + "/expanded_us"
    if key.startswith("projection_pool/"):
        return key.rsplit("/", 1)[0] + "/pool_1_us"
    if key.startswith("archive/"):
        return "archive/expanded/" + key.split("/")[-1]
    if key.startswith("transfer/"):
        return "preparation/snapshot_ms"
    if key.startswith("preparation/"):
        if key in ("preparation/record_ms", "preparation/reserved_ms", "preparation/composed_ms"):
            return "preparation/reserved_ms"
        if key in ("preparation/save_ms", "preparation/saveinto_ms"):
            return "preparation/save_ms"
        return None
    if key.startswith("jit_group/"):
        return key.rsplit("/", 1)[0] + "/separate_us"
    if key.startswith("cold_cache/") and "/keys_4_" in key:
        return key.rsplit("/", 1)[0] + "/keys_4_callers_1_us"
    if key.startswith("parallel_sparse/"):
        return SERIAL
    return None


def parse_log(text, require_extended=False):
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
    sizes = {}
    backends = simd_backends(times)
    projection(lines, times, sizes)
    custom_calls(lines, times, sizes, backends[-1] if backends else "scalar")
    compilation(lines, times, sizes, backends)
    if require_extended or any(s.startswith("Worker dispatch,") for s in lines):
        worker_dispatch(lines, times, backends[-1] if backends else "scalar")
    if require_extended or any(s.startswith("Financial workloads,") for s in lines):
        finance(lines, times, sizes, backends[-1] if backends else "scalar")
    if require_extended or any(s.startswith("Process peaks,") for s in lines):
        process_peaks(lines, sizes, backends[-1] if backends else "scalar")
    if require_extended or any(s.startswith("Discount exposure,") for s in lines):
        discount_exposure(lines, times, sizes, backends[-1] if backends else "scalar")
    if require_extended or any(s.startswith("Packed reverse,") for s in lines):
        packed_reverse(lines, times, sizes, backends[-1] if backends else "scalar")
    if require_extended or any(s.startswith("Compact aggregation,") for s in lines):
        aggregation(lines, times, sizes, backends[-1] if backends else "scalar")
    if require_extended or any(s.startswith("Loop reduction,") for s in lines):
        loop_reduction(lines, times, sizes, backends[-1] if backends else "scalar")
    if require_extended or any(s.startswith("Repeated projection,") for s in lines):
        repeated_projection(lines, times, sizes, backends[-1] if backends else "scalar")
    if require_extended or any(s.startswith("Graph preparation,") and ", samples " in s for s in lines):
        extended(lines, times, sizes, backends)
    if require_extended:
        for prefix, _, operations in PROJECTION_TABLES:
            require(f"projection/{operations[0][0]}/ordinary_us" in times, f"Missing {prefix} table")
        require("transfer/ordered_ms" in times, "Missing recording transfer")
        require("sparse_planning/complete_us" in times, "Missing sparse planning")
        require("sparse_projection/workers_1/ordinary_us" in times, "Missing sparse projection")
    validate_sizes(times, sizes)
    return times, sizes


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
    backends = simd_backends(times)
    for op in PROJECTIONS:
        mode = "compact" if op in ("values", "jvp") else "checkpoint"
        expected.update(f"projection/{op}/{case}_us" for case in ("ordinary", mode))
    for _, _, operations in PROJECTION_TABLES:
        if f"projection/{operations[0][0]}/ordinary_us" in times:
            expected.update(f"projection/{op}/{mode}_us" for op, _, _ in operations
                            for mode in ("ordinary", "checkpoint"))
    target = backends[-1] if backends else "scalar"
    if any(key.startswith("finance/") for key in times):
        expected.update(finance_times(times, target))
    if any(key.startswith("workers/") for key in times):
        mode = "JIT" if backends and f"workers/{target}/JIT/groups/pool_1_us" in times else "interpreted"
        expected.update(worker_times(target, mode))
    if any(key.startswith("discount/") for key in times):
        for groups in (8, 5):
            for policy in ("standard", "vector"):
                suffix = f"{groups}/{policy}/pool_"
                mode = "JIT" if backends and f"discount/{target}/JIT/{suffix}1_ms" in times else "interpreted"
                expected.update(f"discount/{target}/{mode}/{suffix}{k}_ms" for k in (1, 4))
    if any(key.startswith("reverse/") for key in times):
        mode = "JIT" if backends and f"reverse/{target}/JIT/pool_1_ms" in times else "interpreted"
        expected.update(f"reverse/{target}/{mode}/pool_{k}_ms" for k in (1, 4))
    if any(key.startswith("aggregation/") for key in times):
        for method in AGGREGATIONS:
            source = "expanded" if method == "Expanded" else "manual"
            mode = "JIT" if backends and f"aggregation/{target}/JIT/{source}_ms" in times else "interpreted"
            expected.add(f"aggregation/{target}/{mode}/{method.lower()}_ms")
    if any(key.startswith("reduction/") for key in times):
        mode = "JIT" if backends and f"reduction/{target}/JIT/tiled_ms" in times else "interpreted"
        expected.update(f"reduction/{target}/{mode}/{method.lower()}_ms" for method in REDUCTIONS)
    if any(key.startswith("repeated/") for key in times):
        expected.add(f"repeated/{target}/interpreted_ms")
        if backends and f"repeated/{target}/JIT_ms" in times:
            expected.add(f"repeated/{target}/JIT_ms")
    packed = "packed-" + target
    expected.update(f"calls/{target}/{case}_us" for target in ("scalar", packed)
                    for case in ("expanded", "custom"))
    candidates = {f"jit/{model.lower()}/{backend}/{sweep.lower()}_us"
                  for model in GRAPHS for backend in backends for sweep in SWEEPS}
    expected.update(candidates & times.keys())
    if "preparation/record_ms" in times:
        expected.update(extended_times(times, backends))
    require(expected == times.keys(), f"Missing or unexpected metrics {expected ^ times.keys()}")
    for key, value in times.items():
        require(type(value) in (float, int) and math.isfinite(value) and value > 0,
                f"Expected a positive finite median for {key}")
    result = {}
    for key, value in times.items():
        reference = reference_key(key)
        if reference is None:
            continue
        ratio = times[reference] / value
        require(math.isfinite(ratio) and ratio > 0, f"Invalid speedup for {key}")
        result[key] = ratio
    return result


def label(value):
    require(isinstance(value, str) and re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}", value),
            f"Invalid platform or revision label {value!r}")
    return value


def validate_environment(data):
    require(isinstance(data, dict) and set(data) == {"compiler", "build", "bits", "logical_cpus", "cpu"},
            "Invalid measurement environment")
    for key in ("compiler", "build"):
        label(data[key])
    require(type(data["bits"]) is int and data["bits"] in (32, 64), "Invalid target width")
    require(type(data["logical_cpus"]) is int and 0 <= data["logical_cpus"] < 2**32,
            "Invalid logical CPU count")
    require(isinstance(data["cpu"], str) and re.fullmatch(r"[a-zA-Z0-9 .()+@_/-]{1,48}", data["cpu"])
            and data["cpu"].strip(), "Invalid CPU brand")


def environment(text, required):
    rows = [" ".join(line.split()) for line in text.splitlines()
            if line.lstrip().startswith("Measurement environment")]
    if not rows and not required:
        return None
    require(len(rows) == 1, "Expected one measurement environment")
    match = re.fullmatch(r"Measurement environment, compiler (\S+), build (\S+), bits (32|64), "
                         r"logical CPUs ([0-9]{1,10}), CPU (.+)", rows[0])
    require(match, "Invalid measurement environment")
    compiler, build, bits, count, cpu = match.groups()
    data = {"compiler": compiler, "build": build, "bits": int(bits), "logical_cpus": int(count), "cpu": cpu}
    validate_environment(data)
    return data


def describe_environment(data):
    validate_environment(data)
    logical = str(data["logical_cpus"]) if data["logical_cpus"] else "unknown"
    return (f"{data['compiler']}, {data['build']}, {data['bits']}-bit, "
            f"{logical} logical CPUs, {data['cpu']}")


def report(text, platform, revision, baseline=None, threshold=20.0, require_extended=False):
    require(math.isfinite(threshold) and threshold >= 0, "Invalid threshold percent")
    times, sizes = parse_log(text, require_extended)
    if require_extended and platform in ("Linux-x64", "Windows-x64", "Windows-Win32"):
        require(any(k.startswith("process/") for k in sizes), "Missing platform memory counters")
        require(any(k.startswith("finance/") and k.endswith("_peak") for k in sizes),
                "Missing financial memory counters")
    result = {"schema": SCHEMA, "platform": label(platform), "revision": label(revision),
              "samples": SAMPLES, "times": times, "speedups": speedups(times), "bytes": sizes}
    host = environment(text, require_extended)
    if host:
        result["environment"] = host
    if baseline is None:
        return result

    require(isinstance(baseline, dict) and type(baseline.get("schema")) is int
            and baseline["schema"] == SCHEMA
            and baseline.get("samples") == SAMPLES, "Incompatible baseline schema or sample count")
    require(baseline.get("platform") == platform, "Incompatible baseline platform")
    previous = baseline.get("times")
    previous_speedups = speedups(previous)
    previous_sizes = baseline.get("bytes")
    validate_sizes(previous, previous_sizes)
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
        "change_bytes": {key: sizes[key] - previous_sizes[key] for key in sizes.keys() & previous_sizes.keys()},
        "dropped_bytes": sorted(previous_sizes.keys() - sizes.keys()),
    }
    if "environment" in baseline:
        validate_environment(baseline["environment"])
        result["comparison"]["baseline_environment"] = dict(baseline["environment"])
    return result


def ratio(values, key):
    return f"{values[key]:.2f}x" if key in values else "-"


def summary(data):
    lines = [f"### Benchmark medians for `{data['platform']}` at `{data['revision']}`", ""]
    comparison = data.get("comparison")
    current = data.get("environment")
    previous = comparison.get("baseline_environment") if comparison else None
    if current:
        lines.extend([f"Measured on `{describe_environment(current)}`.", ""])
    if comparison and current != previous:
        if previous:
            lines.extend([f"Baseline measured on `{describe_environment(previous)}`.", ""])
        if previous and current:
            lines.extend(["**The measurement environments differ.** Retest on the same host and build "
                          "configuration before attributing a timing change to code.", ""])
        else:
            lines.extend(["One run lacks environment data. Check hardware and build settings separately.", ""])
    if comparison:
        lines.append(f"Against `{comparison['baseline_revision']}`, "
                     f"**{len(comparison['regressions'])} of {len(comparison['change_percent'])}** "
                     f"matched timings increased by more than {comparison['threshold_percent']:g}%.")
    else:
        lines.append("No baseline supplied.")
    lines.extend(["", "Each speedup uses the reference run on the same host. A dash means "
                  "there is no comparable reference. Each metric ends with its time unit.", "",
                  "| Metric | Median | Speedup | Prior speedup | Latency change |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    for key, value in data["times"].items():
        prior = change = "-"
        if comparison:
            if key in comparison["added"]:
                change = "Added"
            else:
                prior = ratio(comparison["baseline_speedups"], key)
                change = f"{comparison['change_percent'][key]:+.2f}%"
                if key in comparison["regressions"]:
                    change = f"**{change} slower**"
        lines.append(f"| `{key}` | {value:.3f} | {ratio(data['speedups'], key)} | {prior} | {change} |")
    if comparison:
        for key in comparison["dropped"]:
            lines.append(f"| `{key}` | - | - | {ratio(comparison['baseline_speedups'], key)} | Dropped |")
    lines.extend(["", "<details><summary>Workspace, shared map, generated code and memory peaks</summary>", "",
                  "Scratch is per worker except for pool totals. Entries under `process/` measure "
                  "resident high-water marks for the entire executable, as do finance peaks. Preparation peaks count "
                  "additional heap. Archives, shared maps and native code are separate.", "",
                  "| Metric | Bytes | Change in bytes |", "| --- | ---: | ---: |"])
    for key, size in data["bytes"].items():
        change = "-"
        if comparison:
            delta = comparison["change_bytes"].get(key)
            change = "Added" if delta is None else f"{delta:+d}"
        lines.append(f"| `{key}` | {size} | {change} |")
    if comparison:
        for key in comparison["dropped_bytes"]:
            lines.append(f"| `{key}` | - | Dropped |")
    lines.append("\n</details>")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--platform", required=True, help="Target label such as Windows-Win32")
    parser.add_argument("--revision", default="local")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--threshold-percent", type=float, default=20.0)
    parser.add_argument("--require-extended", action="store_true", help="Require all current workloads")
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
                      baseline, args.threshold_percent, args.require_extended)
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
