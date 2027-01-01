"""Regression tracker tests. Run with Python 3.9+."""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import benchmark_report as tracker
import finance_sweep as sweep


# The exponential benchmark deliberately repeats the vector math column names.
ENVIRONMENT = ("Measurement environment, compiler MSVC-19.44.35230.0, build Release, "
               "bits 32, logical CPUs 4, CPU Intel(R) Xeon(R) CPU @ 2.80GHz")
COLUMNS = "Backend Compilation Math Lanes Price ns Price+g ns Price err Grad err Checksum"
JIT = """SSE2 JIT standard 2 80.90 180.25 1.0e-15 2.0e-14 6832.1
SSE2 JIT vectorMath 2 50.00 100.00 1.0e-15 2.0e-14 6832.1"""
VECTOR = f"""Log-return options, rows 2051, inputs 51, nodes 477, samples 7
{COLUMNS}
scalar interpreted standard 1 200.00 400.00 1.0e-15 2.0e-14 6832.1
SSE2 interpreted standard 2 120.00 300.00 1.0e-15 2.0e-14 6832.1
SSE2 interpreted vectorMath 2 91.25 211.50 1.0e-15 2.0e-14 6832.1
{JIT}
AVX2 skipped (backend unavailable)
AVX-512 skipped (backend unavailable)"""
SPARSE = """Issuers 128, bonds per issuer 49, years 20, nodes 44288
Inputs 2560, prices 6272, entries 65804, sweeps 49, scenarios 8, samples 7
Runner Workspace bytes us/portfolio Speedup Checksum
Serial 708608 3000.00 1.00x -33748.69
Pool 1 708608 3200.00 0.94x -33748.69
Pool 2 1062912 2000.00 1.50x -33748.69
Pool 4 1771520 1200.00 2.50x -33748.69"""
PROJECTION = """Days 10950, scenarios 8, samples 7, plan construction 0.74 ms
Nodes 153316, outputs 5, compact slots 11
Scratch bytes per worker, ordinary 1226528, compact 88
Shared slot map bytes 153316
Workers Ordinary bytes Compact bytes including map
1 1226528 153404
4 4906112 153668
16 19624448 154724
First worker count with lower total bytes 1
Ordinary 400.25 us/scenario checksum 108.81
Compact 500.20 us/scenario checksum 108.81
JVP scratch bytes per worker, ordinary 2453056, compact 176, shared map 153316
Ordinary JVP 1500 us/scenario checksum 5824
Compact JVP 1250 us/scenario checksum 5824
Reverse blocks 119, nodes per block 1289, plan construction 1.1 ms
Reverse scratch bytes per worker, ordinary 2453056, checkpoint 20784, shared map 153316
Full reverse 1973.78 us/scenario checksum -16446
Checkpoint 3190.67 us/scenario checksum -16446
HVP scratch bytes per worker, ordinary 4906112, checkpoint 60733, shared map 153316
Ordinary HVP 5100 us/scenario checksum -1610533
Checkpoint HVP 8500 us/scenario checksum -1610533"""
CALLS = """Call strip, strikes 32, rows 257, samples 7
Expanded nodes 483, rules 0, scalar HVP scratch bytes 15456
Expanded scalar 16.0 us/scenario, checksum 2570915.5
Expanded packed HVP scratch bytes 46432, native code bytes 47198
Expanded SSE2 12.0 us/scenario, checksum 2570915.5
Custom nodes 67, rules 32, scalar HVP scratch bytes 2144
Custom scalar 10.0 us/scenario, checksum 2570915.5
Custom packed HVP scratch bytes 6464, native code bytes 6180
Custom SSE2 8.0 us/scenario, checksum 2570915.5"""
COMPILES = """Arithmetic SSE2 Gradient 16387 892916 1235.40 75.39
Arithmetic SSE2 JVP 16387 622624 774.15 47.24
Arithmetic SSE2 HVP 16387 2629642 4007.64 244.56
Mixed SSE2 Gradient 18435 1075143 1992.90 108.10
Mixed SSE2 JVP 18435 753664 1201.27 65.16
Mixed SSE2 HVP 18435 2942901 5372.07 291.41"""
COMPILE_HEADER = """JIT construction, steps 8192, samples 7
Model Backend Sweep Nodes CodeBytes MedianUs NsPerNode"""
LOG = f"""[100%] Built target adjointforge_vector_math_benchmark
{VECTOR}
Discounted bond, rows 2051, rates 61, nodes 428, samples 7
{COLUMNS}
scalar interpreted standard 1 999 999 0 0 -5193
{SPARSE}
{PROJECTION}
{CALLS}
{COMPILE_HEADER}
{COMPILES}
[100%] Built target adjointforge_measure
"""
PREP = """Graph preparation, steps 262144, samples 7
Operation ResultNodes PeakAdditionalBytes MedianMs
Record 524293 37748840 24.00
Reserved 524293 12583136 12.00
Composed 524293 12583168 3.00
Snapshot 524294 14680384 9.564
Prefix 3 236 0.000
Schedule 524294 524388 2.5
Save 524294 8388740 8.00
SaveInto 524294 0 7.00
Load 524294 12583208 16.775
Optimize 262149 8472888 35.583
Unique 262147 7373044 25.741
Constants 5 4761656 16.264"""
POOLS = """Parallel projection, shared map bytes 153316
Operation Workers PoolScratchBytes MedianUsPerScenario
Values 1 88 600
JVP 1 176 1724.80
Gradient 1 20784 2444.65
HVP 1 60733 7200
Values 4 352 200
JVP 4 704 827.16
Gradient 4 83136 1055.25
HVP 4 242932 3000"""
ARCHIVE = """Call strip archives
Model Bytes SaveUs LoadUs
Expanded 7756 8.00 12.00
Custom 1100 2.00 3.00"""
CACHE = """Cold HVP cache, 4 requests, 12289 nodes per model, samples 7, SSE2 JIT
Keys Callers MedianUs
4 1 7200
4 4 3200
1 4 1800"""
GROUPS = """Shared JIT preparation, steps 8192, samples 7
Model Backend SeparateBytes SharedBytes SeparateUs SharedUs
Arithmetic SSE2 4145182 2629642 5800 3625
Mixed SSE2 4771708 2942901 6800 4000"""
BUDGET = """SSE2 HVP budget, nodes 180001
Operation CodeBytes MedianUs
Product 0 312
Difference 4320029 7000"""
FULL = "\n".join((LOG, PREP, POOLS, ARCHIVE, CACHE, GROUPS, BUDGET))
SPARSE_PLANNING = """Sparse planning, steps 262144, samples 7
Layout Nodes PeakAdditionalBytes MedianUs
Complete 524290 1049352 352.41
Unused 524291 1049386 8723.21"""
SPARSE_PROJECTION = """Sparse projection, accounts 8, observations 9, days per period 1024, samples 7
Nodes 147473, entries 144, sweeps 9, shared map 147473
Slots 74, blocks 45, block size 3277
Mode Workers WorkspaceBytes MedianUs
Ordinary 1 2359568 8052.51
Checkpoint 1 52856 27296.8
Ordinary 4 5898920 6000.0
Checkpoint 4 133280 12000.0"""
MIDPOINT = """Intermediate projection, day 5475, output 3
Ordinary Gradient 1800 us/scenario checksum 97
Checkpoint Gradient 2000 us/scenario checksum 97
Ordinary HVP 3200 us/scenario checksum 501
Checkpoint HVP 4000 us/scenario checksum 501"""
MID_HESSIAN = """Intermediate Hessian, day 5475, output 3
Ordinary Hessian 4200 us/scenario checksum 41082
Checkpoint Hessian 10500 us/scenario checksum 41082"""
MATRICES = """Dense projection, inputs 4, outputs 5, Hessian output 2
Ordinary Jacobian 5712 us/scenario checksum -28020
Checkpoint Jacobian 9600 us/scenario checksum -28020
Ordinary Hessian 16100 us/scenario checksum 8226252
Checkpoint Hessian 32200 us/scenario checksum 8226252"""
REPEATED_ROWS = """Payment Direction Loss Gradient HVP
0.875 -0.75 0.210728521974 0.574407654567 -0.587149079065
1 -0.5 0.288645615035 0.672265834412 -0.391432719377
1.125 -0.25 0.378794980576 0.770124014256 -0.195716359688
1.25 0 0.481176618599 0.867982194100 0
1.375 0.25 0.595790529101 0.965840373944 0.195716359688
1.5 0.5 0.722636712084 1.063698553788 0.391432719377
1.625 0.75 0.861715167548 1.161556733632 0.587149079065
1.75 1 1.013025895492 1.259414913476 0.782865438754"""
WORKERS = """Worker dispatch, samples 7
Case Rows Workers Calls Median_us
Partial 64 1 4096 1.0
Partial 64 4 4096 1.2
Full 128 1 4096 2.0
Full 128 4 4096 1.4
Skew 8192 1 16 615.5
Skew 8192 4 16 307.75
Group plan, SSE2 JIT
Groups 262144 1 16 3300
Groups 262144 4 16 1100"""
REVERSE = """Packed reverse, SSE2 JIT, rows 4096, nodes 8195, samples 7
Shared map bytes 32780, code bytes 465000
Workers Workspace_bytes Median_ms Total
1 262368 40.0 3704832.000000
4 1049472 12.5 3704832.000000"""
DISCOUNT = "".join(
    f"Discount exposure, groups {g}, paths 8195, nodes 7031, samples 7\n"
    "Math Engine Backend Workers Groups Paths Nodes Code_bytes Map_bytes Workspace_bytes Median_ms\n" +
    "".join(f"{p} JIT SSE2 {w} {g} 8195 7031 146000 28124 {296*(g+1)+115200*w} {ms}\n"
            for p in ("Standard", "Vector") for w, ms in ((1, 120.5), (4, 48.2)))
    for g in (8, 5))
AGGREGATION = """Compact aggregation, SSE2, rows 16384, groups 8, samples 7
Method Nodes Outputs Workspace_bytes Code_bytes Median_ms Total
Expanded 2677 553 171416 9024 60.0 87265.769653
Manual 181 25 44408 3456 6.0 87265.769653
Native 181 25 51608 3456 3.0 87265.769653
Native4 181 25 79208 3456 1.0 87265.769653"""
REDUCTION = """Loop reduction, SSE2 JIT, rows 32768, groups 8, samples 7
Method Workspace_bytes Median_ms Total
Tiled 79576 12.0 90538.553760
Reduced 26136 8.0 90538.553760
Reduced4 80136 3.0 90538.553760"""
REPEATED = f"""Repeated projection, requested interpreted, steps 262144, rows 8, block 64, backend SSE2, block HVP JIT no
Recorded nodes 134, code bytes 0, workspace bytes 12864, batch bytes 704
Plan setup us 0.1, samples 7, median replay seconds 0.08
{REPEATED_ROWS}
Repeated projection, requested JIT, steps 262144, rows 8, block 64, backend SSE2, block HVP JIT yes
Recorded nodes 134, code bytes 1024, workspace bytes 12896, batch bytes 704
Plan setup us 80, samples 7, median replay seconds 0.02
{REPEATED_ROWS}"""
GRADIENT = "vector_math/SSE2/JIT/vectorMath/price_gradient_ns"
POOL = "parallel_sparse/pool_4/portfolio_us"
PLATFORM = "Windows-Win32"


def finance_log(target="SSE2", native=True):
    lines = ["Financial workloads, fresh processes"]
    for case, rows, values, risks, checks in (("curves", 4097, 4097, 147492, 144),
                                             ("calibration", 567, 567, 3402, 3402),
                                             ("cva", 65536, 21, 10, 10),
                                             ("bermudan", 513, 513, 11286, 88),
                                             ("portfolio", 129, 129, 2064, 64)):
        control = "analytic" if case == "calibration" else "price"
        for method, n, ms in [(control, 1, 1), ("bumps", 1, 16), ("jit", 1, 8),
                              ("jit", 4, 4), ("vector", 1, 6), ("vector", 4, 2)]:
            plan = method in ("jit", "vector")
            compiled = plan and native
            price = method == "price"
            width = 2 if plan and target == "SSE2" else 1
            lines.append(json.dumps(dict(
                suite="finance", case=case, method=method, backend=target if plan else "double",
                compiled=compiled, width=width, workers=n, rows=rows, smoke=False,
                nodes=128 if plan else 0, code_bytes=3456 if compiled else 0,
                map_bytes=512 if width > 1 else 0, peak_bytes=8000000,
                workspace_bytes=n*2048 if plan else 0, setup_ms=0, first_ms=19,
                samples_ms=[10, 20, ms, 0.1, 0.2, 0.3, 21] if ms < 10 else [17, 18, ms, 6, 14, 11, 19],
                median_ms=ms, value_checks=values, risk_checks=0 if price else checks,
                values_count=values, risks_count=0 if price else risks, value_sum=7.1,
                risk_sum=0 if price else -45.0, max_value_error=2e-13, max_risk_error=0)))
    return "\n".join(lines + ["End financial workloads"])


def process_log(scalar=False, compile_plans=True, compact=None):
    backend = "scalar" if scalar else "SSE2"
    shared = 0 if scalar else 524300
    scratch = (1048600, 2097200, 2097200, 4194400) if scalar else (2097200, 2097280, 4194400, 8388800)
    if compact is not None:
        backend, lanes, values = compact
        shared = 8*131075
        scratch = tuple(8*lanes*n for n in (values, values+5, 2*131075, 4*131075))
    lines = ["Process peaks, nodes 131075, fresh processes"]
    for op, size in zip(("values", "reverse", "jvp", "hvp"), scratch):
        mapping = shared if op in ("values", "reverse") else 0
        for n in (1, 4):
            lines.append("Operation Backend Workers Rows Workspace_bytes Map_bytes Peak_process_bytes Median_ms")
            lines.append(f"{op} {backend} {n} 129 {n*size} {mapping} 48758784 16.25")
    lines += ["Pool_ms 0.125", "Backend Workers Active Rows Workspace_bytes Peak_process_bytes First_ms Median_ms"]
    for active in (1, 2, 4):
        lines.append(f"{backend} 4 {active} {32*active} {4*scratch[1]} 48758784 7.25 6.89")
    for n in (1, 4):
        if scalar or not compile_plans:
            lines.append("Native compilation unavailable")
        else:
            lines.append("Operation Backend Workers Nodes Code_bytes Map_bytes Peak_process_bytes Build_ms")
            lines.append(f"compile {backend} {n} 131075 {n*6750000} {n*shared} 48758784 25.9")
    return "\n".join(lines + ["End process peaks"])


def report(text=LOG, baseline=None, threshold=20):
    return tracker.report(text, PLATFORM, "current", baseline, threshold)


class FinanceSweepTests(unittest.TestCase):
    @staticmethod
    def fixture(request, run):
        case, method, workers = request
        risk = method != "price"
        base = 40 if method == "bumps" else 8
        ms = base*run/workers
        return dict(suite="finance", case=case, method=method, workers=workers, round=run,
                    smoke=False, backend="scalar", width=1, compiled=False, rows=35,
                    nodes=123, workspace_bytes=4096*workers, code_bytes=0, map_bytes=0,
                    peak_bytes=8192*run, setup_ms=4-run, first_ms=run, median_ms=ms,
                    samples_ms=[ms]*7, values_count=35, value_checks=35, value_sum=7.1,
                    risks_count=36 if risk else 0, risk_checks=36 if risk else 0,
                    risk_sum=-15 if risk else 0)

    def test_orders(self):
        plan = list(sweep.orders(sweep.CASES, 4, 17))
        self.assertEqual(list(sweep.orders(sweep.CASES, 4, 17)), plan)
        self.assertEqual(len(set(plan[0])), 70)
        self.assertEqual(plan[1], plan[0][::-1])
        self.assertEqual(plan[3], plan[2][::-1])
        self.assertNotEqual(plan[0], plan[2])
        self.assertIn(("calibration", "analytic", 1), plan[0])
        self.assertNotIn(("calibration", "price", 1), plan[0])

    def test_summary(self):
        cases = ["curves"]
        records = [self.fixture(key, n) for key in sweep.configurations(cases) for n in (1, 2)]
        rows = sweep.summarize(records, cases, 2, False)
        self.assertEqual(rows[0]["vs_bumps"], "")
        self.assertEqual(rows[0]["vs_one_worker"], "")
        row = rows[-1]
        self.assertEqual((row["processes"], row["warm_calls"]), (2, 14))
        self.assertEqual((row["median_ms"], row["p25_ms"], row["p75_ms"]), (3, 2.5, 3.5))
        self.assertEqual((row["vs_bumps"], row["vs_one_worker"]), (20, 4))
        self.assertEqual(row["cold_ms"], 4)
        self.assertEqual((row["peak_bytes"], row["max_peak_bytes"]), (12288, 16384))

    def test_invalid_sweep(self):
        cases = ["curves"]
        records = [self.fixture(key, n) for key in sweep.configurations(cases) for n in (1, 2)]
        for field, value in (("backend", "AVX2"), ("risk_sum", 75), ("value_sum", -1),
                             ("first_ms", 0), ("median_ms", 10), ("peak_bytes", 0),
                             ("workspace_bytes", -1), ("round", 1), ("risk_checks", 0)):
            bad = records[:-1] + [dict(records[-1], **{field: value})]
            with self.subTest(field=field), self.assertRaises(ValueError):
                sweep.summarize(bad, cases, 2, False)
        for missing in (records[:-1], records[2:]):
            with self.assertRaises(ValueError):
                sweep.summarize(missing, cases, 2, False)

    def test_cli_writes_and_preserves_results(self):
        def fake_child(args, **kwargs):
            key = args[1], args[2], int(args[3])
            return sweep.subprocess.CompletedProcess(args, 0, stdout=json.dumps(self.fixture(key, 1)))

        with tempfile.TemporaryDirectory() as root:
            out = Path(root) / "results"
            args = [sys.executable, "--output", str(out), "--cases", "curves", "--rounds", "1"]
            with patch.object(sweep.platform, "platform", return_value="Test"), \
                    patch.object(sweep.platform, "processor", return_value="Test CPU"), \
                    patch.object(sweep.subprocess, "run", side_effect=fake_child), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(sweep.main(args), 0)
                data = (out / "raw.jsonl").read_bytes()
                self.assertEqual(len(data.splitlines()), 14)
                self.assertEqual(len((out / "summary.csv").read_bytes().splitlines()), 15)
                self.assertEqual(sweep.main(args), 1)
                self.assertEqual((out / "raw.jsonl").read_bytes(), data)


class ReportTests(unittest.TestCase):
    def test_platform_logs(self):
        for log in [LOG, "  " + LOG.replace("\n", "\r\n  ").replace(" ", "   ")]:
            data = report(log)
            self.assertEqual(len(data["times"]), 32)
            self.assertEqual(data["times"][GRADIENT], 100.00)
            self.assertEqual(data["times"]["vector_math/SSE2/JIT/standard/price_ns"], 80.90)
            self.assertEqual(data["speedups"][GRADIENT], 4)
            self.assertEqual(data["speedups"][POOL], 2.5)
            self.assertNotIn("comparison", data)

    def test_missing_duplicates_and_smoke(self):
        for log in (VECTOR, SPARSE, LOG + VECTOR, LOG + SPARSE, LOG.replace("2051", "67"),
                    LOG.replace("samples 7", "samples 1", 1), LOG.replace("scenarios 8", "scenarios 2"),
                    LOG.replace(JIT, ""), LOG.replace(JIT, JIT + "\n" + JIT),
                    LOG.replace("Pool 4", "Pool 2"), LOG.replace("SSE2 JIT standard 2", "SSE2 JIT standard 4"),
                    LOG.replace("AVX2 skipped (backend unavailable)", "")):
            with self.subTest(log=log), self.assertRaises(ValueError):
                report(log)

    def test_invalid_data(self):
        for field, corrupt in [("50.00", "0"), ("400.00", "-1"), ("80.90", "nan"),
                               ("1.0e-15", "inf"), ("2.0e-14", "9e-4"), ("6832.1", "bad"),
                               ("2.50x", "2.50"), ("1.50x", "Infx"), ("-33748.69", "nan"),
                               ("1200.00", "1e500"), ("1200.00", "0"), ("708608", "-1")]:
            with self.subTest(field=field, corrupt=corrupt), self.assertRaises(ValueError):
                report(LOG.replace(field, corrupt))

    def test_incompatible_baseline(self):
        for change in ({"platform": "Windows-x64"}, {"schema": 0}, {"samples": 1},
                       {"times": {}}, {"revision": "bad\nlabel"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                report(baseline={**report(), **change})
        for value in (0, -1, True, None, "12", float("inf"), float("nan")):
            baseline = report()
            baseline["times"][POOL] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                report(baseline=baseline)
        baseline = report()
        del baseline["times"][GRADIENT]
        with self.assertRaises(ValueError):
            report(baseline=baseline)

    def test_added_and_dropped(self):
        no_jit = LOG.replace(JIT, "SSE2 JIT pair skipped (native code unavailable)")
        dropped = report(no_jit, report())
        self.assertIn(GRADIENT, dropped["comparison"]["dropped"])
        self.assertNotIn(GRADIENT, dropped["comparison"]["change_percent"])
        self.assertIn("Dropped", tracker.summary(dropped))
        scalar = LOG.replace(VECTOR[VECTOR.index("SSE2 interpreted"):VECTOR.index("AVX2 skipped")],
                             "SSE2 skipped (backend unavailable)\n")
        scalar = scalar.replace(COMPILES, "").replace(CALLS, CALLS.replace("SSE2", "scalar"))
        fallback = report(scalar + "\n" + finance_log(target="scalar", native=False))
        self.assertEqual(fallback["bytes"]["finance/cva/scalar/interpreted/standard/pool_1_map"], 0)
        peaks = report(scalar + "\n" + process_log(scalar=True))
        self.assertEqual(peaks["bytes"]["process/scalar/hvp/pool_4_peak"], 48758784)
        added = report(LOG, report(scalar))
        self.assertIn(GRADIENT, added["comparison"]["added"])
        self.assertEqual(len(added["comparison"]["change_percent"]), 16)
        self.assertEqual(added["comparison"]["regressions"], [])
        self.assertIn("Added", tracker.summary(added))

    def test_execution_metrics(self):
        data = report()
        self.assertEqual(data["times"]["jit/arithmetic/SSE2/gradient_us"], 1235.40)
        self.assertNotIn("jit/arithmetic/SSE2/gradient_us", data["speedups"])
        self.assertEqual(data["speedups"]["projection/jvp/compact_us"], 1.2)
        self.assertEqual(data["speedups"]["projection/hvp/checkpoint_us"], 0.6)
        self.assertEqual(data["speedups"]["calls/packed-SSE2/custom_us"], 1.5)
        self.assertEqual(data["speedups"]["calls/scalar/custom_us"], 1.6)
        self.assertEqual(data["bytes"]["projection/slot_map"], 153316)
        self.assertEqual(data["bytes"]["projection/hvp/checkpoint_scratch"], 60733)
        self.assertEqual(data["bytes"]["calls/packed-SSE2/custom_code"], 6180)
        self.assertEqual(data["bytes"]["jit/mixed/SSE2/hvp_code"], 2942901)
        self.assertIn("Change in bytes", tracker.summary(data))

    def test_code_sizes_and_skips(self):
        skipped = "\n".join(" ".join(line.split()[:3]) + " skipped (native code unavailable)"
                            for line in COMPILES.splitlines())
        no_jit = LOG.replace(COMPILES, skipped).replace("code bytes 47198", "code bytes 0")
        current = report(no_jit, report())
        self.assertIn("jit/mixed/SSE2/hvp_us", current["comparison"]["dropped"])
        self.assertIn("jit/mixed/SSE2/hvp_code", current["comparison"]["dropped_bytes"])
        self.assertIn("Dropped", tracker.summary(current))
        changed = LOG.replace("checkpoint 60733", "checkpoint 60989")
        changed = changed.replace("5372.07 291.41", "7374.00 400.00")
        current = report(changed, report())
        self.assertEqual(current["comparison"]["change_bytes"]["projection/hvp/checkpoint_scratch"], 256)
        self.assertEqual(current["comparison"]["regressions"], ["jit/mixed/SSE2/hvp_us"])
        self.assertIn("+256", tracker.summary(current))
        self.assertIn("Added", tracker.summary(report(LOG, report(no_jit))))

    def test_malformed_execution_tables(self):
        for log in (LOG.replace(CALLS, ""), LOG+PROJECTION, LOG.replace("samples 7, plan", "samples 1, plan"),
                    LOG.replace("0.74 ms", "inf ms"), LOG.replace("1.1 ms", "NaN ms"),
                    LOG.replace("257, samples", "17, samples"), LOG.replace("compact 176", "compact 0"),
                    LOG.replace("Custom nodes 67", "Custom nodes 68"), LOG.replace("shared map 153316", "shared map 3"),
                    LOG.replace("2144", "nan"), LOG.replace("47198", "16777217"),
                    LOG.replace("108.81", "109", 1), LOG.replace("2570915.5", "42", 1),
                    LOG.replace("1250 us", "nan us"), LOG.replace("steps 8192", "steps 128"),
                    LOG.replace("774.15", "1.1"), LOG.replace("5372.07", "nan"),
                    LOG.replace("622624", "0"), LOG.replace("SSE2 HVP 16387", "SSE2 HVP 1"),
                    LOG.replace(COMPILES, COMPILES+"\n"+COMPILES), LOG.replace(COMPILES, ""),
                    LOG.replace("Custom SSE2", "Custom AVX2")):
            with self.subTest(log=log), self.assertRaises(ValueError):
                report(log)
        for size in (-1, 0, True, 1.5, None):
            old = report()
            old["bytes"]["projection/slot_map"] = size
            with self.assertRaises(ValueError):
                report(baseline=old)
        baseline = report()
        del baseline["bytes"]["jit/mixed/SSE2/jvp_code"]
        with self.assertRaises(ValueError):
            report(baseline=baseline)

    def test_threshold_uses_latency(self):
        slower = LOG.replace("100.00", "120.00").replace("1200.00", "900.00")
        comparison = report(slower, report())["comparison"]
        self.assertEqual(comparison["change_percent"][GRADIENT], 20)
        self.assertEqual(comparison["change_percent"][POOL], -25)
        self.assertEqual(comparison["regressions"], [])
        self.assertEqual(report(slower, report(), 19.9)["comparison"]["regressions"], [GRADIENT])
        for threshold in (-1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                report(threshold=threshold)

    def test_sparse_planning(self):
        full = FULL + "\n" + SPARSE_PLANNING
        current = report(full, report(FULL))
        self.assertEqual(len(current["comparison"]["added"]), 2)
        self.assertEqual(current["times"]["sparse_planning/unused_us"], 8723.21)
        self.assertEqual(current["bytes"]["sparse_planning/complete_peak"], 1049352)
        for text in (full + "\n" + SPARSE_PLANNING, full.replace("524291", "524290"),
                     full.replace("8723.21", "0")):
            with self.assertRaises(ValueError):
                report(text)

    def test_sparse_projection(self):
        full = FULL + "\n" + SPARSE_PROJECTION
        current = report(full, report(FULL))
        self.assertEqual(len(current["comparison"]["added"]), 4)
        self.assertEqual(current["speedups"]["sparse_projection/workers_4/checkpoint_us"], 0.5)
        self.assertEqual(current["bytes"]["sparse_projection/workers_4/checkpoint_scratch"], 133280)
        self.assertEqual(current["bytes"]["sparse_projection/slot_map"], 147473)
        for log in (full + "\n" + SPARSE_PROJECTION, full.replace("133280", "133281"),
                    full.replace("blocks 45", "blocks 44"), full.replace("Slots 74", "Slots 73"),
                    full.replace("Checkpoint 4 133280", "Ordinary 4 133280")):
            with self.assertRaises(ValueError):
                report(log)
        del current["times"]["sparse_projection/workers_4/checkpoint_us"]
        with self.assertRaises(ValueError):
            report(full, current)

    def test_recording_transfer(self):
        block = """Recording transfer, steps 262144, samples 7
Operation ResultNodes PeakAdditionalBytes MedianMs
Ordered 524294 264 4.782
Interleaved 524294 2097432 5.603"""
        log = FULL + "\n" + block
        current = report(log, report(FULL))
        self.assertEqual(len(current["comparison"]["added"]), 2)
        self.assertEqual(current["speedups"]["transfer/ordered_ms"], 2)
        self.assertEqual(current["bytes"]["transfer/interleaved_peak"], 2097432)
        complete = "\n".join((ENVIRONMENT, log, MATRICES, SPARSE_PROJECTION, MIDPOINT, MID_HESSIAN,
                              SPARSE_PLANNING, REPEATED, REDUCTION, AGGREGATION, REVERSE, DISCOUNT, WORKERS,
                              process_log(), finance_log()))
        tracker.report(complete, PLATFORM, "current", require_extended=True)
        unavailable = complete.replace("48758784", "unavailable")
        tracker.report(unavailable, "other", "current", require_extended=True)
        for platform in ("Linux-x64", "Windows-x64", "Windows-Win32"):
            with self.subTest(platform=platform), self.assertRaises(ValueError):
                tracker.report(unavailable, platform, "current", require_extended=True)
        for incomplete in (complete.replace(ENVIRONMENT, ""), complete.replace(REPEATED, ""),
                           complete.replace(process_log(), ""), complete.replace(finance_log(), ""),
                           complete.replace(block, ""), complete.replace(MATRICES, ""),
                           complete.replace(REVERSE, ""), complete.replace(DISCOUNT, ""), complete.replace(WORKERS, ""),
                           complete.replace(REDUCTION, ""), complete.replace(AGGREGATION, ""),
                           complete.replace(MIDPOINT, ""), complete.replace(SPARSE_PLANNING, ""),
                           complete.replace(SPARSE_PROJECTION, ""), complete.replace(MID_HESSIAN, "")):
            with self.assertRaises(ValueError):
                tracker.report(incomplete, PLATFORM, "current", require_extended=True)
        for invalid in (log + "\n" + block, log.replace("Ordered 524294", "Ordered 2"),
                        log.replace("4.782", "0"), log.replace("Interleaved", "Ordered")):
            with self.assertRaises(ValueError):
                report(invalid)
        del current["bytes"]["transfer/ordered_peak"]
        with self.assertRaises(ValueError):
            report(log, current)

    def test_scalar_buffer_reuse(self):
        old = "\n".join([LOG, REVERSE, REDUCTION, AGGREGATION, REPEATED])
        changes = {262368: 131248, 1049472: 524992, 79576: 73928, 26136: 20488,
                   80136: 57544, 171416: 102728, 44408: 41512, 51608: 48712,
                   79208: 67624, 12864: 8576, 12896: 8608}
        shared = old
        for before, after in changes.items():
            shared = shared.replace(str(before), str(after))
        current = report(shared, report(old))
        self.assertEqual(current["bytes"]["reverse/SSE2/JIT/pool_4_scratch"], 524992)
        for before, after in changes.items():
            with self.subTest(before=before), self.assertRaises(ValueError):
                report(shared.replace(str(after), str(before)))

    def test_financial_workloads(self):
        log = LOG + finance_log()
        data = report(log, report())
        self.assertEqual(len(data["comparison"]["added"]), 30)
        self.assertEqual(sum(k.startswith("finance/") for k in data["bytes"]), 90)
        prefix = "finance/portfolio/SSE2/JIT/vectorMath/pool_4"
        self.assertEqual(data["times"][prefix + "_ms"], 2)
        self.assertEqual(data["speedups"][prefix + "_ms"], 8)
        self.assertEqual(data["speedups"]["finance/calibration/double/analytic_ms"], 16)
        self.assertNotIn("finance/cva/double/price_ms", data["speedups"])
        for tag, size in (("_scratch", 8192), ("_code", 3456), ("_peak", 8000000), ("_map", 512)):
            self.assertEqual(data["bytes"][prefix + tag], size)
            old = report(log)
            del old["bytes"][prefix + tag]
            with self.assertRaises(ValueError):
                report(log, old)
        changed = report(log.replace("8000000", "8004096"), data)
        self.assertEqual(changed["comparison"]["change_bytes"][prefix + "_peak"], 4096)
        self.assertEqual(report("  " + log.replace("\n", "\r\n  "))["times"], data["times"])
        fallback = report(LOG + finance_log(native=False), data)
        self.assertIn(prefix + "_ms", fallback["comparison"]["dropped"])
        self.assertIn(prefix.replace("JIT", "interpreted") + "_ms", fallback["comparison"]["added"])
        self.assertEqual(len(report(LOG, data)["comparison"]["dropped"]), 30)

    def test_financial_log_validation(self):
        lines = finance_log().splitlines()
        for field, invalid in (("method", "simd"), ("smoke", True), ("workers", True), ("rows", 35),
                               ("risks_count", 1), ("value_checks", 0), ("risk_checks", 1),
                               ("backend", "scalar"), ("width", 4), ("nodes", 0), ("code_bytes", 0),
                               ("map_bytes", 77), ("workspace_bytes", -1), ("peak_bytes", 0),
                               ("compiled", False), ("value_sum", 33), ("risk_sum", 0),
                               ("max_value_error", -1), ("max_risk_error", float("nan")),
                               ("median_ms", 3), ("setup_ms", -2), ("first_ms", 0), ("samples_ms", [8]),
                               ("samples_ms", [8, 8, 8, 8, 8, 8, float("inf")])):
            modified = lines.copy()
            item = json.loads(modified[3])
            item[field] = invalid
            modified[3] = json.dumps(item)
            with self.subTest(field=field), self.assertRaises(ValueError):
                report(LOG + "\n".join(modified))
        for bad in (lines[:-1], lines + lines, lines[:2] + lines[3:], lines[:1] + ["{}"] + lines[2:]):
            with self.assertRaises(ValueError):
                report(LOG + "\n".join(bad))
        data = report(LOG + finance_log())
        del data["times"]["finance/curves/double/price_ms"]
        with self.assertRaises(ValueError):
            report(LOG, data)

    def test_process_peaks(self):
        log = process_log()
        data = report(LOG + log, report())
        prefix = "process/SSE2/"
        keys = [k for k in data["bytes"] if k.startswith(prefix)]
        self.assertEqual(len(keys), 13)
        self.assertEqual(data["times"], report()["times"])
        self.assertEqual(data["bytes"][prefix + "reverse/pool_4_peak"], 48758784)
        self.assertEqual(data["bytes"][prefix + "ramp/active_2_peak"], 48758784)
        self.assertEqual(data["bytes"][prefix + "compile/plans_4_peak"], 48758784)
        changed = report(LOG + log.replace("48758784", "48754688"), data)
        self.assertEqual(changed["comparison"]["change_bytes"][prefix + "jvp/pool_1_peak"], -4096)
        no_jit = report(LOG + process_log(compile_plans=False), data)
        self.assertIn(prefix + "compile/plans_1_peak", no_jit["comparison"]["dropped_bytes"])
        self.assertEqual(report(LOG + log.replace("48758784", "unavailable")), report())
        for key in ("active_4", "pool_1"):
            old = report(LOG + log)
            del old["bytes"][next(k for k in keys if k.endswith(key + "_peak"))]
            with self.assertRaises(ValueError):
                report(LOG, old)

    def test_process_peak_validation(self):
        log = process_log()
        for old, new in (("129", "128"), ("SSE2", "AVX2"), ("2097280", "2097281"),
                         ("524300", "0"), ("48758784", "0"), ("48758784", "unavailable"),
                         ("16.25", "nan"), ("7.25", "0"), ("Pool_ms 0.125", "Pool_ms -1"),
                         ("27000000", "26999996"), ("27000000", "27000001"),
                         ("6750000", "16777217"), ("4 2 64", "4 2 32"), ("End process peaks", "")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                report(LOG + log.replace(old, new, 1))
        with self.assertRaises(ValueError):
            report(LOG + log + "\n" + log)

    def test_worker_dispatch(self):
        log = LOG + WORKERS
        current = report(log, report())
        self.assertEqual(len(current["comparison"]["added"]), 8)
        self.assertEqual(current["speedups"]["workers/SSE2/JIT/groups/pool_4_us"], 3)
        self.assertEqual(current["speedups"]["workers/scalar/interpreted/skew/pool_4_us"], 2)
        for old, new in (("128", "127"), ("4096", "16"), ("64 4", "64 1"), ("SSE2", "AVX2"),
                         ("samples 7", "samples 1"), ("615.5", "nan"), ("1100", "0")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                report(LOG + WORKERS.replace(old, new, 1))
        del current["times"]["workers/scalar/interpreted/skew/pool_4_us"]
        with self.assertRaises(ValueError):
            report(log, current)

    def test_compact_process_peaks(self):
        for backend, lanes in (("AVX2", 4), ("AVX-512", 8)):
            for values in (65539, 65667):
                lines = process_log(compact=(backend, lanes, values)).splitlines()
                sizes = {}
                tracker.process_peaks(lines, sizes, backend)
                self.assertEqual(len(sizes), 13)
                other = 65667 if values == 65539 else 65539
                lines[4] = process_log(compact=(backend, lanes, other)).splitlines()[4]
                with self.assertRaises(ValueError):
                    tracker.process_peaks(lines, {}, backend)

    def test_packed_primal_accounting(self):
        for backend, lanes in (("AVX2", 4), ("AVX-512", 8)):
            key = f"reverse/{backend}/JIT/"
            for compact in (False, True):
                sizes = {key + "map": 8195 * (8 if compact else 4), key + "native_code": 123}
                values = (4099, 4227) if compact else (8195,)
                def check_size(_, candidates, saved):
                    expected = {4*8*lanes*(v+8) for v in values}
                    expected.add(4*8*lanes*(min(values)+7))
                    self.assertEqual({n - saved for n in candidates}, expected)
                for n in values:
                    sizes[key + "pool_1_scratch"] = 8*lanes*(n+8)
                    sizes[key + "pool_4_scratch"] = 4*8*lanes*(n+8)
                    tracker.check_reverse_sizes(key + "pool_4_ms", sizes, check_size)
                sizes[key + "pool_4_scratch"] -= 4*8*lanes*128
                with self.assertRaises(ValueError):
                    tracker.check_reverse_sizes(key + "pool_4_ms", sizes, check_size)

    def test_packed_reverse(self):
        log = LOG + REVERSE
        current = report(log, report())
        self.assertEqual(len(current["comparison"]["added"]), 2)
        key = "reverse/SSE2/JIT/"
        self.assertEqual(current["speedups"][key + "pool_4_ms"], 3.2)
        self.assertEqual(current["bytes"][key + "map"], 32780)
        for old, new in (("32780", "0"), ("465000", "0"), ("1049472", "1049471"),
                         ("3704832", "3704831"), ("4096", "67"), ("SSE2", "AVX2"),
                         ("samples 7", "samples 1"), ("40.0", "nan")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                report(LOG + REVERSE.replace(old, new, 1))
        register = REVERSE.replace("262368", "262352").replace("1049472", "1049408")
        self.assertEqual(report(LOG + register, current)["bytes"][key + "pool_4_scratch"], 1049408)
        with self.assertRaises(ValueError):
            report(LOG + register.replace("262352", "262336").replace("1049408", "1049344"))
        fallback = REVERSE.replace("465000", "0").replace("JIT", "interpreted")
        fallback = fallback.replace("262368", "262320").replace("1049472", "1049280")
        self.assertIn("reverse/SSE2/interpreted/pool_1_ms", report(LOG + fallback)["times"])
        del current["bytes"][key + "map"]
        with self.assertRaises(ValueError):
            report(log, current)

    def test_discount_exposure(self):
        current = report(LOG + DISCOUNT, report())
        key = "discount/SSE2/JIT/8/vector/"
        self.assertAlmostEqual(current["speedups"][key + "pool_4_ms"], 2.5)
        self.assertEqual(len(current["comparison"]["added"]), 8)
        fallback = DISCOUNT.replace("146000", "0").replace("JIT", "interpreted")
        self.assertIn("discount/SSE2/interpreted/5/standard/pool_1_ms", report(LOG + fallback)["times"])
        for old, new in (("28124", "0"), ("146000", "0"), ("463464", "463460"),
                         ("paths 8195", "paths 137"), ("Vector", "Standard"), ("SSE2", "AVX2"),
                         ("groups 5", "groups 8"), ("samples 7", "samples 1"), ("48.2", "nan")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                report(LOG + DISCOUNT.replace(old, new, 1))
        del current["bytes"][key + "map"]
        with self.assertRaises(ValueError):
            report(LOG + DISCOUNT, current)

    def test_compact_aggregation(self):
        log = LOG + AGGREGATION
        current = report(log, report())
        self.assertEqual(len(current["comparison"]["added"]), 4)
        key = "aggregation/SSE2/JIT/"
        self.assertEqual(current["speedups"][key + "native_ms"], 2)
        self.assertEqual(current["speedups"][key + "native4_ms"], 6)
        self.assertEqual(current["bytes"][key + "expanded_scratch"], 171416)
        for old, new in (("553", "25"), ("SSE2", "AVX2"), ("Native4", "Native"), ("51608", "1"),
                         ("87265.769653", "87265.769654"), ("3456", "0"), ("3456", "1234"),
                         ("samples 7", "samples 1"), ("6.0", "nan"), ("16384", "515")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                report(LOG + AGGREGATION.replace(old, new, 1))
        packed = AGGREGATION.replace("171416", "145560")
        self.assertEqual(report(LOG + packed, current)["bytes"][key + "expanded_scratch"], 145560)
        indicators = AGGREGATION.replace("171416", "138232")
        revised = report(LOG + indicators, report(LOG + packed))
        self.assertEqual(revised["bytes"][key + "expanded_scratch"], 138232)
        register = indicators.replace("138232", "138216")
        self.assertEqual(report(LOG + register, revised)["bytes"][key + "expanded_scratch"], 138216)
        with self.assertRaises(ValueError):
            report(LOG + register.replace("138216", "138200"))
        fallback = AGGREGATION.replace("171416 9024", "138184 0")
        self.assertIn("aggregation/SSE2/interpreted/expanded_ms", report(LOG + fallback)["times"])
        fallback = AGGREGATION.replace("171416 9024", "171384 0")
        self.assertIn("aggregation/SSE2/interpreted/expanded_ms", report(LOG + fallback)["times"])
        del current["bytes"][key + "manual_code"]
        with self.assertRaises(ValueError):
            report(log, current)

    def test_loop_reduction(self):
        log = LOG + REDUCTION
        current = report(log, report())
        self.assertEqual(len(current["comparison"]["added"]), 3)
        key = "reduction/SSE2/JIT/"
        self.assertEqual(current["speedups"][key + "reduced_ms"], 1.5)
        self.assertEqual(current["speedups"][key + "reduced4_ms"], 4)
        self.assertEqual(current["bytes"][key + "tiled_scratch"], 79576)
        self.assertEqual(report("  " + log.replace("\n", "\r\n  "))["times"], current["times"])
        for old, new in (("32768", "512"), ("Reduced4", "Tiled"), ("SSE2", "AVX2"),
                         ("samples 7", "samples 1"), ("90538.553760", "90538.553761"),
                         ("JIT", "interpreted"), ("8.0", "nan"), ("79576", "79575")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                report(LOG + REDUCTION.replace(old, new, 1))
        for bad in (REDUCTION + "\n" + REDUCTION, REDUCTION.rsplit("\n", 1)[0]):
            with self.assertRaises(ValueError):
                report(LOG + bad)
        del current["times"][key + "reduced_ms"]
        with self.assertRaises(ValueError):
            report(log, current)

    def test_repeated_projection(self):
        log = LOG + REPEATED
        current = report(log, report())
        self.assertEqual(len(current["comparison"]["added"]), 2)
        self.assertEqual(current["times"]["repeated/SSE2/JIT_ms"], 20)
        self.assertEqual(current["speedups"]["repeated/SSE2/JIT_ms"], 4)
        self.assertEqual(current["bytes"]["repeated/SSE2/JIT_code"], 1024)
        self.assertEqual(current["bytes"]["repeated/batch"], 704)
        self.assertEqual(report("  " + log.replace("\n", "\r\n  "))["times"], current["times"])
        fallback = log.replace("JIT yes", "JIT no").replace("1024,", "0,").replace("12896", "12864")
        result = report(fallback, current)
        self.assertEqual(result["comparison"]["dropped"], ["repeated/SSE2/JIT_ms"])
        self.assertNotIn("repeated/SSE2/JIT_code", result["bytes"])
        incomplete = report(log)
        del incomplete["bytes"]
        with self.assertRaises(ValueError):
            report(log, incomplete)
        for key in ("repeated/SSE2/JIT_scratch", "repeated/SSE2/JIT_code", "repeated/batch"):
            broken = report(log)
            broken["bytes"][key] = 0
            with self.assertRaises(ValueError):
                report(log, broken)

    def test_invalid_repeated_projection(self):
        for old, new in (("12864", "12863"), ("requested JIT", "requested interpreted"),
                         ("262144", "4099"), ("JIT no", "JIT yes"), ("1024,", "0,"),
                         ("12896", "12864"), ("samples 7", "samples 1"), ("704", "700"),
                         ("backend SSE2", "backend AVX2"), ("1.25 0", "1.25 0.5"),
                         ("0.867982194100", "nan"), ("0.782865438754", "4"),
                         ("seconds 0.08", "seconds 0"), ("setup us 80", "setup us inf")):
            with self.subTest(old=old), self.assertRaises(ValueError):
                report(LOG + REPEATED.replace(old, new, 1))
        for fragment in (REPEATED + "\n" + REPEATED, REPEATED.rsplit("\n", 1)[0],
                         REPEATED + "\n1.75 1 1 2 3"):
            with self.assertRaises(ValueError):
                report(LOG + fragment)

    def test_midpoint(self):
        full = FULL + "\n" + MIDPOINT
        current = report(full, report(FULL))
        self.assertEqual(len(current["comparison"]["added"]), 4)
        self.assertEqual(current["speedups"]["projection/midpoint_hvp/checkpoint_us"], 0.8)
        self.assertEqual(current["bytes"]["projection/midpoint_gradient/checkpoint_scratch"], 20784)
        for text in (full + "\n" + MIDPOINT, full.replace("day 5475", "day 365"),
                     full.replace("checksum 501", "checksum 502", 1)):
            with self.assertRaises(ValueError):
                report(text)

    def test_midpoint_hessian(self):
        old = FULL + "\n" + MIDPOINT
        full = old + "\n" + MID_HESSIAN
        current = report(full, report(old))
        self.assertEqual(len(current["comparison"]["added"]), 2)
        self.assertEqual(current["speedups"]["projection/midpoint_hessian/checkpoint_us"], 0.4)
        self.assertEqual(current["bytes"]["projection/midpoint_hessian/ordinary_scratch"], 4906112)
        for text in (full + "\n" + MID_HESSIAN, full.replace("41082", "41081", 1),
                     full.replace("Checkpoint Hessian", "Ordinary Hessian")):
            with self.assertRaises(ValueError):
                report(text)

    def test_projection_matrices(self):
        full = FULL + "\n" + MATRICES
        current = report(full, report(FULL))
        self.assertEqual(len(current["comparison"]["added"]), 4)
        self.assertEqual(current["speedups"]["projection/hessian/checkpoint_us"], 0.5)
        self.assertEqual(current["bytes"]["projection/jacobian/checkpoint_scratch"], 20784)
        self.assertEqual(current["bytes"]["projection/hessian/checkpoint_scratch"], 60733)
        for log in (full + "\n" + MATRICES, full.replace("8226252", "42", 1),
                    full.replace("Checkpoint Jacobian", "Ordinary Jacobian")):
            with self.assertRaises(ValueError):
                report(log)
        current["bytes"]["projection/jacobian/ordinary_scratch"] += 1
        with self.assertRaises(ValueError):
            report(full, current)

    def test_extended_metrics(self):
        for log in (FULL, "  " + FULL.replace("\n", "\r\n  ").replace(" ", "   ")):
            current = report(log, report())
            self.assertEqual(len(current["comparison"]["added"]), 32)
            self.assertEqual(current["comparison"]["dropped"], [])
            self.assertEqual(current["comparison"]["regressions"], [])
            self.assertEqual(current["times"]["preparation/schedule_ms"], 2.5)
            self.assertEqual(current["bytes"]["preparation/schedule_peak"], 524388)
            self.assertEqual(current["bytes"]["preparation/prefix_peak"], 236)
            self.assertNotIn("preparation/prefix_ms", current["times"])
            self.assertEqual(current["bytes"]["preparation/saveinto_peak"], 0)
            self.assertEqual(current["bytes"]["projection_pool/hvp/pool_4_scratch"], 242932)
            self.assertEqual(current["speedups"]["projection_pool/hvp/pool_4_us"], 2.4)
            self.assertEqual(current["speedups"]["archive/custom/save_us"], 4)
            self.assertEqual(current["speedups"]["preparation/composed_ms"], 4)
            self.assertEqual(current["speedups"]["cold_cache/SSE2/JIT/keys_4_callers_4_us"], 2.25)
            self.assertNotIn("cold_cache/SSE2/JIT/keys_1_callers_4_us", current["speedups"])
            self.assertEqual(current["speedups"]["jit_group/mixed/SSE2/shared_us"], 1.7)
            self.assertEqual(current["bytes"]["jit_budget/SSE2/product_code"], 0)
            self.assertNotIn("jit_budget/SSE2/product_us", current["speedups"])
            repeat = report(log, current)
            self.assertEqual(set(repeat["comparison"]["change_bytes"].values()), {0})
            self.assertEqual(set(repeat["comparison"]["change_percent"].values()), {0})

    def test_extended_validation(self):
        with self.assertRaises(ValueError):
            tracker.report(LOG, PLATFORM, "current", require_extended=True)
        for text in (FULL + "\n" + PREP, FULL + "\n" + ARCHIVE, FULL + "\n" + "Difference 1 2",
                     FULL.replace(CACHE, ""), FULL.replace(BUDGET, ""), FULL.replace(GROUPS, "")):
            with self.assertRaises(ValueError):
                report(text)
        for good, bad in [("262144, samples 7", "262144, samples 5"), ("Prefix 3", "Prefix 4"),
                          ("12583168 3.00", "12583168 0"), ("SaveInto 524294 0", "SaveInto 524294 2"),
                          ("4 242932 3000", "4 60733 3000"), ("Custom 1100", "Custom 1101"),
                          ("12289 nodes", "12288 nodes"), ("4 4 3200", "4 4 inf"),
                          ("samples 7, SSE2 JIT", "samples 7, AVX2 JIT"),
                          ("4771708", "4771709"), ("4145182 2629642", "4145182 892916"),
                          ("Product 0", "Product 9"), ("Difference 4320029", "Difference 0")]:
            with self.subTest(field=good), self.assertRaises(ValueError):
                report(FULL.replace(good, bad))

    def test_extended_baseline(self):
        for key in ["archive/expanded", "preparation/saveinto_peak", "projection_pool/jvp/pool_4_scratch",
                    "jit_budget/SSE2/product_code", "jit_group/arithmetic/SSE2/shared_code"]:
            old = report(FULL)
            old["bytes"][key] += 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                report(FULL, old)
        old = report(FULL)
        del old["times"]["preparation/composed_ms"]
        with self.assertRaises(ValueError):
            report(FULL, old)
        changes = report(FULL.replace("524388 2.5", "525388 3.5"), report(FULL))["comparison"]
        self.assertEqual(changes["regressions"], ["preparation/schedule_ms"])
        self.assertEqual(changes["change_bytes"]["preparation/schedule_peak"], 1000)

    def test_extended_interpreted(self):
        skipped = " skipped (native code unavailable)"
        no_jit = FULL.replace(JIT, "SSE2 JIT pair" + skipped).replace(BUDGET, "")
        no_jit = no_jit.replace(COMPILES, "\n".join(" ".join(line.split()[:3]) + skipped
                                                   for line in COMPILES.splitlines()))
        no_jit = no_jit.replace(GROUPS, "\n".join(GROUPS.splitlines()[:2]) +
                                "\nArithmetic SSE2" + skipped + "\nMixed SSE2" + skipped)
        no_jit = no_jit.replace(CACHE, CACHE.replace("SSE2 JIT", "SSE2 interpreted"))
        data = report(no_jit, report(FULL))
        self.assertNotIn("jit_group/mixed/SSE2/shared_us", data["times"])
        self.assertIn("jit_budget/SSE2/product_us", data["comparison"]["dropped"])
        self.assertIn("cold_cache/SSE2/interpreted/keys_4_callers_1_us", data["comparison"]["added"])
        self.assertEqual(data["comparison"]["regressions"], [])

    def test_measurement_environment(self):
        log = "   " + ENVIRONMENT + "\r\n" + LOG
        previous = report(log)
        env = previous["environment"]
        self.assertEqual(env["cpu"], "Intel(R) Xeon(R) CPU @ 2.80GHz")
        self.assertEqual(env["logical_cpus"], 4)
        self.assertEqual(env["bits"], 32)
        self.assertEqual(env["build"], "Release")
        self.assertIn("MSVC-19.44", tracker.summary(previous))
        same = report(log, previous)
        self.assertEqual(same["comparison"]["baseline_environment"], env)
        self.assertNotIn("environments differ", tracker.summary(same))
        for old, new in (("4, CPU", "8, CPU"), ("Intel(R)", "Other"),
                         ("Release", "Debug"), ("MSVC", "Clang"), ("32,", "64,")):
            changed = report(log.replace(old, new, 1), previous)
            self.assertIn("environments differ", tracker.summary(changed))
            self.assertEqual(changed["comparison"]["regressions"], [])
        self.assertIn("lacks environment", tracker.summary(report(log, report())))
        self.assertIn("lacks environment", tracker.summary(report(LOG, previous)))
        self.assertNotIn("environment", report(LOG))
        unknown = report(log.replace("4, CPU", "0, CPU"))
        self.assertIn("unknown logical CPUs", tracker.summary(unknown))

    def test_invalid_environment(self):
        for text in (ENVIRONMENT + "\n" + ENVIRONMENT, ENVIRONMENT.replace("32,", "16,"),
                     ENVIRONMENT.replace("CPU @", "CPU &#124;"), ENVIRONMENT.replace("4, CPU", "-1, CPU"),
                     ENVIRONMENT.replace("Release", "Release|"), ENVIRONMENT.replace("MSVC", "X" * 129)):
            with self.assertRaises(ValueError):
                report(text + "\n" + LOG)
        previous = report(ENVIRONMENT + "\n" + LOG)
        for key, invalid in (("cpu", "test\nlabel"), ("bits", 32.0), ("logical_cpus", True),
                             ("compiler", "|"), ("build", None), ("extra", "text")):
            damaged = dict(previous, environment=dict(previous["environment"], **{key: invalid}))
            with self.assertRaises(ValueError):
                report(LOG, damaged)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            log, baseline, output, summary = [root / name for name in ("log", "base", "out", "summary")]
            log.write_text(LOG, encoding="utf-8-sig")
            summary.write_text("Existing\n", encoding="utf-8")
            args = ["--log", str(log), "--platform", PLATFORM]
            with patch.dict("os.environ", GITHUB_STEP_SUMMARY=str(summary)), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(tracker.main(args + ["--output", str(baseline), "--revision", "main",
                                                      "--no-summary"]), 0)
                self.assertEqual(summary.read_text(encoding="utf-8"), "Existing\n")
                log.write_text(LOG.replace("100.00", "111.00"), encoding="utf-8")
                args += ["--output", str(output), "--threshold-percent", "10"]
                with self.assertRaises(SystemExit) as missing:
                    tracker.main(args + ["--strict"])
                self.assertEqual(missing.exception.code, 2)
                args += ["--baseline", str(baseline)]
                self.assertEqual(tracker.main(args), 0)
                markdown = summary.read_text(encoding="utf-8")
                self.assertTrue(markdown.startswith("Existing\n"))
                self.assertIn("+11.00% slower", markdown)
                self.assertEqual(tracker.main(args + ["--strict"]), 1)
                result = json.loads(output.read_text(encoding="utf-8"))
                self.assertEqual(result["comparison"]["regressions"], [GRADIENT])
                self.assertEqual(result["comparison"]["baseline_revision"], "main")
                baseline.write_text("{", encoding="utf-8")
                with self.assertRaises(SystemExit) as invalid:
                    tracker.main(args)
                self.assertEqual(invalid.exception.code, 2)

    def test_keep_source_measurements(self):
        with tempfile.TemporaryDirectory() as folder, contextlib.redirect_stderr(io.StringIO()):
            log, base = [Path(folder) / name for name in ("input.log", "baseline.json")]
            log.write_text(LOG, encoding="utf-8")
            original = json.dumps(report())
            base.write_text(original, encoding="utf-8")
            for output in (log, base):
                with self.assertRaises(SystemExit) as invalid:
                    tracker.main(["--log", str(log), "--platform", PLATFORM,
                                  "--baseline", str(base), "--output", str(output)])
                self.assertEqual(invalid.exception.code, 2)
            self.assertEqual(log.read_text(encoding="utf-8"), LOG)
            self.assertEqual(base.read_text(encoding="utf-8"), original)


if __name__ == "__main__":
    unittest.main()
