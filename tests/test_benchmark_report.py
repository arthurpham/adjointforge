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


# The exponential benchmark deliberately repeats the vector math column names.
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
LOG = f"""[100%] Built target adjointforge_vector_math_benchmark
{VECTOR}
Discounted bond, rows 2051, rates 61, nodes 428, samples 7
{COLUMNS}
scalar interpreted standard 1 999 999 0 0 -5193
{SPARSE}
[100%] Built target adjointforge_measure
"""
GRADIENT = "vector_math/SSE2/JIT/vectorMath/price_gradient_ns"
POOL = "parallel_sparse/pool_4/portfolio_us"
PLATFORM = "Windows-Win32"


def report(text=LOG, baseline=None, threshold=20):
    return tracker.report(text, PLATFORM, "current", baseline, threshold)


class ReportTests(unittest.TestCase):
    def test_platform_logs(self):
        for log in [LOG, "  " + LOG.replace("\n", "\r\n  ").replace(" ", "   ")]:
            data = report(log)
            self.assertEqual(len(data["times"]), 14)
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
        added = report(LOG, report(scalar))
        self.assertIn(GRADIENT, added["comparison"]["added"])
        self.assertEqual(len(added["comparison"]["change_percent"]), 6)
        self.assertEqual(added["comparison"]["regressions"], [])
        self.assertIn("Added", tracker.summary(added))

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
