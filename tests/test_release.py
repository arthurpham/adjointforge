"""Release assembly and CPack integration tests. Run with Python 3.9+."""

import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import assemble_release as release


VERSION = release.project_version()
REVISION = "ab" * 20
TAG = "v" + VERSION
HEADER = "include/adjointforge/adjointforge.hpp"
SOURCES = {HEADER: b"// public\n", release.LICENSE: b"License\n"}
LIB = b"static library"


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.inputs = self.root / "candidates"
        self.output = self.root / "dist"

    def fixtures(self, tag=TAG, change=None):
        prefix = release.package_prefix(VERSION, REVISION, tag)
        for platform, target in release.TARGETS.items():
            name = prefix + "-" + platform
            enabled = "ON" if target else "OFF"
            files = dict(SOURCES)
            files[release.CMAKE + "Targets.cmake"] = b"# targets"
            files[release.VERSION_FILE] = f'set(PACKAGE_VERSION "{VERSION}")'.encode()
            files[release.CONFIG] = (
                f'set(AdjointForge_SOURCE_REVISION "{REVISION}")\n'
                f"set(AdjointForge_Acceleration_FOUND {enabled})\n"
                f"set(AdjointForge_JIT_FOUND {enabled})\n"
            ).encode()
            if target:
                system, bits, compiler, arch = target
                windows = system == "Windows"
                lib = "adjointforge_acceleration.lib" if windows else "libadjointforge_acceleration.a"
                runtime = "MultiThreadedDLL" if windows else ""
                files[release.CMAKE + "Targets-release.cmake"] = b"# release"
                files["lib/" + lib] = LIB
                files[release.INFO] = (
                    f"version={VERSION}\nrevision={REVISION}\nsystem={system}\nbits={bits}\n"
                    f"target={arch}\nsimd=SSE2,AVX2\ncompiler={compiler} 1.0\n"
                    f"configuration=Release\nmsvc_runtime={runtime}\njit=ON\narchive={lib}\n"
                    f"sha256={hashlib.sha256(LIB).hexdigest()}\n"
                ).encode()
                if windows:
                    files[HEADER] = b"// public\r\n"
            if change and platform.startswith("Windows-32"):
                change(files)
            folder = self.inputs / platform
            folder.mkdir(parents=True, exist_ok=True)
            with ZipFile(folder / (name + ".zip"), "w") as archive:
                for key, data in files.items():
                    archive.writestr(name + "/" + key, data)

    def assemble(self, tag=TAG):
        release.assemble(self.inputs, self.output, REVISION, tag, SOURCES)

    def test_release(self):
        self.fixtures()
        self.assemble()
        sums = (self.output / "SHA256SUMS").read_text().splitlines()
        self.assertEqual(len(sums), 4)
        for path in self.inputs.rglob("*.zip"):
            self.assertNotIn("-dev", path.name)
            self.assertEqual(path.read_bytes(), (self.output / path.name).read_bytes())
            self.assertIn(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.name}", sums)

    def test_snapshot(self):
        self.fixtures("")
        with self.assertRaisesRegex(ValueError, "Expected"):
            self.assemble()
        self.assemble("")
        self.assertEqual(len(list(self.output.glob(f"*-dev.{REVISION[:12]}-*.zip"))), 4)

    def test_wrong_tag(self):
        for tag in [VERSION, TAG + "-rc1", TAG + ".1", TAG + "\n", "v999.0.0"]:
            with self.subTest(tag=tag), self.assertRaisesRegex(ValueError, "Expected tag"):
                self.assemble(tag)

    def test_duplicate_and_missing(self):
        self.fixtures()
        path = next(self.inputs.rglob("*.zip"))
        duplicate = self.inputs / path.name
        shutil.copyfile(path, duplicate)
        with self.assertRaisesRegex(ValueError, "Expected"):
            self.assemble()
        duplicate.unlink()
        path.unlink()
        with self.assertRaisesRegex(ValueError, "Expected"):
            self.assemble()
        self.assertFalse(self.output.exists())

    def test_invalid_packages(self):
        for name, change in (
            ("stale config", lambda f: f.update({release.CONFIG: b""})),
            ("wrong version", lambda f: f.update({release.VERSION_FILE: b"stale"})),
            ("unintended file", lambda f: f.update({"private.log": b"build log"})),
            ("different header", lambda f: f.update({HEADER: b"stale"})),
            ("wrong library", lambda f: f.update({"lib/adjointforge_acceleration.lib": b"bad"})),
            ("wrong width", lambda f: f.update({release.INFO: f[release.INFO].replace(b"bits=32", b"bits=64")})),
            ("duplicate field", lambda f: f.update({release.INFO: f[release.INFO] + b"bits=32\n"})),
            ("traversal", lambda f: f.update({"../outside": b""})),
            ("case collision", lambda f: f.update({HEADER.upper(): b"bad"})),
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.fixtures(change=change)
                self.assemble()
            self.assertFalse(self.output.exists())

    def test_release_cpack(self):
        # Exercise the real stable naming path without creating a Git tag.
        build = self.root / "build"
        subprocess.run(["cmake", "-S", str(release.ROOT), "-B", str(build),
                        "-DBUILD_TESTING=OFF", "-DADJOINTFORGE_RELEASE_PACKAGE=ON",
                        "-DADJOINTFORGE_SOURCE_REVISION=" + REVISION], check=True)
        subprocess.run(["cpack", "-C", "Release", "-G", "ZIP"], cwd=build, check=True)
        sources = {p.relative_to(release.ROOT).as_posix(): p.read_bytes()
                   for p in (release.ROOT / "include").rglob("*.hpp")}
        sources[release.LICENSE] = (release.ROOT / "LICENSE").read_bytes()
        release.verify_package(build / f"AdjointForge-{VERSION}-headers.zip",
                               None, VERSION, REVISION, sources)


if __name__ == "__main__":
    unittest.main()
