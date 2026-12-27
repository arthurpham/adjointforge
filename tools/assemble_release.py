"""Verify the four tested CPack ZIPs without extracting or rebuilding them."""

import hashlib
import os
from pathlib import Path
import re
import shutil
import stat
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
CMAKE = "lib/cmake/AdjointForge/AdjointForge"
CONFIG = CMAKE + "Config.cmake"
VERSION_FILE = CMAKE + "ConfigVersion.cmake"
INFO = "share/AdjointForge/build-Release.txt"
LICENSE = "share/licenses/AdjointForge/LICENSE"
TARGETS = {
    "headers": None,
    "Linux-64bit-GNU-jit": ("Linux", "64", "GNU", "x86_64"),
    "Windows-32bit-MSVC-jit": ("Windows", "32", "MSVC", "Win32"),
    "Windows-64bit-MSVC-jit": ("Windows", "64", "MSVC", "x64"),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def project_version():
    source = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")
    match = re.search(r"^project\(AdjointForge\s+VERSION\s+(\d+\.\d+\.\d+)\s", source, re.M)
    require(match, "Missing project version")
    return match.group(1)


def package_prefix(version, revision, tag):
    require(re.fullmatch(r"[a-f0-9]{40}|[a-f0-9]{64}", revision), "Invalid revision")
    if tag:
        require(tag == f"v{version}", f"Expected tag v{version}, got {tag!r}")
        return f"AdjointForge-{version}"
    return f"AdjointForge-{version}-dev.{revision[:12]}"


def verify_package(path, target, version, revision, sources):
    root = path.stem + "/"
    with ZipFile(path) as archive:
        members = set()
        files = set()
        for item in archive.infolist():
            name = item.filename
            relative = name.removeprefix(root)
            require(name.startswith(root) and "\\" not in name and ":" not in name
                    and not set(relative.split("/")).intersection({".", ".."})
                    and "//" not in name and not stat.S_ISLNK(item.external_attr >> 16),
                    f"Unsafe ZIP member {name!r}")
            require(name.casefold() not in members, f"Duplicate ZIP member {name!r}")
            members.add(name.casefold())
            if not item.is_dir():
                files.add(relative)
        require(archive.testzip() is None, "ZIP integrity check failed")

        def read(name):
            require(name in files, f"Missing {name}")
            return archive.read(root + name)

        expected = set(sources) | {CONFIG, VERSION_FILE, CMAKE + "Targets.cmake"}
        if target:
            system, bits, compiler, architecture = target
            library = ("libadjointforge_acceleration.a" if system == "Linux"
                       else "adjointforge_acceleration.lib")
            expected.update({INFO, "lib/" + library, CMAKE + "Targets-release.cmake"})
        require(files == expected, f"Unexpected installation layout {sorted(files ^ expected)}")
        require(f'set(PACKAGE_VERSION "{version}")' in read(VERSION_FILE).decode("utf-8").splitlines(),
                "Wrong CMake package version")
        for key, data in sources.items():
            # Windows checkouts may use CRLF.
            require(read(key).replace(b"\r\n", b"\n") == data.replace(b"\r\n", b"\n"),
                    f"Source mismatch in {key}")
        config = read(CONFIG).decode("utf-8").splitlines()
        enabled = "ON" if target else "OFF"
        for key, value in (("SOURCE_REVISION", f'"{revision}"'),
                           ("Acceleration_FOUND", enabled), ("JIT_FOUND", enabled)):
            require(f"set(AdjointForge_{key} {value})" in config, f"Wrong {key}")
        if not target:
            return

        lines = read(INFO).decode("utf-8").splitlines()
        info = dict(line.split("=", 1) for line in lines)
        require(len(lines) == len(info), "Duplicate build field")
        expected = {
            "version": version, "revision": revision, "system": system, "bits": bits,
            "target": architecture, "configuration": "Release", "jit": "ON",
            "archive": library, "sha256": hashlib.sha256(read("lib/" + library)).hexdigest(),
            "msvc_runtime": "MultiThreadedDLL" if system == "Windows" else "",
        }
        for key, value in expected.items():
            require(info.get(key) == value, f"Incorrect build field {key}")
        require(info.get("compiler", "").startswith(compiler + " "), "Wrong compiler")
        require("SSE2" in info.get("simd", "").split(","), "Missing baseline SIMD")


def assemble(candidates, output, revision, tag, sources):
    version = project_version()
    prefix = package_prefix(version, revision, tag)
    expected = {f"{prefix}-{name}.zip": target for name, target in TARGETS.items()}
    files = sorted(path for path in candidates.rglob("*") if path.is_file())
    names = sorted(path.name for path in files)
    require(names == sorted(expected), f"Expected {sorted(expected)}, found {names}")
    for path in files:
        print(f"Checking {path.name}")
        verify_package(path, expected[path.name], version, revision, sources)

    output.mkdir()
    with (output / "SHA256SUMS").open("w", encoding="ascii", newline="\n") as sums:
        for path in files:
            dest = output / path.name
            shutil.copyfile(path, dest)
            sums.write(f"{hashlib.sha256(dest.read_bytes()).hexdigest()}  {dest.name}\n")


if __name__ == "__main__":
    sources = {p.relative_to(ROOT).as_posix(): p.read_bytes()
               for p in (ROOT / "include" / "adjointforge").rglob("*") if p.is_file()}
    sources[LICENSE] = (ROOT / "LICENSE").read_bytes()
    assemble(Path("candidates"), Path("dist"), os.environ["GITHUB_SHA"],
             os.environ.get("RELEASE_TAG", ""), sources)
