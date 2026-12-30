"""Build the offline library or run the native Bull regression test."""

from pathlib import Path
import argparse
import os
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
TARGET = HERE / "runtime/bull/attack"


def build(test):
    windows = os.name == "nt"
    compiler = (
        ["zig", "cc"]
        if windows
        else [os.environ.get("CC", "cc"), "-fPIC", "-D__declspec(x)="]
    )
    flags = [
        "-O2",
        "-DSTREAMER",
        "-DBULL_ARENA",
        "-I.",
        "-I../../jepa",
        "-I../../source/builder-calibration/tools/boss_lab/boss_paths",
        "-I../../source/builder-calibration/native",
    ]
    with tempfile.TemporaryDirectory(dir=TARGET) as tmp:
        dest = Path(tmp) / ("check.exe" if test else "attack.so")
        sources = [str(HERE / "test_burst.c")] if test else ["-shared", "attack.c"]
        subprocess.run(
            [*compiler, *flags, *sources, "-o", str(dest), "-lm"],
            cwd=TARGET,
            check=True,
        )
        if test:
            subprocess.run([str(dest)], check=True)
        else:
            dest.replace(TARGET / "attack.so")
            print("Built", TARGET / "attack.so")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--test", action="store_true", help="Compile and run the blast regression test"
    )
    build(parser.parse_args().test)
