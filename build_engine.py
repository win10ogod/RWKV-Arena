"""Build a separate, pinned Ikemen worker without changing the game tree."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
COMMIT = "d7c7178022d66bed49f2cf6bd22d0ecfe62ebbf5"
UPSTREAM = "https://github.com/ikemen-engine/Ikemen-GO.git"


def build_environment():
    env = os.environ.copy()
    if os.name == "nt":
        env.setdefault("CGO_CFLAGS", "-O1 -g")
        # Prefer a MinGW-w64 GCC 13 toolchain if several are on PATH.
        if "CC" not in env:
            for entry in os.get_exec_path():
                gcc = Path(entry) / "gcc.exe"
                if not gcc.is_absolute() or not gcc.is_file():
                    continue
                result = subprocess.run([gcc, "-dumpversion"], capture_output=True)
                if result.stdout.strip().split(b".")[0] == b"13":
                    env["CC"] = str(gcc)
                    if any(gcc.parents[1].glob("lib/gcc/x86_64-w64-mingw32/*/libgcc_eh.a")):
                        break
    return env


def main():
    env = build_environment()
    print("Building Ikemen worker with", env.get("CC", "default Go C compiler"), flush=True)
    out = HERE / "bin" / ("ik-arena.exe" if os.environ.get("GOOS", "") == "windows"
                          or os.name == "nt" else "ik-arena")
    out.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        def run(*command):
            subprocess.run(command, cwd=tmp, env=env, check=True)

        run("git", "init", "-q")
        run("git", "config", "core.autocrlf", "false")
        run("git", "fetch", "--depth=1", UPSTREAM, COMMIT)
        run("git", "checkout", "--detach", COMMIT)
        run("git", "apply", HERE / "engine/arena.patch")
        shutil.copyfile(HERE / "engine/arena.go", Path(tmp) / "src/arena.go")
        run("go", "build", "-o", out, "./src")
    print(out)


if __name__ == "__main__":
    main()
