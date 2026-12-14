"""Build the code-only release from an explicit allowlist."""
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT = Path(__file__).resolve().parent
FILES = (
    "LICENSE", "README.md", "LEARNING.md", ".gitignore", ".gitattributes", "build_engine.py",
    "pack_source.py", "evaluate.py", "compare_seats.py", "requirements.txt", "requirements-view.txt",
    "duel.py", "challenge.py", "train_duelist.py", "refine_duelist.py", "DUELIST.md",
    "train_duelist.cmd", "play_duelist.cmd", "watch_duelist.cmd",
    "arena/duelist.py", "arena/audit.py", "arena/rivals.py",
    "tests/test_challenge.py", "tests/test_duelist.py", "tests/test_counter.py",
    "tests/test_rivals.py", "tests/test_audit.py",
    "train_temporal.cmd", "train_temporal_100.cmd", "play_temporal.cmd",
    "train.cmd", "train_live.cmd", "train_100.cmd", "play.cmd", "play_100.cmd", "watch.cmd",
    "arena/__init__.py", "arena/credit.py", "arena/__main__.py", "arena/game.py", "arena/learning.py",
    "arena/model.py", "arena/monitor.py", "arena/checkpoint.py",
    "engine/arena.go", "engine/arena.patch", "engine/IKEMEN-LICENSE.txt",
    "tests/test_credit.py", "tests/test_evaluate.py", "tests/test_compare_seats.py",
    "tests/test_arena.py", "tests/test_session.py",
)


if __name__ == "__main__":
    path = ROOT / "rwkv-arena-source.zip"
    with ZipFile(path, "w", ZIP_DEFLATED) as archive:
        for name in FILES:
            archive.write(ROOT / name, "rwkv_arena/" + name)
    print(path)
