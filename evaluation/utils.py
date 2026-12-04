"""Simulator installation paths, result I/O and provenance."""

from contextlib import contextmanager, redirect_stderr, redirect_stdout
import hashlib
from importlib.metadata import PackageNotFoundError, version
from importlib.util import find_spec
import json
import os
from pathlib import Path
import sys
import tempfile
import traceback


def package_directory(name):
    """Locate an installed package without executing its initializer."""
    try:
        spec = find_spec(name)
    except ModuleNotFoundError:
        spec = None
    if spec is None or spec.origin is None:
        raise ImportError(f"{name} is not installed in {sys.executable}; follow its simulator setup in README.md")
    return Path(spec.origin).resolve().parent


def atomic_json(path, value, *, sort_keys=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(value, stream, indent=2, sort_keys=sort_keys, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


@contextmanager
def task_log_output(path, mode="w"):
    """Capture Python and native simulator output in the owning task's log."""
    with Path(path).open(mode, buffering=1) as log:
        sys.stdout.flush()
        sys.stderr.flush()
        saved = [os.dup(fd) for fd in (1, 2)]
        try:
            for fd in (1, 2):
                os.dup2(log.fileno(), fd)
            with redirect_stdout(log), redirect_stderr(log):
                try:
                    yield log
                except Exception:
                    traceback.print_exc()
                    raise
        finally:
            log.flush()
            for fd, original in zip((1, 2), saved):
                os.dup2(original, fd)
                os.close(original)


def source_identity(root, paths, packages=()):
    """Fingerprint Python sources, selected assets and installed dependencies."""
    root = Path(root)
    files = set()
    for name in paths:
        path = root / name
        files.update(path.rglob("*.py") if path.is_dir() else [path])
    if not files:
        raise FileNotFoundError(f"No simulator sources under {root}")
    hashes = {
        str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(files)
    }
    versions = {}
    for name in packages:
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return {
        "source_sha256": hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest(),
        "packages": versions,
    }
