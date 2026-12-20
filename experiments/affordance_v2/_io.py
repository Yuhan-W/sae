"""Stable serialization and atomic publication of experiment artifacts."""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def encode(value):
    return json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()


def digest(value):
    return hashlib.sha256(encode(value)).hexdigest()


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_bytes())


@contextmanager
def atomic_path(destination):
    """Publish with a same-directory rename, including on shared filesystems."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, suffix=destination.suffix, delete=False) as f:
        temp = Path(f.name)
    try:
        yield temp
        temp.replace(destination)
    finally:
        temp.unlink(missing_ok=True)


def write_bytes(path, data):
    with atomic_path(path) as temp:
        temp.write_bytes(data)


def write_json(path, value):
    write_bytes(path, (json.dumps(value, indent=2, allow_nan=False, sort_keys=True) + "\n").encode())


def receipts(directory, names, filename="SHA256SUMS"):
    lines = [f"{sha256(directory / name)}  {name}\n" for name in sorted(names)]
    write_bytes(directory / filename, "".join(lines).encode())
