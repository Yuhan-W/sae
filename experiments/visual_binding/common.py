"""Atomic artifacts and immutable experiment provenance."""
from __future__ import annotations
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile
import importlib.metadata
import numpy as np


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".partial-")
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def atomic_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".partial-")
    try:
        with os.fdopen(fd, "wb") as handle:
            np.savez_compressed(handle, **arrays)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def source_hash():
    root = Path(__file__).parent
    return digest({str(p.relative_to(root)): file_hash(p) for p in sorted(root.rglob("*.py"))})


def provenance():
    packages = {}
    for package in ("torch", "torchvision", "transformers", "numpy", "Pillow", "scikit-learn"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        commit = None
    return {"python": platform.python_version(), "platform": platform.platform(),
            "packages": packages, "git_commit": commit, "source_sha256": source_hash()}


def initialize_run(path, config):
    """Reject incompatible resume, including changed experiment source."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    environment = provenance()
    runtime = {key: environment[key] for key in ("python", "packages")}
    spec = json.loads(json.dumps({"config": config, "source_sha256": source_hash(), "runtime": runtime}))
    target = path / "run.json"
    if target.exists():
        previous = read_json(target)
        if previous["spec"] != spec:
            raise ValueError("Run configuration/source changed; choose a new output directory.")
        return previous["run_id"]
    record = {"spec": spec, "run_id": digest(spec), "environment": environment}
    atomic_json(target, record)
    return record["run_id"]


def complete_shard(path, run_id):
    path = Path(path)
    marker = path / "complete.json"
    if not marker.exists():
        return False
    record = read_json(marker)
    if record["run_id"] != run_id:
        raise ValueError(f"Mismatched shard: {path}")
    for name, expected in record["files"].items():
        if not (path / name).is_file() or file_hash(path / name) != expected:
            raise ValueError(f"Corrupt completed shard: {path / name}")
    return True


def finish_shard(path, run_id, filenames):
    path = Path(path)
    atomic_json(path / "complete.json", {"run_id": run_id,
                "files": {name: file_hash(path / name) for name in filenames}})
