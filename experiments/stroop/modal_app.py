"""Run the existing Q2 Stroop phase 2b stages on Modal."""

from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
from threading import Event, Thread
from time import perf_counter
from uuid import uuid4

import modal

from experiments.visual_binding.prefetch import DEFAULT_MODEL as MODEL
from experiments.visual_binding.prefetch import DEFAULT_REVISION as REVISION

APP_NAME = "q2-stroop"
REPO_ROOT = Path("/opt/sae")
WORK_ROOT = Path("/work")
MODEL_ROOT = Path("/model-cache")
TORCH_VERSION = "2.15.0"
TORCHVISION_VERSION = "0.29.2"
TORCH_INDEX = "https://download.pytorch.org/whl/cu128"

app = modal.App(APP_NAME)
models = modal.Volume.from_name("q2-stroop-models", create_if_missing=True, version=2)
work = modal.Volume.from_name("q2-stroop-work", create_if_missing=True, version=2)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("util-linux")
    .pip_install(f"torch=={TORCH_VERSION}", f"torchvision=={TORCHVISION_VERSION}",
                 index_url=TORCH_INDEX)
    .pip_install("numpy==2.5.5", "Pillow==13.0.0", "scikit-learn==1.9.1",
                 "transformers==4.57.1", "matplotlib==3.10.9", "huggingface-hub==0.36.2")
    .env({"PYTHONPATH": REPO_ROOT.as_posix()})
    .add_local_dir(Path(__file__).resolve().parents[1], (REPO_ROOT / "experiments").as_posix(),
                   ignore=["**/__pycache__/**", "**/tests/**", "superposition/**"])
)

STAGE_KEYS = {
    "collect": ("DATA OUT C4_TEXT GENERIC_OUT GENERIC_LAYERS SHAPE_DATA SHAPE_COLLECTION "
                "SHAPE_LAYER MAX_GROUPS PER_WORD_FONT").split(),
    "splice": "DATA SAE_ROOT OUT NAMES SEEDS MAX_GROUPS COLLECT".split(),
    "train": ("SAE SEEDS CONCURRENT STEPS COLLECT DATA PER_WORD_FONT SAE_ROOT GENERIC_L21 "
              "GENERIC_L24 MAX_EXTRA WIDTH LR_WARMUP LR_DECAY_FRAC BALANCE EVAL_EVERY SUMMARY").split(),
    "summary": ["SAE_ROOT", "COLLECT", "SPLICE"],
    "shape": ["SHAPE_DATA", "SHAPE_COLLECTION"],
}
PATH_KEYS = set(
    "DATA OUT C4_TEXT GENERIC_OUT SHAPE_DATA SHAPE_COLLECTION COLLECT SAE_ROOT "
    "GENERIC_L21 GENERIC_L24 SPLICE".split()
)
REQUIRED_KEYS = {"summary": ("SAE_ROOT", "COLLECT"), "shape": ("SHAPE_DATA", "SHAPE_COLLECTION")}
VALUE_PATTERN = re.compile(r"[A-Za-z0-9_.,:=+/ -]{0,200}")
PROCESS_ENV = {
    "HF_HOME": MODEL_ROOT.as_posix(),
    "HF_HUB_OFFLINE": "1",
    "PY": "python",
    "VENV": "/nonexistent",
    "PYTHONPATH": REPO_ROOT.as_posix(),
    "PYTHONUNBUFFERED": "1",
    "PATH": os.environ.get("PATH", os.defpath),
}


def link_workspace(repo: Path, work: Path) -> None:
    """Expose the volume directories at the paths used by the phase 2 scripts."""
    for name in ("data", "runs"):
        link = repo / name
        target = (work / name).absolute()
        if link.is_symlink():
            if link.resolve() != target.resolve():
                raise RuntimeError(f"{link} points somewhere other than {target}")
        elif link.exists():
            raise RuntimeError(f"{link} already exists and is not a symlink")
        target.mkdir(parents=True, exist_ok=True)
        if not link.is_symlink():
            link.symlink_to(target, target_is_directory=True)


def build_stage(stage: str, env: dict[str, str]) -> tuple[list[str], dict[str, str]]:
    """Validate and construct a GPU stage command and its environment overrides."""
    if stage not in STAGE_KEYS:
        raise ValueError(f"Unknown stage {stage!r}")
    for key, value in env.items():
        if key not in STAGE_KEYS[stage]:
            raise ValueError(f"Unknown key {key!r} for stage {stage!r}")
        if not isinstance(value, str) or not VALUE_PATTERN.fullmatch(value):
            raise ValueError(f"Invalid value for {key}")
        if key in PATH_KEYS:
            parts = value.split("/")
            if parts[0] not in ("data", "runs") or any(part in ("", "..") for part in parts):
                raise ValueError(f"{key} must be a relative path under data or runs")
    for key in REQUIRED_KEYS.get(stage, ()):
        if key not in env:
            raise ValueError(f"Stage {stage!r} requires {key}")

    if stage == "summary":
        argv = ["python", "-m", "experiments.stroop.sae_summary", "--sae-root", env["SAE_ROOT"],
                "--collect-root", env["COLLECT"], "--output", env["SAE_ROOT"], "--device", "cuda"]
        if "SPLICE" in env:
            argv.extend(["--splice", env["SPLICE"]])
    elif stage == "shape":
        argv = ["python", "-m", "experiments.visual_binding.collect", "--data", env["SHAPE_DATA"],
                "--output", env["SHAPE_COLLECTION"], "--revision", REVISION, "--layers", "6",
                "--candidate-batch", "4", "--prompt-batch", "4", "--seed", "20261115"]
    else:
        argv = ["bash", f"experiments/stroop/sae_{stage}.sbatch"]
    return argv, {**env, **PROCESS_ENV}


def _commit_work():
    try:
        work.commit()
    except Exception as error:
        print(f"Work volume commit failed: {error}", flush=True)


def _commit_periodically(stop):
    while not stop.wait(10 * 60):
        _commit_work()


@app.function(image=image, gpu="L40S", cpu=4, memory=49152, timeout=24 * 60 * 60, retries=0,
              volumes={WORK_ROOT.as_posix(): work,
                       MODEL_ROOT.as_posix(): models.with_mount_options(read_only=True)})
def run_stage(stage: str, env: dict[str, str] | None = None):
    """Run one GPU stage and stream its output to a persistent log."""
    from experiments.visual_binding.common import source_hash

    started = perf_counter()
    link_workspace(REPO_ROOT, WORK_ROOT)
    argv, overrides = build_stage(stage, env if env is not None else {})
    logs = WORK_ROOT / "logs"
    logs.mkdir(exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    log_path = logs / f"{stage}-{timestamp}-{uuid4().hex[:6]}.log"
    stop = Event()
    committer = Thread(target=_commit_periodically, args=(stop,), daemon=True)
    committer.start()
    try:
        with log_path.open("x", encoding="utf-8", buffering=1) as log:
            header = json.dumps({"stage": stage, "env": env or {}, "argv": argv,
                                 "source_sha256": source_hash()}, sort_keys=True)
            print(header, file=log)
            print(header, flush=True)
            with subprocess.Popen(argv, cwd=REPO_ROOT, env={**os.environ, **overrides},
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True) as process:
                for line in process.stdout:
                    log.write(line)
                    print(line, end="", flush=True)
                returncode = process.wait()
    finally:
        stop.set()
        committer.join()
        _commit_work()
    if returncode != 0:
        raise RuntimeError(f"{stage} exited with status {returncode}. Log: {log_path}")
    return {"stage": stage, "returncode": returncode, "log": str(log_path),
            "seconds": perf_counter() - started}


def compare_manifests(new: dict, reference: dict, ignore_config=("matplotlib_version",)) -> dict:
    """Compare manifest contents and locate up to 20 differences."""
    differences = []

    def compare(left, right, path):
        if len(differences) >= 20:
            return
        if isinstance(left, dict) and isinstance(right, dict):
            ignored = {"dataset_id"} if not path else set(ignore_config) if path == "config" else set()
            for key in sorted((left.keys() | right.keys()) - ignored):
                child = f"{path}.{key}" if path else key
                if key in left and key in right:
                    compare(left[key], right[key], child)
                else:
                    differences.append(child)
                if len(differences) >= 20:
                    break
        elif isinstance(left, list) and isinstance(right, list):
            for index in range(max(len(left), len(right))):
                child = f"{path}[{index}]"
                if index < min(len(left), len(right)):
                    compare(left[index], right[index], child)
                else:
                    differences.append(child)
                if len(differences) >= 20:
                    break
        elif left != right:
            differences.append(path)

    compare(new, reference, "")
    return {"match": not differences, "same_dataset_id": new.get("dataset_id") == reference.get("dataset_id"),
            "differences": differences}


@app.function(image=image, cpu=2, memory=8192, timeout=2 * 60 * 60,
              volumes={WORK_ROOT.as_posix(): work})
def prepare_data():
    """Generate the phase 2b datasets and compare available reference manifests."""
    link_workspace(REPO_ROOT, WORK_ROOT)
    datasets = (
        ("stroop_sae_train", "data/stroop/sae_train_seed20261202",
         "experiments.stroop.dataset", ["--splits", "sae_train"]),
        ("stroop_dev", "data/stroop/seed20261202", "experiments.stroop.dataset", []),
        ("visual_binding_g200", "data/visual_binding/seed20261115_g200",
         "experiments.visual_binding.dataset", ["--groups", "200", "--seed", "20261115"]),
    )
    mismatches = []
    for name, output, module, args in datasets:
        manifest = REPO_ROOT / output / "manifest.json"
        if not manifest.is_file():
            subprocess.run(["python", "-m", module, "--output", output, *args],
                           cwd=REPO_ROOT, check=True)
        reference = WORK_ROOT / "reference" / name / "manifest.json"
        if reference.is_file():
            result = compare_manifests(json.loads(manifest.read_text(encoding="utf-8")),
                                       json.loads(reference.read_text(encoding="utf-8")))
            print(json.dumps({"dataset": name, **result}), flush=True)
            if not result["match"]:
                mismatches.append(name)
    work.commit()
    if mismatches:
        raise RuntimeError(f"Reference manifest comparison failed for {', '.join(mismatches)}")


@app.function(image=image, cpu=2, memory=8192, timeout=2 * 60 * 60,
              volumes={MODEL_ROOT.as_posix(): models}, env={"HF_HOME": MODEL_ROOT.as_posix()})
def prefetch():
    """Download and commit the pinned Qwen2-VL snapshot."""
    from huggingface_hub import snapshot_download

    snapshot_download(MODEL, revision=REVISION,
                      allow_patterns=["*.json", "*.txt", "*.jinja", "*.safetensors"])
    models.commit()
    print(f"Cached {MODEL}@{REVISION}")


@app.function(image=image, cpu=2, memory=8192)
def env_check():
    """Report the image environment without allocating a GPU."""
    import matplotlib

    print(f"python: {sys.version}")
    for package in ("torch", "torchvision", "transformers", "numpy", "Pillow",
                    "scikit-learn", "matplotlib", "huggingface_hub"):
        print(f"{package}: {version(package)}")
    for command in ("flock", "bash"):
        print(f"{command}: {shutil.which(command) or 'missing'}")
    print(f"matplotlib font directory: {Path(matplotlib.get_data_path()) / 'fonts' / 'ttf'}")
