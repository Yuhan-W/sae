"""Remote entry points for the existing visual binding baseline."""
import json
from pathlib import Path
import re
from time import perf_counter
from types import SimpleNamespace

import modal

from experiments.visual_binding.prefetch import DEFAULT_MODEL, DEFAULT_REVISION

APP_NAME = "sae-visual-binding"
DATA_VOLUME = "sae-visual-binding-runs"
MODEL_VOLUME = "sae-visual-binding-models"
DATA_ROOT = Path("/runs")
MODEL_ROOT = Path("/model-cache")
SEED = 20261115

app = modal.App(APP_NAME)
runs = modal.Volume.from_name(DATA_VOLUME, create_if_missing=True, version=2)
models = modal.Volume.from_name(MODEL_VOLUME, create_if_missing=True, version=2)

source = Path(__file__).resolve().parent
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.8.0", "torchvision==0.23.0",
                 index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("transformers==4.57.1", "huggingface-hub==0.36.2",
                 "numpy==2.3.4", "Pillow==12.0.0", "scikit-learn==1.7.2")
    .env({"PYTHONPATH": "/opt/sae"})
    .add_local_dir(source, "/opt/sae/experiments/visual_binding", ignore=["**/__pycache__/**"])
)

gpu_options = {
    "image": image,
    "gpu": "L40S",
    "cpu": 2,
    "memory": 32768,
    "timeout": 20 * 60,
    "scaledown_window": 5,
    "env": {"HF_HOME": str(MODEL_ROOT), "HF_HUB_OFFLINE": "1"},
    "volumes": {DATA_ROOT: runs, MODEL_ROOT: models.with_mount_options(read_only=True)},
}


def run_dir(run_name):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", run_name):
        raise ValueError("Use 1–80 letters, digits, underscores, or hyphens; start with a letter or digit.")
    return DATA_ROOT / run_name


def model_args(seed):
    return SimpleNamespace(model=DEFAULT_MODEL, revision=DEFAULT_REVISION,
                           device="cuda", dtype="bfloat16", layers=None,
                           candidate_batch=4, seed=seed)


def model_specification(args):
    return {"name": args.model, "revision": args.revision, "device": args.device,
            "dtype": args.dtype, "seed": args.seed}


@app.function(image=image, cpu=2, memory=4096, timeout=20 * 60,
              volumes={MODEL_ROOT: models}, env={"HF_HOME": str(MODEL_ROOT)})
def prefetch(model: str = DEFAULT_MODEL, revision: str = DEFAULT_REVISION):
    """Cache the pinned public weights without holding a GPU."""
    from huggingface_hub import snapshot_download

    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Use a pinned model revision.")
    snapshot_download(model, revision=revision,
                      allow_patterns=["*.json", "*.txt", "*.jinja", "*.safetensors"])
    models.commit()
    print(f"Cached {model}@{revision}")


@app.function(image=image, cpu=1, memory=4096, timeout=10 * 60, volumes={DATA_ROOT: runs})
def prepare(run_name: str, groups: int = 20, seed: int = SEED):
    """Generate a named baseline dataset in the run volume."""
    from experiments.visual_binding.dataset import generate

    directory = run_dir(run_name)
    manifest = generate(directory / "data", groups=groups, seed=seed)
    runs.commit()
    print(json.dumps({"dataset_id": manifest["dataset_id"], "groups": len(manifest["groups"])}))


def gpu_report(directory, phase, started, ready, run_id):
    import torch
    from experiments.visual_binding.common import atomic_json

    report = {"run_id": run_id, "phase": phase,
              "gpu": torch.cuda.get_device_name(), "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
              "peak_reserved_bytes": torch.cuda.max_memory_reserved(), "setup_seconds": ready - started,
              "work_seconds": perf_counter() - ready}
    atomic_json(directory / f"{phase}-latest.json", report)
    runs.commit()
    print(json.dumps(report))


@app.function(**gpu_options)
def collect_gpu(run_name: str, max_groups: int = 1):
    """Collect a bounded number of new scene groups, resuming from committed checkpoints."""
    import torch
    from experiments.visual_binding.collect import backend_from_args, collect
    from experiments.visual_binding.common import read_json

    if max_groups < 1:
        raise ValueError("max_groups must be positive.")
    directory = run_dir(run_name)
    config = read_json(directory / "data" / "manifest.json")["config"]
    started = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    args = model_args(config["seed"])
    backend = backend_from_args(args, config["size"])
    ready = perf_counter()
    run_id = collect(directory / "data", directory / "collection", backend, model_specification(args),
                     prompt_batch=4, max_groups=max_groups, on_checkpoint=runs.commit)
    gpu_report(directory, "collection", started, ready, run_id)


@app.function(**gpu_options)
def patch_gpu(run_name: str, max_pairs: int = 1, per_split: int = 10):
    """Run bounded baseline residual patching after collection is complete."""
    import torch
    from experiments.visual_binding.collect import backend_from_args
    from experiments.visual_binding.common import complete_shard, read_json
    from experiments.visual_binding.patch import patch_run

    if max_pairs < 1 or per_split < 1:
        raise ValueError("max_pairs and per_split must be positive.")
    directory = run_dir(run_name)
    data = directory / "data"
    collection = directory / "collection"
    manifest = read_json(data / "manifest.json")
    parent = read_json(collection / "run.json")
    if not all(complete_shard(collection / "groups" / group["group_id"], parent["run_id"])
               for group in manifest["groups"]):
        raise ValueError("Complete collection before patching so every planned donor is available.")
    started = perf_counter()
    torch.cuda.reset_peak_memory_stats()
    args = model_args(manifest["config"]["seed"])
    backend = backend_from_args(args, manifest["config"]["size"])
    ready = perf_counter()
    run_id = patch_run(data, collection, directory / "patches", backend, model_specification(args),
                       seed=args.seed, per_split=per_split, max_pairs=max_pairs, on_checkpoint=runs.commit)
    gpu_report(directory, "patches", started, ready, run_id)


@app.function(image=image, cpu=4, memory=16384, timeout=30 * 60, volumes={DATA_ROOT: runs})
def analyze_cpu(run_name: str, include_patches: bool = False, allow_partial: bool = False):
    """Analyze the baseline in place and log only a compact completion summary."""
    from experiments.visual_binding.analyze import analyze
    from experiments.visual_binding.common import read_json

    directory = run_dir(run_name)
    config = read_json(directory / "data" / "manifest.json")["config"]
    output = directory / ("analysis-with-patches" if include_patches else "analysis")
    if allow_partial:
        output = output.with_name(output.name + "-partial")
    result = analyze(directory / "data", directory / "collection", output,
                     patches=directory / "patches" if include_patches else None,
                     allow_partial=allow_partial, seed=config["seed"])
    runs.commit()
    print(json.dumps({"included_groups": len(result["included_groups"]), "partial": result["partial"],
                      "analysis": str(output / "analysis.json")}))
