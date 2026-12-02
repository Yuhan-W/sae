"""Train and evaluate a TopK SAE and save the run's provenance."""

import argparse
from datetime import datetime
import hashlib
import json
from numbers import Real
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
import warnings

import numpy as np
import torch
from torch.nn import functional as F

from .activations import (
    SPLITS, VARIANTS, check_collection_matches, collect_tokens, load_manifest, load_text_shards,
    write_standin,
)
from .sae import TopKSAE, save_checkpoint, scale_from_data


def _finite_or_none(obj):
    """Replace non-finite floating-point values recursively with JSON nulls."""
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, dict):
        return {key: _finite_or_none(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_finite_or_none(value) for value in obj]
    if isinstance(obj, float) and not np.isfinite(obj):
        return None
    return obj


@torch.no_grad()
def evaluate(
    model: TopKSAE, h: np.ndarray, device: str = "cpu", chunk: int = 8192,
) -> dict:
    """Measure reconstruction in raw units and code sparsity over all rows."""
    model = model.to(device)
    tokens = torch.as_tensor(h, dtype=torch.float32)
    mean = tokens.mean(dim=0, dtype=torch.float64).to(device)
    fired = torch.zeros(model.width, dtype=torch.bool, device=device)
    squared_error = total_variation = cosine = 0.0
    nonzero = 0
    for batch in tokens.split(chunk):
        batch = batch.to(device)
        z = model.encode_raw(batch)
        reconstructed = model.decode_raw(z)
        batch64 = batch.double()
        reconstructed64 = reconstructed.double()
        squared_error += (batch64 - reconstructed64).square().sum().item()
        total_variation += (batch64 - mean).square().sum().item()
        cosine += F.cosine_similarity(batch64, reconstructed64, dim=-1).sum().item()
        active = z.ne(0)
        nonzero += active.sum().item()
        fired |= active.any(dim=0)

    # FVU is undefined when the data have no variation; strict JSON stores it as null.
    fvu = squared_error / total_variation if total_variation else None
    return {
        "fvu": fvu, "mse_per_token": squared_error / len(tokens), "cosine": cosine / len(tokens),
        "l0": nonzero / len(tokens), "dead_fraction": (~fired).sum().item() / model.width,
    }


def _save_training_state(path: Path, state: dict) -> None:
    """Replace the checkpoint only after its temporary file is fully written."""
    temporary = path.with_name(path.name + ".tmp")
    try:
        torch.save(state, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


@torch.no_grad()
def _resample_dead_(model, optimizer, train_x, steps_since_fired, dead_steps,
                    generator, pool, enc_scale, device) -> int:
    """Replace dead decoder columns with unit reconstruction residuals."""
    dead = steps_since_fired > dead_steps
    dead_idx = dead.nonzero().flatten()
    n_dead = dead_idx.numel()
    if not n_dead:
        return 0

    pool_x = train_x
    if len(train_x) > pool:
        indices = torch.randperm(len(train_x), generator=generator, device="cpu")[:pool]
        pool_x = train_x[indices.to(train_x.device)]
    x = pool_x.to(device, dtype=torch.float32)
    residuals = x - model(x)[0]
    losses = residuals.square().sum(dim=1).cpu()
    weights = losses.double().square()
    if not weights.any():
        weights.fill_(1)
    chosen = torch.multinomial(weights, n_dead, replacement=True, generator=generator)
    directions = residuals[chosen.to(residuals.device)]
    norms = directions.norm(dim=1, keepdim=True)
    zero = norms.squeeze(1) == 0
    n_zero = zero.sum().item()
    if n_zero:
        random_vectors = torch.randn(n_zero, model.d, generator=generator, device="cpu")
        directions[zero] = F.normalize(random_vectors, dim=1).to(device)
        norms[zero] = 1
    directions.div_(norms)

    alive_enc_norm = model.W_enc[~dead].norm(dim=1).mean() if n_dead < model.width else 1.0
    model.W_dec[:, dead_idx] = directions.T
    model.W_enc[dead_idx] = directions * enc_scale * alive_enc_norm
    model.b_enc[dead_idx] = 0
    for param, index in ((model.W_enc, dead_idx), (model.W_dec, (slice(None), dead_idx)),
                         (model.b_enc, dead_idx)):
        state = optimizer.state.get(param, {})
        for key in ("exp_avg", "exp_avg_sq"):
            if key in state:
                state[key][index] = 0
    steps_since_fired[dead_idx] = 0
    return n_dead


def train_sae(
    train_h: np.ndarray, val_h: np.ndarray, *, width: int, k: int, steps: int,
    batch_size: int = 4096, lr: float = 5e-4, seed: int = 0, device: str = "cpu",
    aux_k: int | None = None, aux_coef: float = 1 / 32, dead_steps: int = 200,
    log_every: int = 100, state_path: str | Path | None = None, checkpoint_every: int = 0,
    resume: bool = False, time_budget_s: float | None = None, stop_at_step: int | None = None,
    resample_every: int = 0, resample_until: int | None = None, resample_pool: int = 16384,
    resample_enc_scale: float = 0.2, data_on_device: bool = False,
) -> tuple[TopKSAE, dict]:
    """Train on image-token rows and evaluate the train and validation sets on completion."""
    if (not isinstance(checkpoint_every, int) or isinstance(checkpoint_every, bool)
            or checkpoint_every < 0):
        raise ValueError("checkpoint_every must be a non-negative integer")
    if time_budget_s is not None and (
        not isinstance(time_budget_s, Real) or not 0 <= time_budget_s < float("inf")
    ):
        raise ValueError("time_budget_s must be a finite, non-negative number")
    if stop_at_step is not None and (
        not isinstance(stop_at_step, int) or isinstance(stop_at_step, bool)
        or not 1 <= stop_at_step <= steps
    ):
        raise ValueError("stop_at_step must be an integer between 1 and steps")
    if state_path is None and (checkpoint_every or resume or time_budget_s is not None
                               or stop_at_step is not None):
        raise ValueError("state_path is required for checkpointing, resume, or early stopping")
    if state_path is not None:
        state_path = Path(state_path)
    if resume and not state_path.exists():
        raise FileNotFoundError(f"Training state does not exist: {state_path}")
    if resample_every < 0 or resample_pool <= 0:
        raise ValueError("resample_every must be non-negative and resample_pool must be positive")
    if resample_every > 0 and resample_until is None:
        resample_until = int(0.6 * steps)

    torch.manual_seed(seed)
    for name, h in (("train_h", train_h), ("val_h", val_h)):
        if h.ndim != 2 or not h.size or h.dtype.kind != "f" or not np.isfinite(h).all():
            raise ValueError(f"{name} must be a non-empty, finite 2-D float array")
    if train_h.shape[1] != val_h.shape[1]:
        raise ValueError("Training and validation activations must have the same dimension")
    float32_max = np.finfo(np.float32).max
    if np.abs(train_h).max() > float32_max or np.abs(val_h).max() > float32_max:
        raise ValueError("values exceed the float32 range")

    scale = scale_from_data(train_h)
    new_defaults = {
        "resample_every": 0, "resample_until": None, "resample_pool": 16384,
        "resample_enc_scale": 0.2, "data_on_device": False,
    }
    train_config = {
        "width": width, "k": k, "steps": steps, "batch_size": batch_size, "lr": lr,
        "seed": seed, "aux_k": aux_k, "aux_coef": aux_coef, "dead_steps": dead_steps,
        "log_every": log_every, "resample_every": resample_every, "resample_until": resample_until,
        "resample_pool": resample_pool, "resample_enc_scale": resample_enc_scale,
        "data_on_device": data_on_device,
    }
    data = None
    if state_path is not None:
        train_bytes = memoryview(np.ascontiguousarray(train_h, dtype=np.float32))
        data = {
            "train_shape": list(train_h.shape),
            "train_sha256": hashlib.sha256(train_bytes).hexdigest(),
            "scale": scale,
        }
        del train_bytes
    state = None
    if resume:
        state = torch.load(state_path, map_location="cpu")
        if state["format"] != 1:
            raise ValueError(f"Unsupported training state format: {state['format']}")
        differences = []
        saved_config = {**new_defaults, **state["train_config"]}
        for saved, current in ((saved_config, train_config), (state["data"], data)):
            for key in sorted(saved.keys() | current.keys()):
                if key not in saved or key not in current or saved[key] != current[key]:
                    differences.append(
                        f"{key} (saved={saved.get(key, '<missing>')!r}, "
                        f"current={current.get(key, '<missing>')!r})"
                    )
        if differences:
            raise ValueError("Training state mismatch: " + ", ".join(differences))

    model = TopKSAE(train_h.shape[1], width, k, scale)
    train_x = torch.as_tensor(train_h, dtype=torch.float32, device="cpu") / scale
    model = model.to(device)
    if state is None:
        with torch.no_grad():
            model.b_dec.copy_(train_x.mean(dim=0).to(device))
    else:
        model.load_state_dict(state["model"])

    is_cuda = torch.device(device).type == "cuda"
    if data_on_device and is_cuda:
        train_x = train_x.to(device, torch.float16)
    elif data_on_device:
        warnings.warn("data_on_device requires a CUDA device; keeping training data on CPU")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999))
    batch_generator = torch.Generator(device="cpu").manual_seed(seed)
    resample_generator = torch.Generator(device="cpu").manual_seed((seed + 1_000_003) % (2 ** 64))
    sample_size = min(batch_size, len(train_x))
    if state is None:
        steps_since_fired = torch.zeros(width, dtype=torch.long, device=device)
        history, sessions, resample_log = [], [], []
        resumed_from_step = None
        start_step = 1
    else:
        optimizer.load_state_dict(state["optimizer"])
        batch_generator.set_state(state["generator"])
        if "resample_generator" in state:
            resample_generator.set_state(state["resample_generator"])
        resample_log = state.get("resample_log", [])
        steps_since_fired = state["steps_since_fired"].to(device)
        history, sessions = state["history"], state["sessions"]
        resumed_from_step = state["step"]
        start_step = resumed_from_step + 1
        del state

    def synchronized_time() -> float:
        if is_cuda:
            torch.cuda.synchronize(device)
        return time.perf_counter()

    def session_record(end_step: int, elapsed: float) -> dict:
        steps_run = end_step - start_step + 1
        return {
            "start_step": start_step if steps_run else end_step,
            "end_step": end_step,
            "seconds": elapsed,
            "tokens_per_second": sample_size * steps_run / elapsed if steps_run and elapsed else None,
            "peak_cuda_memory_bytes": torch.cuda.max_memory_allocated(device) if is_cuda else None,
            "device": str(device),
        }

    def save_state(step: int, elapsed: float) -> list[dict]:
        saved_sessions = [*sessions, session_record(step, elapsed)]
        _save_training_state(state_path, {
            "format": 1, "step": step, "model": model.state_dict(),
            "optimizer": optimizer.state_dict(), "generator": batch_generator.get_state(),
            "resample_generator": resample_generator.get_state(), "resample_log": resample_log,
            "steps_since_fired": steps_since_fired.cpu(), "history": history,
            "sessions": saved_sessions, "train_config": train_config, "data": data,
        })
        return saved_sessions

    if is_cuda:
        torch.cuda.reset_peak_memory_stats(device)
    session_start = window_start = synchronized_time()
    window_start_step = start_step - 1
    for step in range(start_step, steps + 1):
        indices = torch.randint(len(train_x), (sample_size,), generator=batch_generator, device="cpu")
        if data_on_device and is_cuda:
            x = train_x[indices.to(device)].float()
        else:
            x = train_x[indices].to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        x_hat, z = model(x)
        residual = x - x_hat
        mse = residual.square().sum(dim=-1).mean()
        with torch.no_grad():
            steps_since_fired.add_(1)
            steps_since_fired.masked_fill_(z.ne(0).any(dim=0), 0)
            dead = steps_since_fired > dead_steps

        n_dead = dead.sum().item() if aux_coef > 0 else 0
        aux = None
        loss = mse
        if n_dead:
            pre = model.pre_activation(x).masked_fill(~dead, 0)
            values, positions = pre.topk(min(aux_k or 2 * k, n_dead), dim=-1)
            z_aux = torch.zeros_like(pre).scatter_(-1, positions, values)
            e_hat = z_aux @ model.W_dec.T
            aux = (residual.detach() - e_hat).square().sum(dim=-1).mean()
            loss = mse + aux_coef * aux

        loss.backward()
        model.remove_parallel_grad_()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        model.normalize_decoder_()
        if resample_every > 0 and step % resample_every == 0 and step <= resample_until and step < steps:
            n_resampled = _resample_dead_(
                model, optimizer, train_x, steps_since_fired, dead_steps,
                resample_generator, resample_pool, resample_enc_scale, device,
            )
            resample_log.append({"step": step, "n_resampled": n_resampled})

        if step % log_every == 0 or step == steps:
            now = synchronized_time()
            window_seconds = now - window_start
            history.append({
                "step": step, "train_mse": mse.item(), "aux_loss": aux.item() if aux is not None else 0.0,
                "dead_fraction": dead.sum().item() / width,
                "elapsed_s": now - session_start,
                "tokens_per_s": sample_size * (step - window_start_step) / window_seconds
                if window_seconds else None,
            })
            window_start, window_start_step = now, step

        if step < steps:
            if checkpoint_every and step % checkpoint_every == 0:
                save_state(step, synchronized_time() - session_start)
            stop_requested = stop_at_step is not None and step >= stop_at_step
            if stop_requested or time_budget_s is not None:
                elapsed = synchronized_time() - session_start
                if stop_requested or elapsed >= time_budget_s:
                    sessions = save_state(step, elapsed)
                    return model.cpu(), {
                        "completed": False, "step": step, "steps": steps,
                        "state_path": str(state_path), "sessions": sessions, "history": history,
                        "resample_log": resample_log,
                    }

    sessions.append(session_record(steps, synchronized_time() - session_start))
    peak_memory = [session["peak_cuda_memory_bytes"] for session in sessions
                   if session["peak_cuda_memory_bytes"] is not None]
    metrics = {
        "train": evaluate(model, train_h, device), "val": evaluate(model, val_h, device),
        "history": history, "scale": scale, "device": device, **train_config,
        "resample_log": resample_log,
        "completed": True, "sessions": sessions, "resumed_from_step": resumed_from_step,
        "train_seconds": sum(session["seconds"] for session in sessions),
        "peak_cuda_memory_bytes": max(peak_memory, default=None),
    }
    if state_path is not None:
        state_path.unlink(missing_ok=True)
    return model.cpu(), metrics


def _git_output(*args: str) -> str | None:
    """Read repository metadata when Git is available."""
    try:
        return subprocess.check_output(
            ["git", *args], cwd=Path(__file__).resolve().parent,
            stderr=subprocess.DEVNULL, encoding="utf-8",
            env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
        ).strip()
    except (OSError, subprocess.SubprocessError, UnicodeError):
        return None


def _read_extra_tokens(path: Path, d: int) -> tuple[np.ndarray, dict]:
    """Read one NumPy batch and record its source and file hash."""
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
        source.seek(0)
        tokens = np.load(source, allow_pickle=False)
    if not isinstance(tokens, np.ndarray) or tokens.ndim != 2 or tokens.shape[1] != d:
        raise ValueError(f"{path} must contain a 2-D NumPy array with {d} columns")
    if (tokens.dtype.kind != "f" or not np.isfinite(tokens).all()
            or (tokens.size and np.abs(tokens).max() > np.finfo(np.float32).max)):
        raise ValueError(f"{path} must contain finite floating-point values within the float32 range")
    return tokens, {"path": str(path), "sha256": digest.hexdigest()}


def main(argv: list[str] | None = None) -> None:
    """Train from a collection, text shards, or a stand-in and write the outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--standin", action="store_true")
    source.add_argument("--collection", type=Path)
    source.add_argument("--text-shards", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--text-val-every", type=int, default=10)
    parser.add_argument("--standin-groups", type=int, default=20)
    parser.add_argument("--standin-d", type=int, default=64)
    parser.add_argument("--standin-seed", type=int, default=0)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--train-splits", nargs="+", choices=SPLITS, default=["train"])
    parser.add_argument("--val-splits", nargs="+", choices=SPLITS, default=["validation"])
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--max-train-tokens", type=int)
    parser.add_argument("--extra-train-tokens", nargs="*", type=Path, default=[])
    parser.add_argument("--extra-val-fraction", type=float, default=0.0)
    parser.add_argument("--max-extra-tokens", type=int)
    parser.add_argument("--width", type=int, default=4096)
    parser.add_argument("--k", type=int, default=32)
    parser.add_argument("--steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--aux-k", type=int)
    parser.add_argument("--aux-coef", type=float, default=1 / 32)
    parser.add_argument("--dead-steps", type=int, default=200)
    parser.add_argument("--resample-every", type=int, default=0)
    parser.add_argument("--resample-until", type=int)
    parser.add_argument("--resample-pool", type=int, default=16384)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--data-on-device", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--checkpoint-every", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--max-minutes", type=float)
    parser.add_argument("--stop-at-step", type=int)
    args = parser.parse_args(argv)
    if args.standin and args.data is not None:
        parser.error("--data cannot be used with --standin")
    if args.collection is not None and args.data is None:
        parser.error("--collection requires --data")
    if args.text_shards is not None and args.data is not None:
        parser.error("--data cannot be used with --text-shards")
    if args.resume and args.overwrite:
        parser.error("--resume cannot be used with --overwrite")
    if not 0 <= args.extra_val_fraction <= 1:
        parser.error("--extra-val-fraction must be between 0 and 1")
    if args.max_extra_tokens is not None and args.max_extra_tokens < 0:
        parser.error("--max-extra-tokens must be non-negative")

    output = args.output
    state_path = output / "train_state.pt" if (
        args.checkpoint_every is not None or args.resume
        or args.max_minutes is not None or args.stop_at_step is not None
    ) else None
    if args.checkpoint_every is None:
        args.checkpoint_every = 0
    if args.resume:
        if not output.is_dir() or not state_path.is_file():
            raise FileNotFoundError(f"Training state does not exist: {state_path}")
    elif output.exists() and (not output.is_dir() or (any(output.iterdir()) and not args.overwrite)):
        raise FileExistsError(f"Output path is not an empty directory: {output}")
    output.mkdir(parents=True, exist_ok=True)
    if args.text_shards is not None:
        train_h, val_h, text_prov = load_text_shards(
            args.text_shards, args.layer, val_every=args.text_val_every,
            max_train_tokens=args.max_train_tokens, seed=args.seed,
        )
        train_provenance = val_provenance = text_prov
        dataset_id = text_prov["dataset_id"]
        collection_id = dataset_config = None
    else:
        if args.standin:
            standin_root = output / "standin"
            if args.resume or (args.overwrite and standin_root.exists()):
                data_dir, collection_dir = standin_root / "data", standin_root / "collection"
            else:
                data_dir, collection_dir = write_standin(
                    standin_root, n_groups=args.standin_groups, d=args.standin_d, seed=args.standin_seed,
                )
        else:
            data_dir, collection_dir = args.data, args.collection

        manifest = load_manifest(data_dir)
        dataset_id, dataset_config = manifest["dataset_id"], manifest["config"]
        collection_id = check_collection_matches(collection_dir, manifest)
        train_h, train_provenance = collect_tokens(
            collection_dir, manifest, args.layer, args.train_splits,
            variants=args.variants, max_tokens=args.max_train_tokens, seed=args.seed,
        )
        val_h, val_provenance = collect_tokens(
            collection_dir, manifest, args.layer, args.val_splits, variants=args.variants, seed=args.seed,
        )
    extra_sources = []
    extra_val_h = None
    n_extra_train = n_extra_val = 0
    if args.extra_train_tokens:
        extra_train_batches, extra_val_batches = [], []
        rng = np.random.default_rng(args.seed) if args.extra_val_fraction or args.max_extra_tokens is not None else None
        seen_extra_hashes = set()
        for path in args.extra_train_tokens:
            tokens, provenance = _read_extra_tokens(path, train_h.shape[1])
            if args.extra_val_fraction > 0:
                if provenance["sha256"] in seen_extra_hashes:
                    raise ValueError(f"Duplicate --extra-train-tokens source with held-out split: {path}")
                seen_extra_hashes.add(provenance["sha256"])
                order = rng.permutation(len(tokens))
                n_val = round(args.extra_val_fraction * len(tokens))
                if n_val:
                    extra_val_batches.append(tokens[order[:n_val]])
                tokens = tokens[order[n_val:]]
            extra_train_batches.append(tokens)
            extra_sources.append(provenance)
        n_extra_train = sum(len(batch) for batch in extra_train_batches)
        if args.max_extra_tokens is not None and n_extra_train > args.max_extra_tokens:
            extra_train_h = np.concatenate(extra_train_batches, axis=0)
            selected = rng.choice(n_extra_train, size=args.max_extra_tokens, replace=False)
            extra_train_batches = [extra_train_h[selected]]
            n_extra_train = len(selected)
        train_h = np.concatenate([train_h, *extra_train_batches], axis=0)
        if extra_val_batches:
            extra_val_h = np.concatenate(extra_val_batches, axis=0)
            n_extra_val = len(extra_val_h)

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    model, metrics = train_sae(
        train_h, val_h, width=args.width, k=args.k, steps=args.steps,
        batch_size=args.batch_size, lr=args.lr, seed=args.seed, device=device,
        aux_k=args.aux_k, aux_coef=args.aux_coef, dead_steps=args.dead_steps, log_every=args.log_every,
        state_path=state_path, checkpoint_every=args.checkpoint_every, resume=args.resume,
        time_budget_s=60 * args.max_minutes if args.max_minutes is not None else None,
        stop_at_step=args.stop_at_step,
        resample_every=args.resample_every, resample_until=args.resample_until,
        resample_pool=args.resample_pool, data_on_device=args.data_on_device,
    )
    if not metrics["completed"]:
        print(f"Stopped at step {metrics['step']}/{metrics['steps']}; "
              f"state saved to {metrics['state_path']}. Rerun with --resume.")
        return
    if extra_val_h is not None:
        metrics["val_extra"] = evaluate(model, extra_val_h, device)
        metrics["val_mix"] = evaluate(model, np.concatenate([val_h, extra_val_h], axis=0), device)
        model.cpu()
    git_commit = _git_output("rev-parse", "HEAD")
    git_status = _git_output("status", "--porcelain")
    config_args = vars(args).copy()
    if args.text_shards is None:
        del config_args["text_shards"], config_args["text_val_every"]
    else:
        config_args["text_shards"] = str(args.text_shards)
    config = {
        **config_args,
        "collection": str(args.collection) if args.collection is not None else None,
        "data": str(args.data) if args.data is not None else None,
        "output": str(output),
        "extra_train_tokens": [str(path) for path in args.extra_train_tokens],
        "extra_train_token_sources": extra_sources,
        "n_extra_train": n_extra_train,
        "n_extra_val": n_extra_val,
        "resample_until": metrics["resample_until"],
        "resample_enc_scale": metrics["resample_enc_scale"],
        "command": " ".join(sys.argv),
        "train_provenance": train_provenance,
        "val_provenance": val_provenance,
        "dataset_id": dataset_id,
        "collection_dataset_id": collection_id,
        "dataset_config": dataset_config,
        "scale": metrics["scale"],
        "git_commit": git_commit,
        "git_dirty": bool(git_status) if git_status is not None else None,
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "torch": str(torch.__version__)},
        "device_requested": args.device,
        "device": device,
        "created": datetime.now().astimezone().isoformat(),
    }
    if torch.device(device).type == "cuda":
        config["cuda_device_name"] = torch.cuda.get_device_name(device)

    save_checkpoint(model, output / "sae.pt", config)
    (output / "config.json").write_text(
        json.dumps(_finite_or_none(config), indent=2, allow_nan=False), encoding="utf-8",
    )
    (output / "metrics.json").write_text(
        json.dumps(_finite_or_none(metrics), indent=2, allow_nan=False), encoding="utf-8",
    )
    val = metrics["val"]
    fvu_text = f"{val['fvu']:.4f}" if val["fvu"] is not None else "undefined"
    print(f"Val FVU {fvu_text}, L0 {val['l0']:.2f}, dead fraction (val) {val['dead_fraction']:.4f}, "
          f"dead fraction (train) {metrics['train']['dead_fraction']:.4f} -> {output}")


if __name__ == "__main__":
    main()
