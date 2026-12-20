"""Collect Qwen2-VL language-model residuals from generic English text."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from experiments.visual_binding.collect import backend_from_args
from experiments.visual_binding.common import atomic_json, file_hash, provenance


def _strip_gutenberg(text: str) -> str:
    lines = text.splitlines(keepends=True)
    start = next((i for i, line in enumerate(lines) if "*** START OF" in line), None)
    end = next((i for i, line in enumerate(lines) if "*** END OF" in line), None)
    if start is not None and end is not None and start < end:
        return "".join(lines[start + 1:end])
    return text


def collect_generic(backend, texts, output, layers, chunk_tokens=256, skip_first=16,
                   max_tokens=1_000_000, batch=16, seed=20261130, *, overwrite=False,
                   input_hashes=None, args=None):
    """Collect selected block outputs from shuffled, non-overlapping text chunks.

    run.json n_chunks counts chunks contributing any row; n_chunks_partial (0 or 1) marks a final chunk truncated by max_tokens.
    """
    output = Path(output)
    layers = list(layers)
    if not layers or len(set(layers)) != len(layers):
        raise ValueError("layers must be a non-empty sequence of unique indices")
    if chunk_tokens < 1 or not 0 <= skip_first < chunk_tokens:
        raise ValueError("chunk_tokens must be positive and skip_first must be in [0, chunk_tokens)")
    if max_tokens < 0 or batch < 1:
        raise ValueError("max_tokens must be non-negative and batch must be positive")
    blocks = backend.model.model.language_model.layers
    if any(layer < 0 or layer >= len(blocks) for layer in layers):
        raise ValueError("Invalid zero-based language-model block index")
    targets = [output / f"layer_{layer}.npy" for layer in layers]
    manifest_path = output / "run.json"
    if not overwrite and any(path.exists() for path in [*targets, manifest_path]):
        raise FileExistsError("An output already exists; pass overwrite=True to replace it")

    tokenizer = backend.processor.tokenizer
    text = "\n".join(_strip_gutenberg(value) for value in texts)
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    n_chunks = len(token_ids) // chunk_tokens
    chunks = np.asarray(token_ids[:n_chunks * chunk_tokens], dtype=np.int64).reshape(n_chunks, chunk_tokens)
    order = np.random.default_rng(seed).permutation(n_chunks)
    collected = {layer: [] for layer in layers}
    n_tokens = 0
    n_chunks_full = 0
    n_chunks_partial = 0
    device = backend.device

    def hook_for(layer):
        def capture(module, inputs, result):
            state = result[0] if isinstance(result, tuple) else result
            captured[layer] = state.detach()
        return capture

    for offset in range(0, n_chunks, batch):
        if n_tokens >= max_tokens:
            break
        selected = chunks[order[offset:offset + batch]]
        input_ids = torch.as_tensor(selected, dtype=torch.long, device=device)
        attention_mask = torch.ones_like(input_ids)
        captured, handles = {}, []
        try:
            for layer in layers:
                handles.append(blocks[layer].register_forward_hook(hook_for(layer)))
            backend.model.model.rope_deltas = None
            with torch.inference_mode():
                backend.model.model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        finally:
            for handle in handles:
                handle.remove()
        kept = chunk_tokens - skip_first
        take = min(len(selected) * kept, max_tokens - n_tokens)
        full = take // kept
        partial = 1 if take % kept else 0
        for layer in layers:
            values = captured[layer][:, skip_first:, :].reshape(-1, captured[layer].shape[-1])[:take]
            collected[layer].append(values.to(device="cpu", dtype=torch.float16).numpy())
        n_tokens += take
        n_chunks_full += full
        n_chunks_partial += partial

    arrays = {layer: np.concatenate(collected[layer], axis=0) if collected[layer]
              else np.empty((0, int(backend.model.config.text_config.hidden_size)), dtype=np.float16)
              for layer in layers}
    for layer, values in arrays.items():
        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite residual values at layer {layer}")

    output.mkdir(parents=True, exist_ok=True)
    for layer, values in arrays.items():
        target = output / f"layer_{layer}.npy"
        if target.exists() and not overwrite:
            raise FileExistsError(f"Output already exists: {target}")
        np.save(target, values)
    manifest = {"args": args or {"layers": layers, "chunk_tokens": chunk_tokens,
                                  "skip_first": skip_first, "max_tokens": max_tokens,
                                  "batch": batch, "seed": seed},
                "input_sha256": input_hashes or [],
                "n_chunks": n_chunks_full + n_chunks_partial,
                "n_chunks_full": n_chunks_full, "n_chunks_partial": n_chunks_partial,
                "n_tokens": n_tokens, "d": int(next(iter(arrays.values())).shape[1]),
                "provenance": provenance()}
    atomic_json(manifest_path, manifest)
    return arrays


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--text", nargs="+", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--layers", default="12,21")
    parser.add_argument("--chunk-tokens", type=int, default=256)
    parser.add_argument("--skip-first", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=1_000_000)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--model", default="Qwen/Qwen2-VL-7B-Instruct")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--size", type=int, default=448)
    parser.add_argument("--candidate-batch", type=int, default=4)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    layers = [int(value) for value in args.layers.split(",") if value]
    texts = [path.read_text(encoding="utf-8") for path in args.text]
    hashes = [{"path": str(path), "sha256": file_hash(path)} for path in args.text]
    backend_args = argparse.Namespace(model=args.model, revision=args.revision, device=args.device,
                                      dtype=args.dtype, layers=layers,
                                      candidate_batch=args.candidate_batch, seed=args.seed)
    backend = backend_from_args(backend_args, args.size)
    json_args = {key: ([str(item) for item in value] if isinstance(value, list)
                       and value and all(isinstance(item, Path) for item in value)
                       else str(value) if isinstance(value, Path) else value)
                 for key, value in vars(args).items()}
    collect_generic(backend, texts, args.output, layers, args.chunk_tokens, args.skip_first,
                    args.max_tokens, args.batch, args.seed, overwrite=args.overwrite,
                    input_hashes=hashes, args=json_args)


if __name__ == "__main__":
    main()
