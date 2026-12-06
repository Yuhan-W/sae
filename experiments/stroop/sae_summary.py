"""Summarize reconstruction and acceptance for the Q2 Stroop SAEs."""

import argparse
import os
from pathlib import Path
import tempfile

import numpy as np

from experiments.sae_analysis.sae import TopKSAE
from experiments.sae_analysis.train import _finite_or_none, evaluate
from experiments.stroop.sae_collect import completed_layer_paths
from experiments.visual_binding.common import atomic_json, read_json

SAES = {"a6": ("visual", 6), "a12": ("visual", 12), "c21": ("text", 21), "c24": ("text", 24)}
FVU_MAX = {"visual": 0.05, "text": 0.01}
DEAD_MAX = 0.10
SEEDS = (0, 1, 2)


def _accepted(kind, metrics):
    fvu = metrics["val"]["fvu"]
    train_dead = metrics["train"]["dead_fraction"]
    return fvu is not None and train_dead is not None and fvu <= FVU_MAX[kind] and train_dead < DEAD_MAX


def _validation_subsets(shards_dir, layer, kind, val_every):
    field = "is_glyph" if kind == "visual" else "is_final"
    names = ("glyph_fvu", "background_fvu") if kind == "visual" else ("final_fvu", "non_final_fvu")
    batches = {name: [] for name in names}
    for path in completed_layer_paths(shards_dir, layer):
        with np.load(path, allow_pickle=False) as shard:
            validation = shard["group_index"] % val_every == 0
            if not validation.any():
                continue
            h = shard["h"][validation].astype(np.float32)
            mask = shard[field][validation]
            for name, selected in zip(names, (mask, ~mask)):
                batches[name].append(h[selected])
    if not any(batches.values()):
        raise ValueError(f"No validation rows for layer {layer} from {shards_dir}.")
    return {name: np.concatenate(rows) for name, rows in batches.items()}


def summarize(sae_root, collect_root, output, device="cpu") -> dict:
    """Evaluate each trained seed on Stroop subsets and write the acceptance reports."""
    sae_root, collect_root, output = Path(sae_root), Path(collect_root), Path(output)
    rows, verdicts = [], {}
    for name, (kind, layer) in SAES.items():
        shards_dir = collect_root / kind
        sae_rows, subsets, val_every = [], None, None
        for seed in SEEDS:
            run = sae_root / f"{name}_s{seed}"
            row = {"name": name, "kind": kind, "layer": layer, "seed": seed,
                   "status": "missing", "accepted": False}
            metrics_path = run / "metrics.json"
            if metrics_path.is_file():
                config = read_json(run / "config.json")
                run_id = read_json(shards_dir / "run.json")["run_id"]
                if config["train_provenance"]["run_id"] != run_id:
                    raise ValueError(f"{run.name}: training run ID does not match {shards_dir}.")
                n_shards = sum(1 for _ in completed_layer_paths(shards_dir, layer))
                if config["train_provenance"]["n_shards"] != n_shards:
                    raise ValueError(f"{run.name}: trained on {config['train_provenance']['n_shards']} "
                                     f"shards, but {shards_dir} now has {n_shards} completed shards.")
                if config["layer"] != layer:
                    raise ValueError(f"{run.name}: expected layer {layer}, got {config['layer']}.")
                seed_val_every = config["text_val_every"]
                if type(seed_val_every) is not int or seed_val_every < 2:
                    raise ValueError(f"{run.name}: text_val_every must be an integer of at least 2.")
                metrics = _finite_or_none(read_json(metrics_path))
                if subsets is None:
                    val_every = seed_val_every
                    subsets = _validation_subsets(shards_dir, layer, kind, val_every)
                elif seed_val_every != val_every:
                    raise ValueError(
                        f"{run.name}: text_val_every {seed_val_every} differs from {val_every} "
                        f"for earlier {name} seeds."
                    )
                model = TopKSAE.from_checkpoint(run / "sae.pt", map_location=device)
                row.update(
                    status="complete", accepted=_accepted(kind, metrics),
                    text_val_every=val_every,
                    fvu=metrics["val"]["fvu"], l0=metrics["val"]["l0"],
                    val_dead_fraction=metrics["val"]["dead_fraction"],
                    train_dead_fraction=metrics["train"]["dead_fraction"],
                    val_extra_fvu=metrics.get("val_extra", {}).get("fvu"),
                )
                row.update({key: evaluate(model, h, device)["fvu"] if len(h) else None
                            for key, h in subsets.items()})
            sae_rows.append(row)
        rows.extend(sae_rows)
        verdicts[name] = {"all_seeds_accepted": all(row["accepted"] for row in sae_rows)}

    result = _finite_or_none({
        "rows": rows, "saes": verdicts, "thresholds": {"fvu_max": FVU_MAX, "dead_max": DEAD_MAX},
        "inputs": {"sae_root": str(sae_root), "collect_root": str(collect_root),
                   "device": str(device)},
    })
    columns = [
        ("name", "SAE"), ("seed", "Seed"), ("status", "Status"), ("fvu", "Task-val FVU"),
        ("glyph_fvu", "Glyph FVU"), ("background_fvu", "Background FVU"),
        ("final_fvu", "Final FVU"), ("non_final_fvu", "Non-final FVU"), ("l0", "L0"),
        ("train_dead_fraction", "Train dead"), ("val_dead_fraction", "Val dead"),
        ("val_extra_fvu", "C4/shape val FVU"), ("accepted", "Accepted"),
    ]
    lines = [
        "# Q2 Stroop SAE acceptance", "",
        "Each seed must meet task-val FVU <= 0.05 for visual SAEs or <= 0.01 for text SAEs "
        "and have a training dead fraction < 0.10.", "",
        "| " + " | ".join(label for _, label in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in result["rows"]:
        cells = []
        for key, _ in columns:
            value = row.get(key)
            if key == "accepted":
                cells.append("yes" if value else "no")
            elif value is None:
                cells.append("-")
            else:
                cells.append(f"{value:.4f}" if isinstance(value, float) else str(value))
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(["", "All seeds accepted for each SAE"])
    for name, verdict in verdicts.items():
        lines.append(f"- {name} {'yes' if verdict['all_seeds_accepted'] else 'no'}")

    atomic_json(output / "sae_summary.json", result)
    fd, temporary = tempfile.mkstemp(dir=output, prefix=".partial-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            handle.write("\n".join(lines) + "\n")
        os.replace(temporary, output / "sae_summary.md")
    finally:
        Path(temporary).unlink(missing_ok=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sae-root", required=True)
    parser.add_argument("--collect-root", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    summarize(args.sae_root, args.collect_root, args.output, args.device)


if __name__ == "__main__":
    main()
