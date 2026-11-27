"""Measure paired visual changes in activations, codes, and reconstructions.

For column vectors h in R^d and z in R^m, z = E(h) and h_hat = D(z),
where D is the SAE's raw-unit decoder. Batch matrices H and H_hat in
R^(n x d) and Z in R^(n x m) store these vectors as rows. E and D apply
row-wise, and the error matrix is epsilon = H - H_hat.

Each delta is the variant matrix minus the base matrix, with rows paired
by token position. The Frobenius decomposition is an analytical identity:
||delta H||^2 = ||delta H_hat||^2 + ||delta epsilon||^2
                 + 2 <delta H_hat, delta epsilon>.
"""

import argparse
from collections import defaultdict
from collections.abc import Callable
from datetime import datetime
import csv
import hashlib
from itertools import combinations
import json
from pathlib import Path
import platform

import numpy as np
import torch

from .activations import (
    SPLITS, check_collection_matches, collect_tokens, load_manifest, load_scene, usable_groups,
)
from .sae import TopKSAE
from .train import _finite_or_none, _git_output


PAIRS = (
    "target_recolor", "repeated_color", "nonrepeated_recolor",
    "color_binding_swap", "position_swap",
)
METHODS = ("sae", "random_sae", "pca")
SUMMARY_FIELDS = ("method", "pair", "scope", "space", "metric")
ROW_FIELDS = ("group_id", "split", *SUMMARY_FIELDS, "value")
FRACTIONS = ("frac_captured", "frac_error", "frac_cross")


def _build_method(name, trained, *, collection, manifest, layer, fit_splits,
                  pca_rank, pca_max_tokens, seed, device):
    """Build a representation and return its PCA fit provenance when applicable."""
    if name == "pca":
        if collection is None or manifest is None or layer is None:
            raise ValueError("PCA requires collection, manifest, and layer")
        rank = trained.k if pca_rank is None else pca_rank
        if not 1 <= rank <= trained.d or pca_max_tokens < 1:
            raise ValueError("PCA requires a rank between 1 and d and a positive token limit")
        tokens, provenance = collect_tokens(
            collection, manifest, layer, fit_splits, max_tokens=pca_max_tokens, seed=seed,
        )
        if rank > min(tokens.shape):
            raise ValueError("PCA rank exceeds the dimensions of the fit token matrix")
        centered = tokens.astype(np.float64)
        mean = centered.mean(axis=0)
        centered -= mean
        _, _, right = np.linalg.svd(centered, full_matrices=False)
        basis = right[:rank].T.copy()

        def represent(h):
            z = (h - mean) @ basis
            return z, mean + z @ basis.T

        return represent, {**provenance, "rank": rank}

    if name == "random_sae":
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            model = TopKSAE(**trained.config())
        with torch.no_grad():
            model.b_dec.copy_(trained.b_dec)
    elif name == "sae":
        model = trained
    else:
        raise ValueError(f"Unknown method: {name}")
    model = model.to(device).eval()

    @torch.no_grad()
    def represent(h):
        tokens = torch.as_tensor(h, dtype=torch.float32)
        z = np.empty((len(tokens), model.width), dtype=np.float64)
        reconstructed = np.empty((len(tokens), model.d), dtype=np.float64)
        for start in range(0, len(tokens), 8192):
            batch = slice(start, start + 8192)
            codes = model.encode_raw(tokens[batch].to(device))
            z[batch] = codes.cpu().numpy()
            reconstructed[batch] = model.decode_raw(codes).cpu().numpy()
        return z, reconstructed

    return represent, None


def load_method(
    name, checkpoint_path, *, collection=None, manifest=None, layer=None,
    fit_splits=("train",), pca_rank=None, pca_max_tokens=200000, seed=0, device="cpu",
) -> Callable[[np.ndarray], tuple[np.ndarray | None, np.ndarray]]:
    """Load a method that returns codes and raw-unit reconstructions."""
    trained = TopKSAE.from_checkpoint(checkpoint_path)
    method, _ = _build_method(
        name, trained, collection=collection, manifest=manifest, layer=layer,
        fit_splits=fit_splits, pca_rank=pca_rank, pca_max_tokens=pca_max_tokens,
        seed=seed, device=device,
    )
    return method


def _cosine(left, right):
    squared_product = np.dot(left, left) * np.dot(right, right)
    if squared_product == 0:
        return np.nan
    return float(np.clip(np.dot(left, right) / np.sqrt(squared_product), -1, 1))


def token_metrics(H0, H1, Z0, Z1, R0, R1, scope_mask) -> dict:
    """Measure paired differences and support changes within a token scope."""
    metrics = dict.fromkeys(
        (*FRACTIONS, "cos_recon", "delta_norm", "support_jaccard", "latents_changed"),
        np.nan,
    )
    n_scope = np.count_nonzero(scope_mask)
    if n_scope == 0:
        return metrics

    delta = np.subtract(H1[scope_mask], H0[scope_mask], dtype=np.float64).ravel()
    recon = np.subtract(R1[scope_mask], R0[scope_mask], dtype=np.float64).ravel()
    error = delta - recon
    energy = np.dot(delta, delta)
    norm = np.sqrt(energy)
    metrics["delta_norm"] = norm / np.sqrt(n_scope)
    if norm >= 1e-12:
        metrics.update(
            frac_captured=np.dot(recon, recon) / energy,
            frac_error=np.dot(error, error) / energy,
            frac_cross=2 * np.dot(recon, error) / energy,
            cos_recon=_cosine(recon, delta),
        )
    if Z0 is not None and Z1 is not None:
        support0 = Z0[scope_mask] != 0
        support1 = Z1[scope_mask] != 0
        intersection = np.count_nonzero(support0 & support1, axis=1)
        union = np.count_nonzero(support0 | support1, axis=1)
        jaccard = np.divide(intersection, union, out=np.ones(n_scope), where=union != 0)
        metrics["support_jaccard"] = jaccard.mean()
        metrics["latents_changed"] = (union - intersection).mean()
    return metrics


def pooled(X, coverage, side) -> np.ndarray:
    """Pool a token matrix using the scene's fractional coverage for one side."""
    weights = np.asarray(coverage[side], dtype=np.float64)
    total = weights.sum()
    if total == 0:
        return np.full(X.shape[1], np.nan)
    return (weights / total) @ X


def analyze_group(group, collection, layer, methods: dict) -> tuple[list[dict], list[dict]]:
    """Return long-format metric rows and pooled recolor vectors for a group."""
    group_id, split = group["group_id"], group["split"]
    edited = group["edited_side"]
    other = 1 - edited
    objects = {scene["variant"]: scene["objects"] for scene in group["scenes"]}
    if objects["repeated_color"][other]["color"] != objects["color_binding_swap"][other]["color"]:
        raise ValueError(f"Group {group_id} has different new colors for the reuse comparison")

    scenes = {
        variant: load_scene(collection, group_id, variant, layer)
        for variant in ("base", *PAIRS)
    }
    base = scenes["base"]
    scopes = {}
    for pair in PAIRS:
        coverage = np.concatenate((base["coverage"], scenes[pair]["coverage"]), axis=0)
        scopes[pair] = {
            "object": (coverage > 0).any(axis=0),
            "background": (coverage == 0).all(axis=0),
        }
    recolors = {
        "target_recolor": edited,
        "repeated_color": other,
        "nonrepeated_recolor": other,
    }
    rows, recolor_vectors = [], []
    for name, method in methods.items():
        prefix = {"group_id": group_id, "split": split, "method": name}
        base_z, base_r = method(base["tokens"])
        base_h = base["tokens"]
        base_spaces = {"h": base_h, "h_hat": base_r, "error": base_h - base_r, "z": base_z}
        base_pools = {
            space: [pooled(values, base["coverage"], side) for side in (0, 1)]
            for space, values in base_spaces.items() if values is not None
        }
        for pair in PAIRS:
            scene = scenes[pair]
            h = scene["tokens"]
            z, r = method(h)
            sparse = name in ("sae", "random_sae")
            for scope, mask in scopes[pair].items():
                metrics = token_metrics(
                    base_h, h, base_z if sparse else None, z if sparse else None,
                    base_r, r, mask,
                )
                rows.extend(
                    {**prefix, "pair": pair, "scope": scope, "space": "",
                     "metric": metric, "value": value}
                    for metric, value in metrics.items()
                )

            if pair == "position_swap":
                continue
            spaces = {"h": h, "h_hat": r, "error": h - r, "z": z}
            if pair in recolors:
                side = recolors[pair]
                key = (objects["base"][side]["color"], objects[pair][side]["color"])
                recolor_vectors.extend(
                    {**prefix, "space": space, "key": key,
                     "vector": pooled(values, scene["coverage"], side) - base_pools[space][side]}
                    for space, values in spaces.items() if values is not None
                )
            if pair == "repeated_color":
                # The reuse comparison relies on repeated_color preceding color_binding_swap in PAIRS.
                single = {
                    space: pooled(values, scene["coverage"], other) - base_pools[space][other]
                    for space, values in spaces.items() if values is not None
                }
            if pair == "color_binding_swap":
                for space, values in spaces.items():
                    if values is None:
                        continue
                    changes = [
                        pooled(values, scene["coverage"], side) - base_pools[space][side]
                        for side in (0, 1)
                    ]
                    metrics = {
                        "reuse_cosine": _cosine(single[space], changes[other]),
                        "swap_opposition": _cosine(*changes),
                    }
                    rows.extend(
                        {**prefix, "pair": "", "scope": "", "space": space,
                         "metric": metric, "value": value}
                        for metric, value in metrics.items()
                    )
    return rows, recolor_vectors


def cross_group_consistency(recolor_vectors) -> list[dict]:
    """Compare pooled recolor differences across distinct groups for each color key."""
    partitions = defaultdict(lambda: defaultdict(list))
    for row in recolor_vectors:
        partitions[row["method"], row["space"]][row["key"]].append(row)
    results = []
    for (method, space), keys in partitions.items():
        cosines = []
        n_keys = 0
        for vectors in keys.values():
            if len({row["group_id"] for row in vectors}) < 2:
                continue
            n_keys += 1
            cosines.extend(
                _cosine(left["vector"], right["vector"])
                for left, right in combinations(vectors, 2)
                if left["group_id"] != right["group_id"]
            )
        defined = [value for value in cosines if not np.isnan(value)]
        results.append({
            "method": method, "space": space, "median": np.median(defined) if defined else np.nan,
            "n_pairs": len(cosines), "n_keys": n_keys,
        })
    return results


def summarize(rows, n_boot=1000, seed=0) -> list[dict]:
    """Summarize group metrics and bootstrap the mean over scene groups."""
    if not isinstance(n_boot, (int, np.integer)) or isinstance(n_boot, bool) or n_boot < 1:
        raise ValueError("n_boot must be a positive integer")
    partitions = defaultdict(list)
    for row in rows:
        key = tuple(row[field] for field in SUMMARY_FIELDS)
        values = partitions[key]
        if not np.isnan(row["value"]):
            values.append(row["value"])

    rng = np.random.default_rng(seed)
    results = []
    for key, values in partitions.items():
        n = len(values)
        lower = upper = np.nan
        if n >= 2:
            boot_means = rng.choice(values, size=(n_boot, n), replace=True).mean(axis=1)
            lower, upper = np.percentile(boot_means, [2.5, 97.5])
        results.append({
            **dict(zip(SUMMARY_FIELDS, key)), "n": n,
            "median": np.median(values) if n else np.nan,
            "mean": np.mean(values) if n else np.nan,
            "ci_low": lower, "ci_high": upper,
        })
    return results


def _identity_error(rows):
    """Find the largest normalized decomposition residual where it is defined."""
    terms = defaultdict(dict)
    for row in rows:
        if row["metric"] in FRACTIONS:
            key = tuple(row[field] for field in ("group_id", "method", "pair", "scope"))
            terms[key][row["metric"]] = row["value"]
    return max(
        (abs(sum(values.values()) - 1) for values in terms.values()
         if all(np.isfinite(value) for value in values.values())),
        default=np.nan,
    )


def main(argv=None) -> None:
    """Analyze paired scenes and write the group rows and summary."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--collection", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS[1:]))
    parser.add_argument("--fit-splits", nargs="+", choices=SPLITS, default=["train"])
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=list(METHODS))
    parser.add_argument("--pca-rank", type=int)
    parser.add_argument("--pca-max-tokens", type=int, default=200000)
    def positive_int(value):
        try:
            parsed = int(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError("must be a positive integer") from exc
        if parsed < 1:
            raise argparse.ArgumentTypeError("must be a positive integer")
        return parsed

    parser.add_argument("--bootstrap", type=positive_int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    output = args.output
    if output.exists() and (not output.is_dir() or (any(output.iterdir()) and not args.overwrite)):
        raise FileExistsError(f"Output path is not an empty directory: {output}")

    manifest = load_manifest(args.data)
    collection_id = check_collection_matches(args.collection, manifest)
    groups, missing = usable_groups(manifest, args.collection, args.splits)
    trained = TopKSAE.from_checkpoint(args.checkpoint)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    digest = hashlib.sha256()
    with args.checkpoint.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)

    methods = {}
    pca_provenance = None
    for name in dict.fromkeys(args.methods):
        methods[name], provenance = _build_method(
            name, trained, collection=args.collection, manifest=manifest, layer=args.layer,
            fit_splits=args.fit_splits, pca_rank=args.pca_rank, pca_max_tokens=args.pca_max_tokens,
            seed=args.seed, device=args.device,
        )
        if name == "pca":
            pca_provenance = provenance

    rows, recolor_vectors = [], []
    for group in groups:
        group_rows, group_vectors = analyze_group(group, args.collection, args.layer, methods)
        rows.extend(group_rows)
        recolor_vectors.extend(group_vectors)

    config = {
        "args": {key: str(value) for key, value in vars(args).items()},
        "checkpoint_sha256": digest.hexdigest(),
        "checkpoint_config": trained.config(),
        "dataset_id": manifest["dataset_id"],
        "collection_dataset_id": collection_id,
        "group_ids": [group["group_id"] for group in groups],
        "missing_group_ids": missing,
        "pca_fit_provenance": pca_provenance,
        "git_commit": _git_output("rev-parse", "HEAD"),
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "torch": str(torch.__version__)},
        "created": datetime.now().astimezone().isoformat(),
        "seed": args.seed,
    }
    if "extra" in checkpoint:
        config["checkpoint_extra"] = checkpoint["extra"]
    summary = summarize(rows, n_boot=args.bootstrap, seed=args.seed)
    result = {
        "config": config, "summary": summary,
        "cross_group": cross_group_consistency(recolor_vectors),
        "token_level_identity_max_abs_error": _identity_error(rows),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "geometry.json").write_text(
        json.dumps(_finite_or_none(result), indent=2, allow_nan=False), encoding="utf-8",
    )
    with (output / "rows.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=ROW_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    medians = {tuple(row[field] for field in SUMMARY_FIELDS): row["median"] for row in summary}
    for name in methods:
        captured = medians.get((name, "target_recolor", "object", "", "frac_captured"), np.nan)
        cosine = medians.get((name, "target_recolor", "object", "", "cos_recon"), np.nan)
        reuse_h = medians.get((name, "", "", "h", "reuse_cosine"), np.nan)
        reuse_recon = medians.get((name, "", "", "h_hat", "reuse_cosine"), np.nan)
        print(f"{name}  target_recolor/object frac_captured={captured:.4f} cos_recon={cosine:.4f}"
              f"  reuse_cosine h={reuse_h:.4f} h_hat={reuse_recon:.4f}")


if __name__ == "__main__":
    main()
