"""Capture Stroop SAE codes, prepare dev edit bases, and measure conflict readouts."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import zlib

import numpy as np
from PIL import Image

from experiments.stroop import dataset
from experiments.stroop.capture import HookedStates, coverage_weights, site_positions
from experiments.stroop.dataset import COLOR_WORDS, QUESTIONS, load_dataset
from experiments.stroop.geometry import PAIRS, TEST_SPLITS
from experiments.visual_binding.common import (
    atomic_json, atomic_npz, complete_shard, digest, file_hash, finish_shard, initialize_run,
    read_json,
)

SITE_LAYERS = {"a": (6, 12), "c": (21, 24)}
SAE_NAMES = {(site, layer): f"{site}{layer}" for site, layers in SITE_LAYERS.items()
             for layer in layers}
SEEDS = (0, 1, 2)
KMAX = 64
TOP_K = (1, 4, 16, 64)
N_RANDOM = 3
BASIS_SEED = 20261202
BOOT_SEED = 20261202
DATASET_SEED = 20261202
N_PERM = 1000
CAPTURE_SPLITS = ("dev", "test_iid", "test_font")
COHORTS = ("incongruent", "congruent")


def _sites():
    """Yield the site key, SAE name, raw-state key, and code-key prefix."""
    for (site, layer), name in SAE_NAMES.items():
        if site == "a":
            yield name, name, f"a_h_L{layer}", f"a_z_L{layer}"
        else:
            for t in range(len(QUESTIONS["ink"])):
                yield f"{name}_t{t}", name, f"c_h_t{t}_L{layer}", f"c_z_t{t}_L{layer}"


def _checkpoint(root, name, seed):
    return Path(root) / f"{name}_s{seed}" / "sae.pt"


def load_saes(sae_root, device):
    from experiments.sae_analysis.sae import TopKSAE

    paths = {(name, seed): _checkpoint(sae_root, name, seed)
             for name in SAE_NAMES.values() for seed in SEEDS}
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    return {key: TopKSAE.from_checkpoint(path, map_location=device).float().eval()
            for key, path in paths.items()}


def _sae_spec(root, saes):
    return {"root": str(root), "checkpoints": {
        f"{name}_s{seed}": {"sha256": file_hash(_checkpoint(root, name, seed)),
                            "config": sae.config()}
        for (name, seed), sae in saes.items()}}


def capture_group(data, group, size, backend, states_fn, saes, device, keep_tokens):
    import torch

    data = Path(data)
    with Image.open(data / group["mask"]) as mask:
        weights = coverage_weights(mask, size)
    total = weights.sum()
    if len(weights) != 256 or total <= 0:
        raise ValueError("Capture requires a 256-token grid with positive glyph coverage.")
    variants = {v["variant"]: v["image"] for v in group["variants"]}
    rows = defaultdict(list)
    positions = {}
    layers = sorted(layer for _, layer in SAE_NAMES)
    image_id = backend.model.config.image_token_id
    with torch.inference_mode():
        # Pool encoded image tokens on device before transferring the vector.
        coverage = torch.as_tensor(weights, device=device)
        for ink in COLOR_WORDS:
            first = {}
            with Image.open(data / variants[ink]) as source, source.convert("RGB") as image:
                for t, prompt in enumerate(QUESTIONS["ink"]):
                    label = f"ink_t{t}"
                    ids, hidden = states_fn(backend, image, prompt, layers)
                    if any(not np.isfinite(h).all() for h in hidden.values()):
                        raise ValueError(f"Non-finite activation in {group['group_id']} {ink} {label}.")
                    pos = site_positions(ids, image_id, None, n_image_tokens=256)
                    if positions.setdefault(label, pos) != pos:
                        raise ValueError(f"Token positions changed across inks for {label}.")
                    for layer in SITE_LAYERS["a"]:
                        h = hidden[layer][pos["image"]]
                        if t:
                            if not np.array_equal(h, first[layer]):
                                raise ValueError(f"Image-token states depend on the prompt at layer {layer}.")
                            continue
                        first[layer] = h
                        h = np.asarray(h, dtype=np.float32)
                        rows[f"a_h_L{layer}"].append(weights @ h / total)
                        if keep_tokens:
                            rows[f"a_tok_L{layer}"].append(h.astype(np.float16))
                        states = torch.as_tensor(h, device=device)
                        for s in SEEDS:
                            z = saes[SAE_NAMES["a", layer], s].encode_raw(states)
                            pool = (coverage @ z) / float(total)
                            rows[f"a_z_L{layer}_s{s}"].append(pool.cpu().numpy())
                    for layer in SITE_LAYERS["c"]:
                        x = hidden[layer][pos["c"]].astype(np.float32)
                        rows[f"c_h_t{t}_L{layer}"].append(x)
                        states = torch.as_tensor(x[None], device=device)
                        for s in SEEDS:
                            z = saes[SAE_NAMES["c", layer], s].encode_raw(states)
                            rows[f"c_z_t{t}_L{layer}_s{s}"].append(z[0].cpu().numpy())

    arrays = {key: np.stack(values) for key, values in rows.items()}
    if any(not np.isfinite(values).all() for values in arrays.values()):
        raise ValueError(f"Non-finite saved arrays in {group['group_id']}.")
    meta = {k: group[k] for k in ("group_id", "split", "word", "word_type", "font")}
    meta.update(positions=positions, coverage_sum=float(total), n_glyph=int((weights > 0).sum()),
                keep_tokens=keep_tokens, inks=list(COLOR_WORDS))
    return arrays, meta


def _dev_neutral(meta):
    return meta["split"] == "dev" and meta["word_type"] == "neutral"


def capture_dataset(data, output, backend, states_fn, saes, sae_spec, model_spec, device,
                    max_groups=None):
    output = Path(output)
    manifest = load_dataset(data)
    groups = [g for g in manifest["groups"] if g["split"] in CAPTURE_SPLITS]
    if not groups:
        raise ValueError("No manifest groups in the capture splits.")
    source = {p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    config = {"dataset_id": manifest["dataset_id"], "splits": CAPTURE_SPLITS, "layers": SITE_LAYERS,
              "seeds": SEEDS, "sae_spec": sae_spec, "model_spec": model_spec, "inks": COLOR_WORDS,
              "prompts": QUESTIONS["ink"], "stroop_source_sha256": digest(source),
              "dev_neutral_group_ids": [g["group_id"] for g in groups if _dev_neutral(g)],
              "group_ids": [g["group_id"] for g in groups]}
    run_id = initialize_run(output, config)
    done = 0
    for group in groups:
        if max_groups is not None and done >= max_groups:
            break
        folder = output / "groups" / group["group_id"]
        if complete_shard(folder, run_id):
            continue
        arrays, meta = capture_group(data, group, manifest["config"]["size"], backend, states_fn,
                                     saes, device, _dev_neutral(group))
        atomic_npz(folder / "codes.npz", **arrays)
        atomic_json(folder / "meta.json", meta)
        finish_shard(folder, run_id, ["codes.npz", "meta.json"])
        done += 1
        if done % 10 == 0:
            print(f"{done} new groups captured", flush=True)
    return run_id


def _load_records(output, *, neutral_only=False, include_tokens=True):
    output = Path(output)
    run_id = read_json(output / "run.json")["run_id"]
    records = []
    for folder in sorted((output / "groups").glob("*")):
        if not folder.is_dir() or not complete_shard(folder, run_id):
            continue
        meta = read_json(folder / "meta.json")
        if neutral_only and not _dev_neutral(meta):
            continue
        with np.load(folder / "codes.npz", allow_pickle=False) as archive:
            arrays = {k: archive[k].astype(np.float32, copy=False) for k in archive.files
                      if include_tokens or not k.startswith("a_tok_")}
        records.append({"meta": meta, "arrays": arrays})
    return records


def load_codes(output):
    """Load verified, completed group shards in float32."""
    return _load_records(output)


# Reversing an edit preserves its squared latent scores and its right singular subspaces.
FORWARD_PAIRS = [(i, j) for i, j in PAIRS if i < j]


def _ranking_scores(records, token_key, code_key, sae, device):
    import torch

    scores = torch.zeros(len(FORWARD_PAIRS), sae.width, dtype=torch.float64, device=device)
    with torch.inference_mode():
        for group in records:
            arrays = group["arrays"]
            if token_key:
                h = torch.as_tensor(arrays[token_key], device=device)
                z = sae.encode_raw(h.reshape(-1, h.shape[-1])).reshape(*h.shape[:-1], sae.width)
            else:
                z = torch.as_tensor(arrays[code_key][:, None, :], device=device)
            z = z.double()
            for index, (i, j) in enumerate(FORWARD_PAIRS):
                diff = (z[j] - z[i]) * sae.scale
                scores[index] += diff.square().sum(dim=0)
    return (scores / len(records)).cpu().numpy()


def _fractions(energy):
    total = energy.sum()
    return [float(energy[:k].sum() / total) if total else None for k in TOP_K]


def _energy_summary(by_pair):
    fractions = [by_pair[tuple(sorted(pair))] for pair in PAIRS]
    means = []
    for column in zip(*fractions):
        defined = [v for v in column if v is not None]
        means.append(float(np.mean(defined)) if defined else None)
    return {"by_pair": fractions, "mean_over_pairs": means}


def _pca(rows, device):
    if str(device) == "cpu":
        _, singular, vt = np.linalg.svd(rows, full_matrices=False)
    else:
        import torch

        # Use the QR-based driver for float64 accuracy on ill-conditioned edit matrices.
        _, singular, vt = torch.linalg.svd(torch.from_numpy(rows).to(device),
                                           full_matrices=False, driver="gesvd")
        singular, vt = singular.cpu().numpy(), vt[:KMAX].cpu().numpy()
    rank = int(np.count_nonzero(singular > 1e-6 * singular[0]))
    basis = np.zeros((rows.shape[-1], KMAX), dtype=np.float32)
    retained = min(rank, KMAX)
    basis[:, :retained] = vt[:retained].T
    return basis, rank, _fractions(singular ** 2)


def prepare(codes_dir, sae_root, output, device="cpu"):
    run = read_json(Path(codes_dir) / "run.json")
    config = run["spec"]["config"]
    records = _load_records(codes_dir, neutral_only=True)
    expected = config["dev_neutral_group_ids"]
    observed = [r["meta"]["group_id"] for r in records]
    if len(set(expected)) != 48 or len(expected) != 48 or sorted(observed) != sorted(expected):
        raise ValueError("Prepare requires all 48 manifest dev-neutral groups to be complete.")
    saes = load_saes(sae_root, device)
    checkpoints = _sae_spec(sae_root, saes)["checkpoints"]
    if checkpoints != config["sae_spec"]["checkpoints"]:
        raise ValueError("SAE checkpoints differ from the capture run.")
    summary = {"codes_run_id": run["run_id"], "dataset_id": config["dataset_id"],
               "sae_sha256": {name: spec["sha256"] for name, spec in checkpoints.items()},
               "n_dev_neutral": len(records), "kmax": KMAX, "top_k": TOP_K, "seeds": SEEDS,
               "basis_seed": BASIS_SEED, "n_random": N_RANDOM, "inks": COLOR_WORDS,
               "pairs": PAIRS, "energy_fractions": {}}
    result = {}
    for site, name, raw, codes in _sites():
        token_key = raw.replace("a_h_", "a_tok_") if site.startswith("a") else None
        states = [g["arrays"][token_key or raw] for g in records]
        d = states[0].shape[-1]
        if min(d, *(saes[name, s].width for s in SEEDS)) < KMAX:
            raise ValueError(f"Preparing {KMAX} basis columns and latents requires d and width >= {KMAX}.")
        energy = summary["energy_fractions"][site] = {"sae": {}}
        for s in SEEDS:
            scores = _ranking_scores(records, token_key, f"{codes}_s{s}", saes[name, s], device)
            indices = np.argsort(-scores, axis=1, kind="stable")
            ordered = np.take_along_axis(scores, indices, axis=1)
            rows = [FORWARD_PAIRS.index(tuple(sorted(p))) for p in PAIRS]
            result[f"rank_{site}_s{s}"] = indices[rows, :KMAX].astype(np.int32)
            result[f"rankscore_{site}_s{s}"] = ordered[rows, :KMAX].astype(np.float32)
            energy["sae"][str(s)] = _energy_summary(dict(zip(FORWARD_PAIRS, map(_fractions, ordered))))

        bases = np.empty((len(PAIRS), d, KMAX), dtype=np.float32)
        ranks = np.empty(len(PAIRS), dtype=np.int32)
        pca_fractions = {}
        for i, j in FORWARD_PAIRS:
            edits = np.stack([np.subtract(h[j], h[i], dtype=np.float64) for h in states])
            basis, rank, pca_fractions[i, j] = _pca(edits.reshape(-1, d), device)
            for pair in ((i, j), (j, i)):
                index = PAIRS.index(pair)
                bases[index], ranks[index] = basis, rank
        result[f"pca_{site}"], result[f"pcarank_{site}"] = bases, ranks
        energy["pca"] = _energy_summary(pca_fractions)
        draws = []
        for draw in range(N_RANDOM):
            rng = np.random.default_rng([BASIS_SEED, zlib.crc32(site.encode()), draw])
            q, _ = np.linalg.qr(rng.standard_normal((d, KMAX)))
            draws.append(q.astype(np.float32))
        result[f"random_{site}"] = np.stack(draws)
    atomic_npz(Path(output) / "prepared.npz", **result)
    atomic_json(Path(output) / "prepared.json", summary)
    return summary


def _ratio(numerator, denominator):
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan, dtype=np.float64),
                     where=denominator > 0)


def ink_selectivity(A, groups):
    """Return each latent's within-group ink eta squared and preferred ink index."""
    a = np.asarray(A, dtype=np.float64)
    if len(groups) != len(a) or not len(a):
        raise ValueError("Ink selectivity requires aligned dev-neutral groups.")
    centered = a - a.mean(axis=1, keepdims=True)
    ss_ink = len(a) * np.square(centered.mean(axis=0)).sum(axis=0)
    return _ratio(ss_ink, np.square(centered).sum(axis=(0, 1))), a.mean(axis=0).argmax(axis=0)


def word_selectivity(A, words):
    """Return word eta squared after subtracting each ink's group mean."""
    a = np.asarray(A, dtype=np.float64)
    words = np.asarray(words)
    centered = a - a.mean(axis=0, keepdims=True)
    ss_word = np.zeros(a.shape[-1])
    for word in np.unique(words):
        cell = centered[words == word]
        ss_word += len(cell) * a.shape[1] * np.square(cell.mean(axis=(0, 1)))
    return _ratio(ss_word, np.square(centered).sum(axis=(0, 1)))


def _number(value):
    return float(value) if np.isfinite(value) else None


def _distribution(eta, live):
    defined = eta[live & np.isfinite(eta)]
    quantiles = (0.5, 0.9, 0.99)
    return {"n_live": int(live.sum()), "n_defined": len(defined),
            "count_ge_0.5": int((defined >= 0.5).sum()),
            "quantiles": {str(q): float(np.quantile(defined, q)) if len(defined) else None
                          for q in quantiles}}


def _interaction_eta(cells):
    """Measure interaction eta over the word and ink axes of cell means."""
    centered = cells - cells.mean(axis=(-3, -2), keepdims=True)
    interaction = (centered - centered.mean(axis=-3, keepdims=True)
                   - centered.mean(axis=-2, keepdims=True))
    return _ratio(np.square(interaction).sum(axis=(-3, -2)),
                  np.square(centered).sum(axis=(-3, -2)))


def _absorption(color, words, neutral):
    eligible = np.flatnonzero((color != 0).mean(axis=(0, 1)) >= 0.01)
    n_eligible = len(eligible)
    membership = np.asarray(words) == np.asarray(COLOR_WORDS)[:, None]
    weights = membership / membership.sum(axis=1, keepdims=True)
    values = color[:, :, eligible].reshape(len(color), color.shape[1] * n_eligible)
    cell_shape = (len(COLOR_WORDS), color.shape[1], n_eligible)
    cells = (weights @ values).reshape(cell_shape)
    eta = _interaction_eta(cells)

    rng = np.random.default_rng(BOOT_SEED + 1)
    null = np.empty((N_PERM, n_eligible))
    if n_eligible:
        # Stack word-mean weights for several permutations in one matrix product.
        for start in range(0, N_PERM, 32):
            stop = min(start + 32, N_PERM)
            permutations = np.stack([rng.permutation(len(color)) for _ in range(start, stop)])
            batch = weights[:, permutations].transpose(1, 0, 2)
            means = batch.reshape(-1, len(color)) @ values
            null[start:stop] = _interaction_eta(means.reshape(-1, *cell_shape))

    # Treat roundoff in mathematically equal statistics as ties.
    exceedances = ((null >= eta) | np.isclose(null, eta, rtol=0, atol=1e-12)).sum(axis=0)
    pvalues = np.where(np.isfinite(eta), (1 + exceedances) / (1 + N_PERM), 1.0)
    order = np.argsort(pvalues, kind="stable")
    passed = np.flatnonzero(pvalues[order] * n_eligible <= 0.05 * np.arange(1, n_eligible + 1))
    flagged = order[:passed[-1] + 1] if len(passed) else order[:0]
    neutral_ink = neutral.mean(axis=0)
    details = []
    for m in flagged[np.argsort(-eta[flagged], kind="stable")]:
        w, c = np.unravel_index(cells[:, :, m].argmax(), cells.shape[:2])
        latent = eligible[m]
        details.append({"latent": int(latent), "eta_int": float(eta[m]), "word": COLOR_WORDS[w],
                        "p_value": float(pvalues[m]),
                        "ink": COLOR_WORDS[c], "congruent": bool(w == c),
                        "peak_activation": float(cells[w, c, m]),
                        "neutral_same_ink": float(neutral_ink[c, latent])})
    observed_defined = eta[np.isfinite(eta)]
    null_defined = null[np.isfinite(null)]
    return {"n_eligible": n_eligible, "count_uncalibrated": int((eta >= 0.5).sum()),
            "observed_eta_median": float(np.median(observed_defined)) if observed_defined.size else None,
            "null_eta_median": float(np.median(null_defined)) if null_defined.size else None,
            "count": len(details), "congruent_peak_fraction": (
        sum(row["congruent"] for row in details) / len(details) if details else None),
        "flagged": details, "top10": details[:10]}


def _bootstrap_weights(count, n_boot, rng):
    """Group multiplicities for the full sample (row zero) and bootstrap draws."""
    if not count:
        raise ValueError("Conflict readout needs both neutral and color groups in each test split.")
    indices = rng.integers(count, size=(n_boot, count))
    weights = np.zeros((n_boot + 1, count), dtype=np.float64)
    weights[0] = 1
    np.add.at(weights, (np.arange(1, n_boot + 1)[:, None], indices), 1)
    return weights


def _interval(values):
    samples = values[1:][np.isfinite(values[1:])]
    return {"estimate": _number(values[0]), "n_valid_boot": len(samples),
            "ci95": np.percentile(samples, [2.5, 97.5]).tolist() if len(samples) else None}


def _ink_contrast(values, c):
    return values[:, c] - values[:, np.arange(len(COLOR_WORDS)) != c].mean(axis=1)


def _conflict(z, projections, selected, preferred, neutral, color, words, weights, *,
              level=False, cohorts=COHORTS):
    """Use paired group draws and ink contrasts so shared shifts cancel on both sides."""
    wn, wc = weights
    n_draws = len(wn)
    sae_sums = np.zeros((len(COHORTS), n_draws))
    raw_sums = np.zeros_like(sae_sums)
    used = np.zeros(n_draws)
    skipped = {}
    for c, ink in enumerate(COLOR_WORDS):
        indices = np.flatnonzero(selected & (preferred == c))
        # The last channel is the raw projection for this particular preferred ink.
        raw = projections[:, :, c]
        values = np.concatenate((z[np.ix_(neutral, range(len(COLOR_WORDS)), indices)],
                                 raw[neutral, :, None]), axis=-1)
        # This test-neutral positivity filter uses the same contrast as the primary readout.
        effects = wn @ _ink_contrast(values, c) / wn.shape[1]
        base = wn @ values[:, c] / wn.shape[1] if level else effects
        positive = effects[:, :-1] > 0
        used += positive.sum(axis=1)
        skipped[ink] = {"sae": int((~positive[0]).sum()), "raw": bool(not effects[0, -1] > 0)}
        values = np.concatenate((z[np.ix_(color, range(len(COLOR_WORDS)), indices)],
                                 raw[color, :, None]), axis=-1)
        color_values = values[:, c] if level else _ink_contrast(values, c)
        congruent = words[color] == ink
        for cohort_index, mask in enumerate((~congruent, congruent)):
            if COHORTS[cohort_index] not in cohorts:
                continue
            counts = wc[:, mask].sum(axis=1, keepdims=True)
            mean = _ratio(wc[:, mask] @ color_values[mask], counts)
            att = _ratio(mean - base, effects)
            # Missing cohorts propagate when a selected latent needs that ink.
            sae_sums[cohort_index] += np.where(positive, att[:, :-1], 0).sum(axis=1)
            raw_sums[cohort_index] += att[:, -1]

    result = {"n_neutral": int(neutral.sum()), "n_color": int(color.sum()),
              "n_sae_used": int(used[0]), "skipped_nonpositive_by_ink": skipped}
    for index, cohort in enumerate(COHORTS):
        if cohort not in cohorts:
            continue
        sae = _ratio(sae_sums[index], used)
        raw = raw_sums[index] / len(COLOR_WORDS)
        difference = _interval(sae - raw)
        ci = difference["ci95"]
        # Identical contrasts can differ by roundoff after projection and normalization.
        zero_tol = 0 if level else 16 * np.finfo(np.float64).eps
        result[cohort] = {"att_sae": _interval(sae), "att_raw": _interval(raw),
                          "difference": difference, "change_in_z": bool(
                              difference["estimate"] is not None and ci
                              and (ci[0] > zero_tol or ci[1] < -zero_tol))}
    return result


def _stack(records, key):
    return np.stack([r["arrays"][key] for r in records]).astype(np.float64)


def _glyph_sizes(records, splits, seed, data=None, manifest=None):
    if data is None:
        directory = dataset.font_dir()
    else:
        manifest_groups = {g["group_id"]: g for g in manifest["groups"]}
    tolerance = 1e-2 if data is None else 1e-6
    sizes = np.full(len(records), np.nan)
    coverage = np.full_like(sizes, np.nan)
    groups = {}
    for split in TEST_SPLITS:
        if data is None:
            candidates = {g["group_id"]: g for g in dataset.plan_groups(split, seed, 448, directory)}
            source = f"dataset plan with seed {seed}"
        else:
            candidates = manifest_groups
            source = "dataset manifest"
        for index in np.flatnonzero(splits == split):
            meta = records[index]["meta"]
            group_id = meta["group_id"]
            group = candidates.get(group_id)
            if (group is None or group.get("split", split) != split
                    or any(group.get(key) != meta[key] for key in ("word", "word_type", "font")
                           if key in meta)):
                raise ValueError(f"Cannot match test group {group_id} in split {split} to the {source}.")
            size = group["font_size"]
            if data is not None:
                with Image.open(Path(data) / group["mask"]) as mask:
                    measured = float(coverage_weights(mask, 448).sum())
            else:
                with dataset.glyph_mask(group["text"], directory / group["font"], size,
                                        group["text_origin"], 448) as mask:
                    measured = float(coverage_weights(mask, 448).sum())
            captured = meta.get("coverage_sum")
            if captured is None or not np.isclose(measured, captured, rtol=tolerance, atol=1e-6):
                raise ValueError(f"Glyph coverage mismatch for test group {group_id} using the {source}: "
                                 f"captured {captured}, measured {measured}.")
            coverage[index] = measured
            sizes[index] = size
            groups[group_id] = {"font_size": size, "coverage": float(coverage[index])}
    return sizes, coverage, groups


def _glyph_stats(sizes, coverage, mask):
    stats = {"n_groups": int(mask.sum())}
    for key, values in (("font_size", sizes[mask]), ("coverage", coverage[mask])):
        stats[key] = {
            "mean": float(values.mean()) if len(values) else None,
            "range": [float(values.min()), float(values.max())] if len(values) else None,
        }
    return stats


def _size_matched_groups(sizes, neutral, color, words):
    lo, hi = sizes[neutral].min(), sizes[neutral].max()
    retained = color & (sizes >= lo) & (sizes <= hi)
    counts = {
        "incongruent": {ink: int((retained & (words != ink)).sum()) for ink in COLOR_WORDS},
        "congruent": {ink: int((retained & (words == ink)).sum()) for ink in COLOR_WORDS},
    }
    return retained, counts


def readout(codes_dir, output, n_boot=1000, seed=DATASET_SEED, data=None):
    if n_boot < 1:
        raise ValueError("n_boot must be positive.")
    records = _load_records(codes_dir, include_tokens=False)
    run = read_json(Path(codes_dir) / "run.json")
    config = run["spec"]["config"]
    manifest = None
    if data is not None:
        manifest = load_dataset(data, verify_images=False)
        if manifest["dataset_id"] != config.get("dataset_id"):
            raise ValueError(f"Dataset ID mismatch: codes run has {config.get('dataset_id')}, "
                             f"provided dataset has {manifest['dataset_id']}.")
    expected = config["group_ids"]
    observed = [r["meta"]["group_id"] for r in records]
    if sorted(observed) != sorted(expected):
        missing = sorted(set(expected) - set(observed))
        raise ValueError(f"Readout requires every captured group exactly once; {len(missing)} "
                         f"missing (first: {missing[:5]}), {len(observed)} records for "
                         f"{len(expected)} groups.")
    words = np.asarray([r["meta"]["word"] for r in records])
    splits = np.asarray([r["meta"]["split"] for r in records])
    types = np.asarray([r["meta"]["word_type"] for r in records])
    neutral = (splits == "dev") & (types == "neutral")
    color = (splits == "dev") & (types == "color")
    if not neutral.any() or set(words[color]) != set(COLOR_WORDS):
        raise ValueError("Readout requires dev-neutral groups and every dev color word.")
    dev = neutral | color
    rng = np.random.default_rng(BOOT_SEED)
    tests = {}
    for split in TEST_SPLITS:
        tn = (splits == split) & (types == "neutral")
        tc = (splits == split) & (types == "color")
        tests[split] = (tn, tc, words, (_bootstrap_weights(tn.sum(), n_boot, rng),
                                       _bootstrap_weights(tc.sum(), n_boot, rng)))
    dataset_seed = config.get("dataset_seed", config.get("seed", seed))
    sizes, coverage, groups = _glyph_sizes(records, splits, dataset_seed, data=data, manifest=manifest)
    glyph_size = {}
    matched = {}
    for split, (tn, tc, _, _) in tests.items():
        glyph_size[split] = {
            "neutral": _glyph_stats(sizes, coverage, tn),
            "incongruent": {ink: _glyph_stats(sizes, coverage, tc & (words != ink))
                            for ink in COLOR_WORDS},
            "congruent": {ink: _glyph_stats(sizes, coverage, tc & (words == ink))
                          for ink in COLOR_WORDS},
        }
        retained, counts = _size_matched_groups(sizes, tn, tc, words)
        matched[split] = (retained, counts, _bootstrap_weights(retained.sum(), n_boot, rng)
                          if any(min(count.values()) >= 6 for count in counts.values()) else None)
    summary = {"codes_run_id": run["run_id"], "conflict_metric": "within_group_contrast",
               "boot_seed": BOOT_SEED, "n_boot": n_boot, "inks": COLOR_WORDS,
               "dataset_seed": dataset_seed, "glyph_source": "dataset_masks" if data is not None else "reconstructed",
               "glyph_size": glyph_size, "glyph_groups": groups,
               "absorption_n_perm": N_PERM, "absorption_perm_seed": BOOT_SEED + 1,
               "n_dev_neutral": int(neutral.sum()), "n_dev_color": int(color.sum()), "sites": {}}
    for site, _, raw_key, code_key in _sites():
        h = _stack(records, raw_key)
        ink_means = h[neutral].mean(axis=0)
        centered = (ink_means - ink_means.mean(axis=0)).T
        directions = _ratio(centered, np.linalg.norm(centered, axis=0))
        projections = h @ directions
        seeds = summary["sites"][site] = {}
        for sae_seed in SEEDS:
            z = _stack(records, f"{code_key}_s{sae_seed}")
            zn = z[neutral]
            eta_i, preferred = ink_selectivity(zn, words[neutral])
            eta_w = word_selectivity(z[dev], words[dev])
            frequency = (zn != 0).mean(axis=(0, 1))
            selected = (frequency >= 0.01) & (eta_i >= 0.5)
            absorption = _absorption(z[color], words[color], zn)
            uncalibrated = absorption.pop("count_uncalibrated")
            size_matched = {}
            for split, (retained, counts, wc) in matched.items():
                tn, _, _, (wn, _) = tests[split]
                cohorts = tuple(cohort for cohort in COHORTS if min(counts[cohort].values()) >= 6)
                result = (_conflict(z, projections, selected, preferred, tn, retained, words,
                                    (wn, wc), cohorts=cohorts) if cohorts else
                          {"n_neutral": int(tn.sum()), "n_color": int(retained.sum())})
                reasons = {}
                for cohort in COHORTS:
                    if cohort not in cohorts:
                        result[cohort] = None
                        reasons[cohort] = "Fewer than 6 retained groups for at least one ink."
                result.update(retained_counts=counts, reasons=reasons)
                size_matched[split] = result
            seeds[str(sae_seed)] = {
                "ink_selective_counts": {ink: int((selected & (preferred == c)).sum())
                                         for c, ink in enumerate(COLOR_WORDS)},
                "eta_ink": _distribution(eta_i, frequency > 0),
                "eta_word": _distribution(eta_w, (z[dev] != 0).any(axis=(0, 1))),
                "latents": {"eta_ink": list(map(_number, eta_i)), "preferred_ink": preferred.tolist(),
                            "eta_word": list(map(_number, eta_w)), "ink_selective": selected.tolist()},
                "conflict": {split: _conflict(z, projections, selected, preferred, *args)
                             for split, args in tests.items()},
                "conflict_size_matched": size_matched,
                "conflict_level": {split: _conflict(z, projections, selected, preferred, *args,
                                                    level=True) for split, args in tests.items()},
                "absorption": absorption,
                "absorption_uncalibrated": {"count": uncalibrated},
            }
    output = Path(output)
    atomic_json(output / "readout.json", summary)
    (output / "readout.md").write_text(_markdown(summary), encoding="utf-8", newline="\n")
    return summary


def _fmt(value):
    return "NA" if value is None else f"{value:.3f}"


def _markdown(summary):
    selectivity = ["## Dev selectivity", "", "Ink counts follow " + ", ".join(COLOR_WORDS) + ".",
                   "", "| Site | Seed | Selected by ink | Ink eta >= 0.5 | Word eta >= 0.5 |",
                   "| --- | ---: | --- | ---: | ---: |"]
    conflict_columns = ["| Site | Seed | Split | Cohort | SAE | Raw | SAE minus raw | Flag |",
                        "| --- | ---: | --- | --- | --- | --- | --- | --- |"]
    conflict = ["## Test conflict readout", "",
                "Relative changes in within-group ink contrast from neutral, with paired "
                "group-bootstrap 95% intervals.", "", *conflict_columns]
    size = ["## Test glyph size", "",
            "| Split | Cohort | Ink | Groups | Font size mean [range] | Coverage mean [range] |",
            "| --- | --- | --- | ---: | --- | --- |"]
    for split, cohorts in summary["glyph_size"].items():
        for cohort, stats in cohorts.items():
            by_ink = {"All": stats} if cohort == "neutral" else stats
            for ink, row in by_ink.items():
                measurements = []
                for key in ("font_size", "coverage"):
                    lo, hi = row[key]["range"] or [None, None]
                    measurements.append(f"{_fmt(row[key]['mean'])} [{_fmt(lo)}, {_fmt(hi)}]")
                size.append(f"| {split} | {cohort} | {ink} | {row['n_groups']} | "
                            + " | ".join(measurements) + " |")
    matched = ["## Size-matched conflict readout", "",
               "Color groups within the neutral font-size range. Retained counts follow "
               + ", ".join(COLOR_WORDS) + ".", "",
               conflict_columns[0] + " Retained by ink | Reason |",
               conflict_columns[1] + " --- | --- |"]
    level = ["## Level-based conflict readout", "",
             "Level metric, not comparable between SAE and raw; kept for reference.", "",
             *conflict_columns]
    absorption = ["## Dev absorption", "",
                  "| Site | Seed | Eligible | Flagged at FDR 0.05 | Observed median eta | "
                  "Null median eta | Congruent peak fraction | Highest interaction latent |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
    for site, seeds in summary["sites"].items():
        for seed, row in seeds.items():
            counts = ", ".join(str(row["ink_selective_counts"][ink]) for ink in COLOR_WORDS)
            prefix = f"| {site} | {seed} |"
            selectivity.append(f"{prefix} {counts} | {row['eta_ink']['count_ge_0.5']} | "
                               f"{row['eta_word']['count_ge_0.5']} |")
            for table, key in ((conflict, "conflict"), (matched, "conflict_size_matched"),
                               (level, "conflict_level")):
                for split, cohorts in row[key].items():
                    for cohort in COHORTS:
                        cell = cohorts[cohort]
                        estimates = ["NA"] * 4
                        if cell is not None:
                            for index, metric in enumerate(("att_sae", "att_raw", "difference")):
                                value = cell[metric]
                                lo, hi = value["ci95"] or [None, None]
                                estimates[index] = f"{_fmt(value['estimate'])} [{_fmt(lo)}, {_fmt(hi)}]"
                            estimates[3] = "yes" if cell["change_in_z"] else "no"
                        if key == "conflict_size_matched":
                            estimates.append(", ".join(str(cohorts["retained_counts"][cohort][ink])
                                                       for ink in COLOR_WORDS))
                            estimates.append(cohorts["reasons"].get(cohort, ""))
                        table.append(f"{prefix} {split} | {cohort} | " + " | ".join(estimates) + " |")
            a = row["absorption"]
            peak = a["top10"][0]["latent"] if a["count"] else "NA"
            absorption.append(f"{prefix} {a['n_eligible']} | {a['count']} | "
                              f"{_fmt(a['observed_eta_median'])} | {_fmt(a['null_eta_median'])} | "
                              f"{_fmt(a['congruent_peak_fraction'])} | {peak} |")
    return "\n".join(["# Stroop SAE readout", "", f"Capture run `{summary['codes_run_id']}`. "
                      f"{summary['n_boot']} bootstrap draws with seed {BOOT_SEED}.", "",
                      *selectivity, "", *conflict, "", *size, "", *matched, "", *level, "",
                      *absorption, ""])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    capture = commands.add_parser("capture", help="Capture paired residual states and SAE codes")
    capture.add_argument("--data", required=True)
    capture.add_argument("--sae-root", required=True)
    capture.add_argument("--output", required=True)
    capture.add_argument("--revision", required=True, help="Immutable Hugging Face commit SHA")
    capture.add_argument("--max-groups", type=int)
    capture.add_argument("--model", default="Qwen/Qwen2-VL-7B-Instruct")
    capture.add_argument("--device", default="cuda")
    capture.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="bfloat16")
    capture.add_argument("--candidate-batch", type=int, default=8)
    capture.add_argument("--seed", type=int, default=20261115)
    prep = commands.add_parser("prepare", help="Rank latents and fit dev-neutral edit bases")
    prep.add_argument("--codes", required=True)
    prep.add_argument("--sae-root", required=True)
    prep.add_argument("--output", required=True)
    prep.add_argument("--device", default="cpu")
    read = commands.add_parser("readout", help="Measure selectivity, conflict, and absorption")
    read.add_argument("--codes", required=True)
    read.add_argument("--output", required=True)
    read.add_argument("--n-boot", type=int, default=1000)
    read.add_argument("--seed", type=int, default=DATASET_SEED, help="Fallback dataset seed")
    read.add_argument("--data", help="Dataset directory for exact saved glyph masks")
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.codes, args.sae_root, args.output, args.device)
    elif args.command == "readout":
        readout(args.codes, args.output, args.n_boot, args.seed, data=args.data)
    else:
        from experiments.visual_binding.collect import backend_from_args

        args.layers = None
        size = load_dataset(args.data, verify_images=False)["config"]["size"]
        saes = load_saes(args.sae_root, args.device)
        backend = backend_from_args(args, size)
        model_spec = {k: getattr(args, k) for k in
                      ("model", "revision", "dtype", "seed", "device", "layers", "candidate_batch")}
        model_spec["processor"] = backend.processor_spec()
        capture_dataset(args.data, args.output, backend, HookedStates(), saes,
                        _sae_spec(args.sae_root, saes), model_spec, args.device, args.max_groups)


if __name__ == "__main__":
    main()
