"""Capture Stroop SAE codes, prepare dev edit bases, and measure conflict readouts."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import zlib

import numpy as np
from PIL import Image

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


def _absorption(color, words, neutral):
    cells = np.stack([color[words == word].mean(axis=0) for word in COLOR_WORDS])
    grand = cells.mean(axis=(0, 1))
    interaction = cells - cells.mean(axis=0) - cells.mean(axis=1, keepdims=True) + grand
    eta = _ratio(np.square(interaction).sum(axis=(0, 1)),
                 np.square(cells - grand).sum(axis=(0, 1)))
    flagged = np.flatnonzero((eta >= 0.5) & ((color != 0).mean(axis=(0, 1)) >= 0.01))
    neutral_ink = neutral.mean(axis=0)
    details = []
    for m in flagged[np.argsort(-eta[flagged], kind="stable")]:
        w, c = np.unravel_index(cells[:, :, m].argmax(), cells.shape[:2])
        details.append({"latent": int(m), "eta_int": float(eta[m]), "word": COLOR_WORDS[w],
                        "ink": COLOR_WORDS[c], "congruent": bool(w == c),
                        "peak_activation": float(cells[w, c, m]),
                        "neutral_same_ink": float(neutral_ink[c, m])})
    return {"count": len(details), "congruent_peak_fraction": (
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


def _conflict(z, projections, selected, preferred, neutral, color, words, weights):
    """Use paired group draws for the SAE, raw, and difference intervals."""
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
        neutral_z = z[neutral][:, :, indices]
        values = np.concatenate((neutral_z, raw[neutral, :, None]), axis=-1)
        base = wn @ values[:, c] / wn.shape[1]
        other = values[:, np.arange(len(COLOR_WORDS)) != c].mean(axis=1)
        effects = wn @ (values[:, c] - other) / wn.shape[1]
        positive = effects[:, :-1] > 0
        used += positive.sum(axis=1)
        skipped[ink] = {"sae": int((~positive[0]).sum()), "raw": bool(not effects[0, -1] > 0)}
        color_values = np.column_stack((z[color, c][:, indices], raw[color, c]))
        congruent = words[color] == ink
        for cohort_index, mask in enumerate((~congruent, congruent)):
            counts = wc[:, mask].sum(axis=1, keepdims=True)
            mean = _ratio(wc[:, mask] @ color_values[mask], counts)
            att = _ratio(mean - base, effects)
            # Missing cohorts propagate when a selected latent needs that ink.
            sae_sums[cohort_index] += np.where(positive, att[:, :-1], 0).sum(axis=1)
            raw_sums[cohort_index] += att[:, -1]

    result = {"n_neutral": int(neutral.sum()), "n_color": int(color.sum()),
              "n_sae_used": int(used[0]), "skipped_nonpositive_by_ink": skipped}
    for index, cohort in enumerate(COHORTS):
        sae = _ratio(sae_sums[index], used)
        raw = raw_sums[index] / len(COLOR_WORDS)
        difference = _interval(sae - raw)
        ci = difference["ci95"]
        result[cohort] = {"att_sae": _interval(sae), "att_raw": _interval(raw),
                          "difference": difference, "change_in_z": bool(
                              difference["estimate"] is not None and ci and (ci[0] > 0 or ci[1] < 0))}
    return result


def _stack(records, key):
    return np.stack([r["arrays"][key] for r in records]).astype(np.float64)


def readout(codes_dir, output, n_boot=1000):
    if n_boot < 1:
        raise ValueError("n_boot must be positive.")
    records = _load_records(codes_dir, include_tokens=False)
    expected = read_json(Path(codes_dir) / "run.json")["spec"]["config"]["group_ids"]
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
    summary = {"codes_run_id": read_json(Path(codes_dir) / "run.json")["run_id"],
               "boot_seed": BOOT_SEED, "n_boot": n_boot, "inks": COLOR_WORDS,
               "n_dev_neutral": int(neutral.sum()), "n_dev_color": int(color.sum()), "sites": {}}
    for site, _, raw_key, code_key in _sites():
        h = _stack(records, raw_key)
        ink_means = h[neutral].mean(axis=0)
        centered = (ink_means - ink_means.mean(axis=0)).T
        directions = _ratio(centered, np.linalg.norm(centered, axis=0))
        projections = h @ directions
        seeds = summary["sites"][site] = {}
        for seed in SEEDS:
            z = _stack(records, f"{code_key}_s{seed}")
            zn = z[neutral]
            eta_i, preferred = ink_selectivity(zn, words[neutral])
            eta_w = word_selectivity(z[dev], words[dev])
            frequency = (zn != 0).mean(axis=(0, 1))
            selected = (frequency >= 0.01) & (eta_i >= 0.5)
            seeds[str(seed)] = {
                "ink_selective_counts": {ink: int((selected & (preferred == c)).sum())
                                         for c, ink in enumerate(COLOR_WORDS)},
                "eta_ink": _distribution(eta_i, frequency > 0),
                "eta_word": _distribution(eta_w, (z[dev] != 0).any(axis=(0, 1))),
                "latents": {"eta_ink": list(map(_number, eta_i)), "preferred_ink": preferred.tolist(),
                            "eta_word": list(map(_number, eta_w)), "ink_selective": selected.tolist()},
                "conflict": {split: _conflict(z, projections, selected, preferred, *args)
                             for split, args in tests.items()},
                "absorption": _absorption(z[color], words[color], zn),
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
    conflict = ["## Test conflict readout", "",
                "Relative activation changes from neutral, with paired group-bootstrap 95% intervals.",
                "", "| Site | Seed | Split | Cohort | SAE | Raw | SAE minus raw | Flag |",
                "| --- | ---: | --- | --- | --- | --- | --- | --- |"]
    absorption = ["## Dev absorption", "",
                  "| Site | Seed | Flagged | Congruent peak fraction | Highest interaction latent |",
                  "| --- | ---: | ---: | ---: | --- |"]
    for site, seeds in summary["sites"].items():
        for seed, row in seeds.items():
            counts = ", ".join(str(row["ink_selective_counts"][ink]) for ink in COLOR_WORDS)
            prefix = f"| {site} | {seed} |"
            selectivity.append(f"{prefix} {counts} | {row['eta_ink']['count_ge_0.5']} | "
                               f"{row['eta_word']['count_ge_0.5']} |")
            for split, cohorts in row["conflict"].items():
                for cohort in COHORTS:
                    cell = cohorts[cohort]
                    estimates = []
                    for key in ("att_sae", "att_raw", "difference"):
                        value = cell[key]
                        lo, hi = value["ci95"] or [None, None]
                        estimates.append(f"{_fmt(value['estimate'])} [{_fmt(lo)}, {_fmt(hi)}]")
                    conflict.append(f"{prefix} {split} | {cohort} | " + " | ".join(estimates)
                                    + (" | yes |" if cell["change_in_z"] else " | no |"))
            a = row["absorption"]
            peak = a["top10"][0]["latent"] if a["count"] else "NA"
            absorption.append(f"{prefix} {a['count']} | {_fmt(a['congruent_peak_fraction'])} | {peak} |")
    return "\n".join(["# Stroop SAE readout", "", f"Capture run `{summary['codes_run_id']}`. "
                      f"{summary['n_boot']} bootstrap draws with seed {BOOT_SEED}.", "",
                      *selectivity, "", *conflict, "", *absorption, ""])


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
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.codes, args.sae_root, args.output, args.device)
    elif args.command == "readout":
        readout(args.codes, args.output, args.n_boot)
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
