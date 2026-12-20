"""Compare raw, SAE-decoded and budget-limited Stroop edit writes on test pairs."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from numbers import Integral
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from experiments.sae_analysis.geometry import token_metrics
from experiments.stroop.behavior import surface_forms
from experiments.stroop.capture import coverage_weights, site_positions
from experiments.stroop.dataset import COLOR_WORDS, QUESTIONS, load_dataset
from experiments.stroop.geometry import PAIRS, PAIR_TYPES, TEST_SPLITS
from experiments.stroop.sae_codes import (
    KMAX, N_RANDOM, SEEDS, SITE_LAYERS, TOP_K, _sae_spec, load_saes,
)
from experiments.stroop.transfer import (
    CLEAN, GROUP_FIELDS, MODEL_IDENTITY_KEYS, PAIR_SEED, _estimate, _group_means,
    check_self, plan_pairs, run_conditions,
)
from experiments.visual_binding.common import (
    atomic_json, complete_shard, digest, file_hash, finish_shard, initialize_run, read_json,
)

CHUNK_TOL = 1e-3


def sae_budget_write(z_i, z_j, sae, indices):
    dz = z_j - z_i
    return (dz[:, indices] @ sae.W_dec[:, indices].T) * sae.scale


def pca_write(delta, basis):
    delta = np.asarray(delta, dtype=np.float64)
    basis = np.asarray(basis, dtype=np.float64)
    return (delta @ basis) @ basis.T


@torch.inference_mode()
def _site_edits(h_i, h_j, saes, name, prepared, key, pair_index, scopes, budget, device,
                residual_dtype, *, top_k):
    """Construct writes for one receiver. Token matrices store column vectors as rows."""
    delta = np.subtract(h_j, h_i, dtype=np.float64)
    raw_norm = float(np.linalg.norm(delta))
    writes = [("self", "self", None), ("raw", "replace", h_j)]
    receiver = torch.as_tensor(h_i, dtype=torch.float32)
    donor = torch.as_tensor(h_j, dtype=torch.float32)
    norms = {"none": 0., "self": 0.,
             "raw": (donor.to(residual_dtype).double() - receiver).norm().item()}
    requested_norms = {"none": 0., "self": 0., "raw": raw_norm}
    zero_norm = 0
    geometry = {}

    def add(label, edit, *, matched=False):
        nonlocal zero_norm
        length = float(np.linalg.norm(edit.astype(np.float64, copy=False)))
        if matched:
            if length == 0:
                zero_norm += 1
            else:
                edit = edit * (raw_norm / length)
        # run_conditions converts all writes to float32 before applying the hook.
        value = np.asarray(edit, dtype=np.float32)
        writes.append((label, "add", value))
        requested_norms[label] = float(np.linalg.norm(value.astype(np.float64)))
        written = (receiver + torch.as_tensor(value)).to(residual_dtype).double() - receiver
        norms[label] = written.norm().item()

    states_i, states_j = (torch.as_tensor(h, device=device) for h in (h_i, h_j))
    for seed in SEEDS:
        sae = saes[name, seed]
        z_i, z_j = sae.encode_raw(states_i), sae.encode_raw(states_j)
        r_i, r_j = sae.decode_raw(z_i), sae.decode_raw(z_j)
        add(f"dec_s{seed}", (r_j - r_i).cpu().numpy())
        if scopes:
            arrays = [x.cpu().numpy() for x in (z_i, z_j, r_i, r_j)]
            geometry[str(seed)] = {}
            for scope, mask in scopes.items():
                metrics = token_metrics(h_i, h_j, *arrays, mask)
                geometry[str(seed)][scope] = {
                    m: float(v) if np.isfinite(v) else None for m, v in metrics.items()}
        if budget:
            ranking = prepared[f"rank_{key}_s{seed}"][pair_index]
            for k in top_k:
                indices = torch.as_tensor(ranking[:k], device=device, dtype=torch.long)
                edit = sae_budget_write(z_i, z_j, sae, indices).cpu().numpy()
                label = f"sae_s{seed}_k{k}"
                add(label, edit)
                add(label + "_nm", edit, matched=True)
    if budget:
        rank = prepared[f"pcarank_{key}"][pair_index]
        for k in top_k:
            p = prepared[f"pca_{key}"][pair_index, :, :min(k, rank)].astype(np.float64)
            edit = pca_write(delta, p)
            add(f"pca_k{k}", edit)
            add(f"pca_k{k}_nm", edit, matched=True)
            for r in range(N_RANDOM):
                q = prepared[f"random_{key}"][r, :, :k].astype(np.float64)
                add(f"rand{r}_k{k}_nm", (delta @ q) @ q.T, matched=True)
    return writes, norms, requested_norms, zero_norm, geometry


def measure_prompt(backend, images, row, pair, layers_by_site, weights, saes, prepared,
                   device="cuda", max_batch=32, *, budget_pairs="neutral", top_k=TOP_K):
    if max_batch < 2:
        raise ValueError("max_batch must allow a clean reference and at least one write.")
    residual_dtype = getattr(backend.model, "dtype", None)
    if residual_dtype is None:
        residual_dtype = next(backend.model.parameters()).dtype
    i, j = pair
    question, template = row["question"], row["template"]
    budget = question == "ink" and (budget_pairs == "all" or row["pair_type"] == "neutral")
    inputs_i, inputs_j = [backend.prepare(im, [QUESTIONS[question][template]]) for im in images]
    ids = inputs_i["input_ids"][0].tolist()
    if ids != inputs_j["input_ids"][0].tolist():
        raise ValueError(f"Prompt token IDs changed across inks for {row['group_id']}.")
    pos = site_positions(ids, backend.model.config.image_token_id, None, n_image_tokens=len(weights))
    positions = {"a": pos["image"], "c": [pos["c"]]}
    capture = defaultdict(list)
    for site, layers in layers_by_site.items():
        for layer in layers:
            capture[layer].extend(positions[site])
    capture = {layer: sorted(set(indices)) for layer, indices in capture.items()}

    if question == "ink":
        candidates = COLOR_WORDS
        positive, negative = COLOR_WORDS[j], COLOR_WORDS[i]
    else:
        positive = row["word"]
        negative = COLOR_WORDS[j] if COLOR_WORDS[j] != positive else COLOR_WORDS[i]
        row = {**row, "word_competitor": negative}
        candidates = (positive, negative)
    sequences = backend.candidate_ids([form for word in candidates for form in surface_forms(word)])

    def merged(scores):
        return np.logaddexp(scores[:, ::2], scores[:, 1::2])

    def margins(values):
        return values[:, candidates.index(positive)] - values[:, candidates.index(negative)]

    scores_i, states_i = run_conditions(backend, inputs_i, None, [], CLEAN, sequences, capture)
    scores_j, states_j = run_conditions(backend, inputs_j, None, [], CLEAN, sequences, capture)
    merged_i, merged_j = merged(scores_i), merged(scores_j)
    m_i, m_j = float(margins(merged_i)[0]), float(margins(merged_j)[0])
    # Copy phase 1 exactly: a wrong clean ink prediction on either neutral/letters
    # image excludes the pair for this template. Its word question inherits that flag.
    excluded = row["excluded"] if question == "word" else (
        row["word_type"] in ("neutral", "letters") and
        (int(merged_i[0].argmax()) != i or int(merged_j[0].argmax()) != j))
    results = []
    for site, layers in layers_by_site.items():
        scopes = {}
        if question == "ink" and (site == "c" or template == 0):
            scopes["all"] = np.ones(len(positions[site]), dtype=bool)
            if site == "a":
                scopes.update(glyph=weights > 0, background=weights == 0)
        for layer in layers:
            name = f"{site}{layer}"
            key = f"{name}_t{template}" if site == "c" and question == "ink" else name
            indices = np.searchsorted(capture[layer], positions[site])
            writes, norms, requested_norms, zero_norm, geometry = _site_edits(
                states_i[layer][indices], states_j[layer][indices], saes, name, prepared, key,
                PAIRS.index(pair), scopes, budget, device, residual_dtype, top_k=top_k)
            deltas = {"none": 0.}
            reference = None
            clean_chunk_diff = 0.
            n_chunks = -(-len(writes) // (max_batch - 1))
            chunk_size = -(-len(writes) // n_chunks)  # balanced, equal-length calls
            for start in range(0, len(writes), chunk_size):
                chunk = writes[start:start + chunk_size]
                pads = [(f"_pad{m}", "self", None) for m in range(chunk_size - len(chunk))]
                scores, _ = run_conditions(backend, inputs_i, layer, positions[site],
                                           [*CLEAN, *chunk, *pads], sequences)
                values = margins(merged(scores))
                if reference is None:
                    reference = values[0]
                clean_chunk_diff = max(clean_chunk_diff, float(abs(values[0] - reference)))
                if clean_chunk_diff > CHUNK_TOL:
                    raise ValueError(f"Clean margin changed across chunks for {row['group_id']}, {key}: "
                                     f"{clean_chunk_diff} exceeds {CHUNK_TOL}.")
                deltas.update({entry[0]: float(value - values[0])
                               for entry, value in zip(chunk, values[1:])})
            check_self(abs(deltas["self"]), row["group_id"], site, layer)
            result = {**row, "site": site, "layer": layer, "site_key": key, "M_I": m_i, "M_J": m_j,
                      "natural": m_j - m_i, "dM": deltas, "norm": norms, "zero_norm": zero_norm,
                      "requested_norm": requested_norms, "clean_chunk_diff": clean_chunk_diff,
                      "excluded": excluded}
            if geometry:
                result["geometry"] = geometry
            results.append(result)
    return results, excluded


def _group_rows(data, group, size, backend, layers, saes, prepared, seed, device, max_batch, *,
                budget_pairs="neutral", top_k=TOP_K, questions=("ink", "word")):
    with Image.open(data / group["mask"]) as mask:
        weights = coverage_weights(mask, size)
    variants = {v["variant"]: v["image"] for v in group["variants"]}
    metadata = {key: group[key] for key in GROUP_FIELDS}
    rows = []
    for i, j, kind in plan_pairs(group, seed):
        ink_from, ink_to = COLOR_WORDS[i], COLOR_WORDS[j]
        with (Image.open(data / variants[ink_from]) as src_i, Image.open(data / variants[ink_to]) as src_j,
              src_i.convert("RGB") as image_i, src_j.convert("RGB") as image_j):
            for template in range(len(QUESTIONS["ink"])):
                row = {**metadata, "ink_from": ink_from, "ink_to": ink_to,
                       "pair_type": kind, "template": template, "question": "ink"}
                settings = ((i, j), layers, weights, saes, prepared, device, max_batch)
                images = (image_i, image_j)
                results, excluded = measure_prompt(
                    backend, images, row, *settings, budget_pairs=budget_pairs, top_k=top_k)
                rows.extend(results)
                if "word" in questions and kind != "letters":
                    word = {**row, "question": "word", "excluded": excluded}
                    results, _ = measure_prompt(
                        backend, images, word, *settings, budget_pairs=budget_pairs, top_k=top_k)
                    rows.extend(results)
    return rows


def _identity(spec):
    if any(spec.get(k) is None for k in MODEL_IDENTITY_KEYS):
        raise ValueError("Model identity fields missing for the capture check.")
    identity = json.loads(json.dumps({k: spec[k] for k in MODEL_IDENTITY_KEYS}))
    if isinstance(identity["processor"], dict):
        identity["processor"].pop("padding_side", None)
    return identity


def _load_bases(path, layers, saes):
    arrays = {}
    with np.load(path, allow_pickle=False) as archive:
        def load(key, shape, integer=False):
            if key not in archive:
                raise ValueError(f"Missing prepared array {key}.")
            a = archive[key]
            if a.shape != shape or (integer and not np.issubdtype(a.dtype, np.integer)):
                raise ValueError(f"Invalid prepared array {key}: expected shape {shape}.")
            arrays[key] = a
            return a

        for site, selected in layers.items():
            for layer in selected:
                name = f"{site}{layer}"
                if any((name, seed) not in saes for seed in SEEDS):
                    raise ValueError(f"Missing SAE for {name}.")
                d = saes[name, SEEDS[0]].d
                keys = [name] if site == "a" else [f"{name}_t{t}" for t in range(len(QUESTIONS["ink"]))]
                for key in keys:
                    load(f"pca_{key}", (len(PAIRS), d, KMAX))
                    ranks = load(f"pcarank_{key}", (len(PAIRS),), integer=True)
                    if np.any((ranks < 0) | (ranks > d)):
                        raise ValueError(f"Invalid PCA ranks for {key}.")
                    load(f"random_{key}", (N_RANDOM, d, KMAX))
                    for seed in SEEDS:
                        sae = saes[name, seed]
                        indices = load(f"rank_{key}_s{seed}", (len(PAIRS), KMAX), integer=True)
                        if (sae.d != d or np.any(indices < 0) or np.any(indices >= sae.width)
                                or np.any(np.diff(np.sort(indices, axis=1), axis=1) == 0)):
                            raise ValueError(f"Prepared latent ranking incompatible with {name}_s{seed}.")
    return arrays


def transfer_run(data, sae_root, prepared, codes, output, backend, model_spec, splits=TEST_SPLITS,
                 layers_by_site=SITE_LAYERS, seed=PAIR_SEED, max_groups=None, device="cuda",
                 max_batch=32, *, saes=None, budget_pairs="neutral", top_k=TOP_K,
                 questions=("ink", "word")):
    if budget_pairs not in ("neutral", "all"):
        raise ValueError("budget_pairs must be 'neutral' or 'all'.")
    try:
        top_k = tuple(top_k)
    except TypeError as exc:
        raise ValueError("top_k must be an iterable of integers.") from exc
    if (not top_k
            or any(not isinstance(k, Integral) or isinstance(k, bool) or not 1 <= k <= KMAX for k in top_k)
            or any(a >= b for a, b in zip(top_k, top_k[1:]))):
        raise ValueError(f"top_k must be strictly increasing integers between 1 and {KMAX}.")
    top_k = tuple(map(int, top_k))
    try:
        questions = tuple(questions)
    except TypeError as exc:
        raise ValueError("questions must be an iterable containing 'ink' and optionally 'word'.") from exc
    if ("ink" not in questions or any(q not in ("ink", "word") for q in questions)
            or len(questions) != len(set(questions))):
        raise ValueError("questions must contain 'ink' and optionally 'word', each at most once.")
    data, prepared, output = Path(data), Path(prepared), Path(output)
    manifest = load_dataset(data)
    if (not splits or len(splits) != len(set(splits)) or not set(splits) <= set(TEST_SPLITS)
            or not set(splits) <= set(manifest["config"]["splits"])):
        raise ValueError("Select available test splits exactly once.")
    if (set(layers_by_site) != {"a", "c"} or not any(layers_by_site.values())
            or any(len(ls) != len(set(ls)) or any(l < 0 for l in ls) for ls in layers_by_site.values())):
        raise ValueError("Specify nonnegative, unique layers within sites a and c.")
    if max_batch < 2:
        raise ValueError("max_batch must be at least two.")
    groups = [g for g in manifest["groups"] if g["split"] in splits]
    if not groups:
        raise ValueError("No test groups in the selected splits.")
    meta_path, archive_path = prepared / "prepared.json", prepared / "prepared.npz"
    meta = read_json(meta_path)
    run = read_json(Path(codes) / "run.json")
    if meta["codes_run_id"] != run["run_id"]:
        raise ValueError("Prepared codes run ID differs from the capture run.")
    if _identity(run["spec"]["config"]["model_spec"]) != _identity(model_spec):
        raise ValueError("The transfer model does not match the capture model.")
    if meta.get("dataset_id", manifest["dataset_id"]) != manifest["dataset_id"]:
        raise ValueError("Prepared bases belong to a different dataset.")
    if saes is None:
        saes = load_saes(sae_root, device)
    spec = _sae_spec(sae_root, saes)
    if meta["sae_sha256"] != {key: v["sha256"] for key, v in spec["checkpoints"].items()}:
        raise ValueError("Prepared SAE hashes differ from the current checkpoints.")
    arrays = _load_bases(archive_path, layers_by_site, saes)
    source = {p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    config = {"splits": splits, "group_ids": [g["group_id"] for g in groups],
              "layers_by_site": layers_by_site, "pair_seed": seed, "top_k": top_k, "n_random": N_RANDOM,
              "budget_pairs": budget_pairs, "questions": questions,
              "max_batch": max_batch, "dataset_id": manifest["dataset_id"], "sae_spec": spec,
              "prepared_sha256": {p.name: file_hash(p) for p in (meta_path, archive_path)},
              "codes_run_id": run["run_id"], "model_spec": model_spec, "stroop_source_sha256": digest(source)}
    run_id = initialize_run(output, config)
    done = 0
    for group in groups:
        if max_groups is not None and done >= max_groups:
            break
        folder = output / "groups" / group["group_id"]
        if complete_shard(folder, run_id):
            continue
        rows = _group_rows(data, group, manifest["config"]["size"], backend, layers_by_site, saes,
                           arrays, seed, device, max_batch, budget_pairs=budget_pairs,
                           top_k=top_k, questions=questions)
        atomic_json(folder / "rows.json", rows)
        finish_shard(folder, run_id, ["rows.json"])
        done += 1
        if done % 10 == 0:
            print(f"{done} new groups completed", flush=True)
    return run_id


def _average_draws(row, top_k):
    effects = row["dM"].copy()
    for k in top_k:
        if f"rand0_k{k}_nm" in effects:
            draws = [effects.pop(f"rand{r}_k{k}_nm") for r in range(N_RANDOM)]
            effects[f"rand_k{k}_nm"] = float(np.mean(draws))
    return {**row, "dM": effects}


def _cell(rows, n_boot, rng):
    means, n_groups = _group_means(rows)
    uneven = sorted(name for name, values in means.items() if len(values) != n_groups)
    if uneven:
        # Paired draws need every condition in every group (for example, one run's top_k).
        raise ValueError(f"Conditions missing from some groups in a cell: {uneven[:5]}.")
    indices = rng.integers(n_groups, size=(n_boot, n_groups))
    raw = means["raw"]
    denominator = np.median(raw)
    raw_draws = np.median(raw[indices], axis=1)
    valid = raw_draws != 0
    estimates, fractions = {}, {}
    for name, values in means.items():
        point = np.median(values)
        draws = np.median(values[indices], axis=1)
        estimates[name] = _estimate(point, draws)
        if name == "natural":
            continue
        if denominator == 0:
            fractions[name] = None
        else:
            ratios = draws[valid] / raw_draws[valid]
            fractions[name] = {"median": float(point / denominator),
                               "ci95": np.percentile(ratios, [2.5, 97.5]).tolist() if ratios.size else None}
    return {"n_rows": len(rows), "n_groups": n_groups, "natural": estimates.pop("natural"),
            "dM": estimates, "fraction": fractions, "n_valid_ratio_boot": int(valid.sum())}


def _budget_verdict(fractions, top_k):
    verdict = {}
    for k in top_k:
        for suffix in ("", "_nm"):
            seeds = {str(s): fractions.get(f"sae_s{s}_k{k}{suffix}") for s in SEEDS}
            verdict[f"sae_k{k}{suffix}"] = {
                "fraction": seeds,
                "carries": all(v is not None and v["median"] >= 0.80 for v in seeds.values())}
            name = f"pca_k{k}{suffix}"
            value = fractions.get(name)
            verdict[name] = {"fraction": value, "ge_0.80": value is not None and value["median"] >= 0.80}
        name = f"rand_k{k}_nm"
        verdict[name] = {"fraction": fractions.get(name)}
    return verdict


def summarize(rows, n_boot=1000, seed=PAIR_SEED) -> dict:
    if n_boot < 1:
        raise ValueError("n_boot must be positive.")
    rows = list(rows)
    top_k = sorted({int(suffix) for row in rows for name in row["dM"]
                    if (suffix := name.removeprefix("sae_s0_k")) != name and suffix.isdecimal()})
    rng = np.random.default_rng(seed)
    buckets = defaultdict(list)
    geometry = defaultdict(lambda: defaultdict(list))
    n_rows, n_excluded = 0, 0
    for row in rows:
        n_rows += 1
        if row["excluded"]:
            n_excluded += 1
            continue
        row = _average_draws(row, top_k)
        split, question, kind = row["split"], row["question"], row["pair_type"]
        site = f"{row['site']}{row['layer']}"
        for template in (str(row["template"]), "pooled"):
            for pair_kind in ((kind, "conflict") if kind in PAIR_TYPES[2:] else (kind,)):
                buckets[split, question, template, site, pair_kind].append(row)
        if question == "ink":
            for s, scopes in row.get("geometry", {}).items():
                for scope, metrics in scopes.items():
                    for metric, value in metrics.items():
                        groups = geometry[split, site, s, scope, metric]
                        if value is not None and np.isfinite(value):
                            groups[row["group_id"]].append(value)

    results, verdicts, budget_by_kind = {}, {}, {}
    for key, bucket in sorted(buckets.items()):
        split, question, template, site, kind = key
        cell = _cell(bucket, n_boot, rng)
        results["/".join(key)] = cell
        if question == "ink":
            cell["decoded_fraction"] = {str(s): cell["fraction"].get(f"dec_s{s}") for s in SEEDS}
            cell_top_k = [k for k in top_k if f"sae_s0_k{k}" in cell["dM"]]
            if template == "pooled" and cell_top_k:
                verdict = _budget_verdict(cell["fraction"], cell_top_k)
                budget_by_kind[f"{split}/{site}/{kind}"] = verdict
                if kind == "neutral":
                    verdicts[f"{split}/{site}"] = verdict

    geometry_results = {}
    for (*cell_key, metric), groups in sorted(geometry.items()):
        values = np.array([np.mean(groups[gid]) for gid in sorted(groups)])
        estimate = {"median": None, "ci95": None}
        if len(values):
            draws = rng.choice(values, size=(n_boot, len(values)), replace=True)
            estimate = _estimate(np.median(values), np.median(draws, axis=1))
        geometry_results.setdefault("/".join(cell_key), {})[metric] = {**estimate, "n_groups": len(values)}
    return {"n_rows": n_rows, "n_included": n_rows - n_excluded, "n_excluded": n_excluded,
            "seed": seed, "n_boot": n_boot, "results": results, "top_k": top_k,
            "budget": verdicts, "budget_by_kind": budget_by_kind,
            "geometry": geometry_results}


def _interval(estimate):
    if not estimate or estimate["median"] is None:
        return "NA"
    point = f"{estimate['median']:.3f}"
    if estimate["ci95"] is None:
        return point + " [NA]"
    low, high = estimate["ci95"]
    return f"{point} [{low:.3f}, {high:.3f}]"


def _markdown(summary):
    lines = ["# Stroop SAE edit writes", "",
             f"Run {summary['run_id']}. {summary['completed_groups']}/{summary['planned_groups']} groups complete.", "",
             f"{summary['n_included']} included rows and {summary['n_excluded']} excluded rows. "
             f"Intervals use {summary['n_boot']} group-bootstrap draws with seed {summary['seed']}.", "",
             "## Decoded fidelity", "",
             "Templates are pooled within groups. Raw and decoded effects are changes in the "
             "question's margin. Ink fractions divide the decoded median by the raw median.", "",
             "| Split | Site | Pair | Question | Groups | Seed | Raw effect | Decoded effect | Ink fraction |",
             "| --- | --- | --- | --- | ---: | ---: | --- | --- | --- |"]
    for key, cell in summary["results"].items():
        split, question, template, site, kind = key.split("/")
        if template != "pooled":
            continue
        for s in SEEDS:
            dec = f"dec_s{s}"
            fraction = _interval(cell["fraction"].get(dec)) if question == "ink" else "—"
            lines.append(f"| {split} | {site} | {kind} | {question} | {cell['n_groups']} | {s} | "
                         f"{_interval(cell['dM']['raw'])} | {_interval(cell['dM'].get(dec))} | {fraction} |")

    lines.extend(["", "## Budget fractions", "",
                  "Ink pairs, pooled templates. SAE carries requires a point fraction of "
                  "at least 0.80 for every seed. PCA flags use the same threshold. "
                  "Random effects average the draws within each row. NM denotes norm matching.", "",
                  "| Site | Pairs | Method | k | " + " | ".join(TEST_SPLITS) + " |",
                  "| --- | --- | --- | ---: | " + " | ".join("---" for _ in TEST_SPLITS) + " |"])
    kinds_and_sites = {(kind, site) for _, site, kind in
                       (key.split("/") for key in summary["budget_by_kind"])}
    for kind, site in sorted(kinds_and_sites, key=lambda pair: (pair[0] != "neutral", pair)):
        for method, suffix in (("sae", ""), ("sae", "_nm"), ("pca", ""), ("pca", "_nm"), ("rand", "_nm")):
            for k in summary["top_k"]:
                cells = []
                for split in TEST_SPLITS:
                    entry = summary["budget_by_kind"].get(f"{split}/{site}/{kind}", {}).get(
                        f"{method}_k{k}{suffix}")
                    if entry is None:
                        cells.append("NA")
                    elif method == "sae":
                        seeds = [f"s{s} {_interval(value)}" for s, value in entry["fraction"].items()]
                        flag = "yes" if entry["carries"] else "no"
                        cells.append("<br>".join([*seeds, f"Carries {flag}"]))
                    else:
                        value = _interval(entry["fraction"])
                        if method == "pca":
                            value += " (≥0.80)" if entry["ge_0.80"] else ""
                        cells.append(value)
                label = method.upper() + (" NM" if suffix else "")
                lines.append(f"| {site} | {kind} | {label} | {k} | " + " | ".join(cells) + " |")

    lines.extend(["", "## Geometry", "",
                  "Ink prompts pooled within groups. Image-token geometry uses template 0. "
                  "Group counts include groups with a defined metric in the scope.", "",
                  "| Split | Site | Seed | Scope | Metric | Groups | Median [95% interval] |",
                  "| --- | --- | ---: | --- | --- | ---: | --- |"])
    for key, metrics in summary["geometry"].items():
        for metric, estimate in metrics.items():
            lines.append("| " + " | ".join(key.split("/")) +
                         f" | {metric} | {estimate['n_groups']} | {_interval(estimate)} |")
    return "\n".join([*lines, ""])


def _run(args):
    from experiments.visual_binding.collect import backend_from_args

    args.layers = None
    size = load_dataset(args.data, verify_images=False)["config"]["size"]
    backend = backend_from_args(args, size)
    spec = {k: getattr(args, k) for k in
            ("model", "revision", "dtype", "seed", "device", "layers", "candidate_batch")}
    spec["processor"] = backend.processor_spec()
    transfer_run(args.data, args.sae_root, args.prepared, args.codes, args.output, backend, spec,
                 splits=args.splits, layers_by_site={"a": args.layers_a, "c": args.layers_c},
                 seed=args.pair_seed, max_groups=args.max_groups, device=args.device,
                 max_batch=args.max_batch, budget_pairs=args.budget_pairs, top_k=args.top_k,
                 questions=args.questions)


def _summarize(args):
    runs = Path(args.runs)
    run = read_json(runs / "run.json")
    groups = run["spec"]["config"]["group_ids"]
    rows = []
    completed = 0
    for gid in groups:
        folder = runs / "groups" / gid
        if complete_shard(folder, run["run_id"]):
            rows.extend(read_json(folder / "rows.json"))
            completed += 1
    summary = summarize(rows, args.n_boot, args.seed)
    summary.update(run_id=run["run_id"], completed_groups=completed, planned_groups=len(groups))
    target = Path(args.output) if args.output else runs / "summary.json"
    atomic_json(target, summary)
    target.with_suffix(".md").write_text(_markdown(summary), encoding="utf-8", newline="\n")
    print(f"{target}: {completed}/{len(groups)} groups, {summary['n_included']} included rows")


def _layer_list(value):
    return () if value == "none" else tuple(map(int, value.split(",")))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    run = commands.add_parser("run", help="Compare edit writes on phase 1 test pairs")
    for flag in ("data", "sae-root", "prepared", "codes", "output", "revision"):
        run.add_argument(f"--{flag}", required=True)
    for site, layers in SITE_LAYERS.items():
        run.add_argument(f"--layers-{site}", type=_layer_list, default=layers,
                         help="Comma-separated layers, or 'none' to skip the site")
    run.add_argument("--budget-pairs", choices=("neutral", "all"), default="neutral",
                     help="Ink pair types that receive budget writes (default: neutral)")
    run.add_argument("--top-k", type=lambda v: tuple(map(int, v.split(","))), default=TOP_K,
                     help="Comma-separated budgets (default: 1,4,16,64)")
    run.add_argument("--questions", type=lambda v: tuple(v.split(",")), default=("ink", "word"),
                     help="Comma-separated questions (default: ink,word)")
    run.add_argument("--splits", type=lambda v: tuple(v.split(",")), default=TEST_SPLITS,
                     help="Comma-separated test splits (default: test_iid,test_font)")
    run.add_argument("--max-groups", type=int)
    run.add_argument("--max-batch", type=int, default=32)
    run.add_argument("--model", default="Qwen/Qwen2-VL-7B-Instruct")
    run.add_argument("--device", default="cuda")
    run.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="bfloat16")
    run.add_argument("--candidate-batch", type=int, default=8)
    run.add_argument("--seed", type=int, default=20261115)
    run.add_argument("--pair-seed", type=int, default=PAIR_SEED)
    run.set_defaults(handler=_run)
    summary = commands.add_parser("summarize", help="Summarize completed SAE transfer shards")
    summary.add_argument("--runs", required=True)
    summary.add_argument("--output", help="Summary JSON path (Markdown is written alongside)")
    summary.add_argument("--n-boot", type=int, default=1000)
    summary.add_argument("--seed", type=int, default=PAIR_SEED)
    summary.set_defaults(handler=_summarize)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
