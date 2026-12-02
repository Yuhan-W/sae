"""Test whether Stroop ink-change directions transfer to model behavior."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
import zlib

import numpy as np
from PIL import Image

from experiments.stroop.behavior import surface_forms
from experiments.stroop.capture import LAYERS, coverage_weights, site_positions
from experiments.stroop.dataset import COLOR_WORDS, QUESTIONS, load_dataset
from experiments.stroop.geometry import (
    PAIRS, PAIR_TYPES, TEST_SPLITS, leave_one_out_direction, load_acts, pair_type,
)
from experiments.visual_binding.common import (
    atomic_json, complete_shard, digest, file_hash, finish_shard, initialize_run, read_json,
)

PAIR_SEED = 20261202
N_RANDOM = 5
SITES = ("a", "b", "c")
GROUP_FIELDS = ("group_id", "split", "word", "word_type", "font")
MODEL_IDENTITY_KEYS = ("model", "revision", "dtype", "processor")
CLEAN = [("none", "none", None)]


def plan_pairs(group, seed) -> list[tuple[int, int, str]]:
    rng = np.random.default_rng([seed, zlib.crc32(group["group_id"].encode())])
    word, kind = group["word"], group["word_type"]
    if kind == "color":
        k = COLOR_WORDS.index(word)
        other = [i for i in range(len(COLOR_WORDS)) if i != k]
        x, y = rng.choice(other, size=2)
        u, v = rng.choice(other, size=2, replace=False)
        pairs = [(k, int(x)), (int(y), k), (int(u), int(v))]
    else:
        pairs = [PAIRS[index] for index in rng.choice(len(PAIRS), size=3, replace=False)]
    return [(i, j, pair_type(kind, word, COLOR_WORDS[i], COLOR_WORDS[j])) for i, j in pairs]


def _condition_batch(inputs, sequences, n_conditions, pad_id):
    import torch

    prompt = inputs["input_ids"][0]
    rows = [prompt]
    sequence_rows = []
    for seq in sequences:
        sequence_rows.append(len(rows) if len(seq) > 1 else 0)
        if len(seq) > 1:
            rows.append(torch.cat((prompt, prompt.new_tensor(seq[:-1]))))
    ids = prompt.new_full((len(rows), max(map(len, rows))), pad_id)
    mask = inputs["attention_mask"].new_zeros(ids.shape)
    for index, row in enumerate(rows):
        ids[index, :len(row)] = row
        mask[index, :len(row)] = 1
    n_rows = n_conditions * len(rows)
    batch = {"input_ids": ids.repeat(n_conditions, 1),
             "attention_mask": mask.repeat(n_conditions, 1),
             "pixel_values": inputs["pixel_values"].repeat(n_rows, 1),
             "image_grid_thw": inputs["image_grid_thw"].repeat(n_rows, 1)}
    return batch, len(rows), sequence_rows


def run_conditions(backend, inputs, layer, positions, conditions, sequences, capture=None):
    """Score one prompt under multiple writes and optionally capture row zero."""
    import torch

    ids = inputs["input_ids"]
    if ids.shape[0] != 1 or not inputs["attention_mask"].all():
        raise ValueError("run_conditions expects one unpadded prompt.")
    if any(not 0 <= position < ids.shape[1] for position in positions):
        raise ValueError("Write positions must be within the prompt.")
    batch, stride, sequence_rows = _condition_batch(
        inputs, sequences, len(conditions), backend.processor.tokenizer.pad_token_id)
    saved = {} if capture is not None else None
    blocks = backend.model.model.language_model.layers
    handles = []

    def edit(_module, _args, output):
        state = output[0] if isinstance(output, tuple) else output
        edited = state.clone()
        for index, (_, kind, value) in enumerate(conditions):
            if kind == "none":
                continue
            rows = slice(index * stride, (index + 1) * stride)
            original = state[rows, positions]
            if kind == "self":
                edited[rows, positions] = original.clone()
                continue
            values = torch.as_tensor(value, dtype=torch.float32, device=state.device)
            if values.shape != original.shape[1:]:
                raise ValueError("A residual write requires one vector per edit position.")
            if kind == "add":
                values = original.float() + values
            elif kind != "replace":
                raise ValueError(f"Unknown residual write kind: {kind}")
            edited[rows, positions] = values.to(state.dtype)
        return (edited, *output[1:]) if isinstance(output, tuple) else edited

    def capture_hook(index, indices):
        def save(_module, _args, output):
            state = output[0] if isinstance(output, tuple) else output
            saved[index] = state[0, indices].detach().to("cpu", torch.float32, copy=True).numpy()
        return save

    try:
        if layer is not None:
            handles.append(blocks[layer].register_forward_hook(edit))
        for index, indices in (capture or {}).items():
            handles.append(blocks[index].register_forward_hook(capture_hook(index, indices)))
        with torch.inference_mode():
            logits, _ = backend.forward(batch, logit_start=ids.shape[1] - 1)
            logp = logits.float().log_softmax(dim=-1)
            offsets = torch.arange(len(conditions), device=logp.device) * stride
            scores = [logp[offsets[:, None] + row, torch.arange(len(seq), device=logp.device),
                           seq].sum(dim=1, dtype=torch.float64)
                      for row, seq in zip(sequence_rows, sequences)]
            return torch.stack(scores, dim=1).cpu().numpy(), saved
    finally:
        for handle in handles:
            handle.remove()


def check_self(self_abs, group_id, site, layer):
    if self_abs != 0:
        raise ValueError(f"Self write changed the margin for group {group_id}, site {site}, "
                         f"layer {layer}: {self_abs}")


def _writes(mode, question, weights, direction, norm, site, state_i, state_j, seed, key):
    edit = np.outer(weights, direction)
    conditions = [*CLEAN, ("self", "self", None)]
    if mode == "test":
        conditions.extend([("cached", "replace", state_i), ("oracle", "replace", state_j)])
    conditions.append(("aligned", "add", edit))
    if mode == "test":
        conditions.append(("reversed", "add", -edit))
    if site == "a":
        background = weights == 0
        if not background.any():
            raise ValueError("The exchanged control requires background image tokens.")
        exchanged = background.astype(np.float32) * (weights.sum() / background.sum())
        conditions.append(("exchanged", "add", np.outer(exchanged, direction)))
    if mode == "test" and question == "ink":
        rng = np.random.default_rng([seed, zlib.crc32(key.encode())])
        for index in range(N_RANDOM):
            vector = rng.standard_normal(len(direction))
            vector *= norm / np.linalg.norm(vector)
            conditions.append((f"random_{index}", "add", np.outer(weights, vector)))
    return conditions


def _measure_prompt(backend, images, row, pair, layers_by_site, weights, color_token_id,
                    directions, own_acts, n_neutral, mode, seed):
    i, j = pair
    question, template, gid = (row[key] for key in ("question", "template", "group_id"))
    ink_from, ink_to = COLOR_WORDS[i], COLOR_WORDS[j]
    inputs_i, inputs_j = [backend.prepare(image, [QUESTIONS[question][template]]) for image in images]
    ids = inputs_i["input_ids"][0].tolist()
    if ids != inputs_j["input_ids"][0].tolist():
        raise ValueError(f"Prompt token IDs changed across inks for {gid}, {question} {template}.")
    positions = site_positions(ids, backend.model.config.image_token_id,
                               color_token_id if question == "ink" else None,
                               n_image_tokens=len(weights))
    by_site = {"a": positions["image"], "b": [positions["b"]], "c": [positions["c"]]}
    sites = SITES if question == "ink" else ("a", "c")
    indices = sorted({position for site in sites for position in by_site[site]})
    capture = {layer: indices for site in sites for layer in layers_by_site[site]}
    if question == "ink":
        candidates = COLOR_WORDS
        positive, negative = ink_to, ink_from
    else:
        positive = row["word"]
        negative = ink_to if ink_to != positive else ink_from
        candidates = (positive, negative)
        row = {**row, "word_competitor": negative}
    sequences = backend.candidate_ids([form for word in candidates for form in surface_forms(word)])

    def merged(scores):
        return np.logaddexp(scores[:, ::2], scores[:, 1::2])

    def margins(scores):
        return scores[:, candidates.index(positive)] - scores[:, candidates.index(negative)]

    scores_i, states_i = run_conditions(backend, inputs_i, None, [], CLEAN, sequences, capture)
    scores_j, states_j = run_conditions(backend, inputs_j, None, [], CLEAN, sequences, capture)
    merged_i, merged_j = merged(scores_i), merged(scores_j)
    margin_i, margin_j = float(margins(merged_i)[0]), float(margins(merged_j)[0])
    excluded = row["excluded"] if question == "word" else (
        row["word_type"] in ("neutral", "letters") and
        (int(merged_i[0].argmax()) != i or int(merged_j[0].argmax()) != j))
    results = []
    for site in sites:
        site_key = site if site == "a" else f"{site}_{question}_t{template}"
        edit_positions = by_site[site]
        state_indices = [indices.index(position) for position in edit_positions]
        edit_weights = weights if site == "a" else np.ones(1, dtype=np.float32)
        for layer in layers_by_site[site]:
            key = f"{site_key}_L{layer}"
            direction = directions[f"{key}_{ink_from}_{ink_to}"]
            if own_acts is not None:
                states = own_acts[key]
                direction = leave_one_out_direction(n_neutral * direction, n_neutral,
                                                   states[j] - states[i])
            norm = float(np.linalg.norm(direction))
            conditions = _writes(mode, question, edit_weights, direction, norm, site,
                                 states_i[layer][state_indices], states_j[layer][state_indices],
                                 seed, f"{gid}|{i}|{j}|{site}|{layer}|{question}|{template}")
            scores, _ = run_conditions(backend, inputs_i, layer, edit_positions, conditions, sequences)
            values = margins(merged(scores))
            deltas = {name: float(value - values[0])
                      for (name, _, _), value in zip(conditions, values)}
            self_abs = abs(deltas["self"])
            check_self(self_abs, gid, site, layer)
            results.append({**row, "site": site, "layer": layer, "M_I": margin_i, "M_J": margin_j,
                            "natural": margin_j - margin_i, "dM": deltas, "self_abs": self_abs,
                            "cached_abs": abs(deltas["cached"]) if "cached" in deltas else None,
                            "direction_norm": norm, "excluded": excluded})
    return results, excluded


def _transfer_group(data, group, size, backend, layers, directions, own_acts,
                    n_neutral, mode, seed, color_token_id):
    with Image.open(data / group["mask"]) as mask:
        weights = coverage_weights(mask, size)
    variants = {variant["variant"]: variant["image"] for variant in group["variants"]}
    metadata = {key: group[key] for key in GROUP_FIELDS}
    rows = []
    for i, j, kind in plan_pairs(group, seed):
        ink_from, ink_to = COLOR_WORDS[i], COLOR_WORDS[j]
        with (Image.open(data / variants[ink_from]) as source_i,
              Image.open(data / variants[ink_to]) as source_j,
              source_i.convert("RGB") as image_i, source_j.convert("RGB") as image_j):
            for template in range(len(QUESTIONS["ink"])):
                row = {**metadata, "ink_from": ink_from, "ink_to": ink_to, "pair_type": kind,
                       "template": template, "question": "ink"}
                settings = ((i, j), layers, weights, color_token_id,
                            directions, own_acts, n_neutral, mode, seed)
                images = (image_i, image_j)
                results, excluded = _measure_prompt(backend, images, row, *settings)
                rows.extend(results)
                if mode == "test" and kind != "letters":
                    word_row = {**row, "question": "word", "excluded": excluded}
                    results, _ = _measure_prompt(backend, images, word_row, *settings)
                    rows.extend(results)
    return rows


def _select_groups(manifest, splits, mode, seed, groups):
    available = {group["group_id"]: group for group in manifest["groups"] if group["split"] in splits}
    if groups is not None:
        ids = [group["group_id"] if isinstance(group, dict) else group for group in groups]
        if len(set(ids)) != len(ids) or not set(ids) <= available.keys():
            raise ValueError("Selected groups must be unique and belong to the requested splits.")
        selected = [available[gid] for gid in ids]
    elif mode == "sweep":
        rng = np.random.default_rng(seed)
        selected = []
        for kind in ("neutral", "color"):
            ids = sorted(gid for gid, group in available.items() if group["word_type"] == kind)
            if len(ids) < 12:
                raise ValueError(f"The sweep requires at least 12 dev {kind} groups.")
            selected.extend(available[ids[index]] for index in rng.choice(len(ids), 12, replace=False))
    else:
        selected = list(available.values())
    if not selected:
        raise ValueError("No groups for transfer.")
    return selected


def transfer_dataset(data, directions, output, backend, model_spec, mode, splits, layers_by_site,
                     seed=PAIR_SEED, groups=None, acts=None, max_groups=None) -> str:
    data, directions, output = Path(data), Path(directions), Path(output)
    manifest = load_dataset(data)
    splits = list(splits)
    if mode not in ("sweep", "test"):
        raise ValueError(f"Unknown transfer mode: {mode}")
    if acts is None:
        raise ValueError("An acts directory is required for direction and model provenance checks.")
    if mode == "sweep":
        if splits != ["dev"]:
            raise ValueError("Sweep mode requires the dev split.")
    elif not splits or len(splits) != len(set(splits)) or not set(splits) <= set(TEST_SPLITS):
        raise ValueError("Test mode requires test_iid and/or test_font splits.")
    if not set(splits) <= set(manifest["config"]["splits"]):
        raise ValueError("A requested transfer split is absent from the dataset.")
    if set(layers_by_site) != set(SITES):
        raise ValueError("Specify layers for sites a, b, and c.")
    layers = {site: list(layers_by_site[site]) for site in SITES}
    if any(len(set(values)) != len(values) or any(layer < 0 for layer in values)
           for values in layers.values()) or not any(layers.values()):
        raise ValueError("Transfer layers must be nonnegative and unique within each site.")
    selected = _select_groups(manifest, splits, mode, seed, groups)
    meta_path = directions / "directions.json"
    archive_path = directions / "directions.npz"
    direction_meta = read_json(meta_path)
    if direction_meta["dataset_id"] != manifest["dataset_id"]:
        raise ValueError("Directions were estimated on a different dataset.")
    if direction_meta["inks"] != list(COLOR_WORDS):
        raise ValueError("Direction ink order does not match the dataset.")
    if any(not set(values) <= set(direction_meta["layers"]) for values in layers.values()):
        raise ValueError("A requested transfer layer is absent from the directions.")
    source = {p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    config = {"mode": mode, "splits": splits, "groups": [group["group_id"] for group in selected],
              "layers_by_site": layers, "seed": seed, "n_random": N_RANDOM,
              "dataset_id": manifest["dataset_id"], "acts_run_id": direction_meta["acts_run_id"],
              "directions_sha256": {path.name: file_hash(path) for path in (meta_path, archive_path)},
              "model": model_spec, "stroop_source_sha256": digest(source)}
    own_acts = {}
    acts_record = read_json(Path(acts) / "run.json")
    acts_run_id = acts_record["run_id"]
    if acts_run_id != direction_meta["acts_run_id"]:
        raise ValueError("The acts run does not match the direction provenance.")
    capture_model = acts_record["spec"]["config"]["model"]
    missing = [key for key in MODEL_IDENTITY_KEYS
               if capture_model.get(key) is None or model_spec.get(key) is None]
    if missing:
        raise ValueError(f"Model identity fields missing for the capture check: {', '.join(missing)}.")
    def identity(spec):
        # JSON-normalize (tuples vs lists) and ignore padding_side, which does not change
        # residual states of unpadded prompts.
        values = json.loads(json.dumps({key: spec[key] for key in MODEL_IDENTITY_KEYS}))
        if isinstance(values["processor"], dict):
            values["processor"].pop("padding_side", None)
        return values

    if identity(capture_model) != identity(model_spec):
        raise ValueError("The transfer model does not match the capture model "
                         f"({', '.join(MODEL_IDENTITY_KEYS)}).")
    config["capture_model_checked"] = True
    if mode == "sweep":
        manifest_neutral_ids = {group["group_id"] for group in manifest["groups"]
                                if group["split"] == "dev" and group["word_type"] == "neutral"}
        completed_neutral = [record for record in load_acts(acts)
                             if record["meta"]["split"] == "dev"
                             and record["meta"]["word_type"] == "neutral"]
        own_acts = {record["meta"]["group_id"]: record["arrays"] for record in completed_neutral}
        if (direction_meta["n_neutral_dev_groups"] != len(completed_neutral)
                or len(completed_neutral) != len(manifest_neutral_ids)
                or own_acts.keys() != manifest_neutral_ids):
            raise ValueError("Directions do not cover the full dev-neutral cohort; rerun geometry.")
        config["sweep_acts_run_id"] = acts_run_id
    run_id = initialize_run(output, config)
    pending = [group for group in selected
               if not complete_shard(output / "groups" / group["group_id"], run_id)]
    if max_groups is not None:
        pending = pending[:max(0, max_groups)]
    if not pending:
        return run_id

    color_ids = backend.processor.tokenizer.encode(" color", add_special_tokens=False)
    if len(color_ids) != 1:
        raise ValueError('The task word " color" must encode to one token.')
    with np.load(archive_path, allow_pickle=False) as archive:
        predictions = {key: archive[key] for key in archive.files if not key.startswith("letters_")}
    for done, group in enumerate(pending, start=1):
        gid = group["group_id"]
        rows = _transfer_group(data, group, manifest["config"]["size"], backend, layers, predictions,
                               own_acts.get(gid), direction_meta["n_neutral_dev_groups"],
                               mode, seed, color_ids[0])
        folder = output / "groups" / gid
        atomic_json(folder / "rows.json", rows)
        finish_shard(folder, run_id, ["rows.json"])
        if done % 10 == 0:
            print(f"{done}/{len(selected)} groups", flush=True)
    return run_id


def _group_means(rows):
    groups = defaultdict(list)
    for row in rows:
        values = {"natural": row["natural"]}
        random = []
        for name, value in sorted(row["dM"].items()):
            if name.startswith("random_"):
                random.append(value)
            else:
                values[name] = value
        if random:
            values["random"] = float(np.mean(random))
        groups[row["group_id"]].append(values)
    names = sorted({name for bucket in groups.values() for values in bucket for name in values})
    return {name: np.asarray([np.mean([values[name] for values in groups[gid] if name in values])
                             for gid in sorted(groups) if any(name in v for v in groups[gid])])
            for name in names}, len(groups)


def _estimate(median, samples):
    return {"median": float(median), "ci95": np.percentile(samples, [2.5, 97.5]).tolist()}


def _summarize_cell(rows, n_boot, rng):
    means, n_groups = _group_means(rows)
    estimates, bootstraps = {}, {}
    for name, values in means.items():
        samples = np.median(rng.choice(values, size=(n_boot, len(values)), replace=True), axis=1)
        estimates[name] = _estimate(np.median(values), samples)
        bootstraps[name] = samples
    natural = estimates["natural"]["median"]

    def ratio(name):
        return estimates[name]["median"] / natural if natural and name in estimates else None

    cell = {"natural": estimates.pop("natural"), "dM": estimates, "n_rows": len(rows),
            "n_groups": n_groups, "transfer_ratio": ratio("aligned"), "oracle_ratio": ratio("oracle"),
            "max_cached_abs": max((row["cached_abs"] for row in rows
                                   if row.get("cached_abs") is not None), default=None)}
    return cell, bootstraps


def _transfer_exists(effects, site):
    controls = ("random", "exchanged") if site == "a" else ("random",)
    return effects["aligned"]["ci95"][0] > 0 and all(
        name in effects and effects[name]["ci95"][0] <= 0 <= effects[name]["ci95"][1]
        for name in controls)


def _layer_ranking(cells):
    ranking = {site: [] for site in SITES}
    for (split, question, template, site, layer, kind), cell in cells.items():
        if (split, question, template, kind) == ("dev", "ink", "pooled", "neutral"):
            row = {"layer": layer, "transfer_ratio": cell["transfer_ratio"],
                   "aligned": cell["dM"]["aligned"]}
            if site == "a":
                row["exchanged"] = cell["dM"]["exchanged"]
            ranking[site].append(row)
    for entries in ranking.values():
        entries.sort(key=lambda row: (row["transfer_ratio"] is None,
                                      -(row["transfer_ratio"] or 0), row["layer"]))
    return ranking


def summarize(rows, n_boot=1000, seed=PAIR_SEED) -> dict:
    if n_boot < 1:
        raise ValueError("n_boot must be positive.")
    buckets = defaultdict(list)
    n_rows, n_excluded, sweep = 0, 0, False
    for row in rows:
        n_rows += 1
        sweep |= row["split"] == "dev"
        if row["excluded"]:
            n_excluded += 1
            continue
        kind = row["pair_type"]
        kinds = (kind, "conflict") if kind in PAIR_TYPES[2:] else (kind,)
        for template in (str(row["template"]), "pooled"):
            for pair_kind in kinds:
                key = (row["split"], row["question"], template, row["site"], row["layer"], pair_kind)
                buckets[key].append(row)

    rng = np.random.default_rng(seed)
    cells, bootstraps = {}, {}
    for key, bucket in sorted(buckets.items()):
        cell, bootstraps[key] = _summarize_cell(bucket, n_boot, rng)
        split, question, _, site, _, kind = key
        if split in TEST_SPLITS and question == "ink" and kind == "neutral":
            cell["transfer_exists"] = _transfer_exists(cell["dM"], site)
        cells[key] = cell

    comparisons = {}
    for key, conflict in cells.items():
        prefix, kind = key[:-1], key[-1]
        neutral_key = (*prefix, "neutral")
        if key[1] != "ink" or kind != "conflict" or neutral_key not in cells:
            continue
        neutral = cells[neutral_key]
        comparisons["/".join(map(str, prefix))] = {
            name: _estimate(values[0]["median"] - values[1]["median"],
                            bootstraps[key][name] - bootstraps[neutral_key][name])
            for name, values in (("natural", (conflict["natural"], neutral["natural"])),
                                 ("aligned", (conflict["dM"]["aligned"], neutral["dM"]["aligned"])))
        }
    result = {"n_rows": n_rows, "n_excluded": n_excluded, "n_included": n_rows - n_excluded,
              "n_boot": n_boot, "seed": seed,
              "results": {"/".join(map(str, key)): value for key, value in cells.items()},
              "conflict_minus_neutral": comparisons}
    if sweep:
        result["layer_ranking"] = _layer_ranking(cells)
    return result


def _run(args):
    from experiments.visual_binding.collect import backend_from_args

    size = load_dataset(args.data, verify_images=False)["config"]["size"]
    backend = backend_from_args(args, size)
    model_spec = {"model": args.model, "revision": args.revision, "dtype": args.dtype,
                  "seed": args.seed, "device": args.device, "layers": args.layers,
                  "candidate_batch": args.candidate_batch, "processor": backend.processor_spec()}
    splits = ("dev",) if args.mode == "sweep" else TEST_SPLITS
    layers = {site: getattr(args, f"layers_{site}") for site in SITES}
    transfer_dataset(args.data, args.directions, args.output, backend, model_spec, args.mode,
                     splits, layers, seed=args.pair_seed, acts=args.acts, max_groups=args.max_groups)


def _summarize(args):
    output = Path(args.runs)
    run = read_json(output / "run.json")
    rows = []
    for folder in sorted((output / "groups").glob("*")):
        if folder.is_dir() and complete_shard(folder, run["run_id"]):
            rows.extend(read_json(folder / "rows.json"))
    result = summarize(rows, args.n_boot, args.seed)
    if run["spec"]["config"]["mode"] == "sweep":
        result.setdefault("layer_ranking", _layer_ranking({}))
    target = args.output or output / "summary.json"
    atomic_json(target, result)
    print(f"{target}: {result['n_included']} included rows, {result['n_excluded']} excluded rows")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(required=True)
    run = subparsers.add_parser("run", help="Run a dev sweep or test transfer")
    run.add_argument("--mode", choices=("sweep", "test"), required=True)
    run.add_argument("--data", required=True)
    run.add_argument("--directions", required=True)
    run.add_argument("--output", required=True)
    run.add_argument("--acts")
    for site in SITES:
        run.add_argument(f"--layers-{site}", type=lambda value: tuple(map(int, value.split(","))),
                         default=LAYERS)
    run.add_argument("--max-groups", type=int)
    run.add_argument("--model", default="Qwen/Qwen2-VL-7B-Instruct")
    run.add_argument("--revision", required=True, help="Immutable Hugging Face commit SHA")
    run.add_argument("--device", default="cuda")
    run.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="bfloat16")
    run.add_argument("--layers", type=int, nargs="+")
    run.add_argument("--candidate-batch", type=int, default=8)
    run.add_argument("--seed", type=int, default=20261115)
    run.add_argument("--pair-seed", type=int, default=PAIR_SEED)
    run.set_defaults(handler=_run)

    summary = subparsers.add_parser("summarize", help="Summarize completed transfer shards")
    summary.add_argument("--runs", required=True)
    summary.add_argument("--output")
    summary.add_argument("--n-boot", type=int, default=1000)
    summary.add_argument("--seed", type=int, default=PAIR_SEED)
    summary.set_defaults(handler=_summarize)
    args = parser.parse_args()
    if getattr(args, "mode", None) is not None and args.acts is None:
        run.error("--acts is required (direction and model provenance check)")
    args.handler(args)


if __name__ == "__main__":
    main()
