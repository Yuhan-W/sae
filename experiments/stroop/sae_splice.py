"""Measure downstream ink-loss recovery after replacing clean states with SAE reconstructions."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from experiments.sae_analysis.sae import TopKSAE
from experiments.stroop.behavior import surface_forms
from experiments.stroop.capture import coverage_weights, site_positions
from experiments.stroop.dataset import COLOR_WORDS, QUESTIONS, load_dataset
from experiments.stroop.sae_codes import SAE_NAMES, SEEDS, _checkpoint, _sae_spec
from experiments.stroop.sae_transfer import CHUNK_TOL
from experiments.stroop.transfer import CLEAN, check_self, run_conditions
from experiments.visual_binding.common import (
    atomic_json, atomic_npz, complete_shard, digest, file_hash, finish_shard, initialize_run, read_json,
)


def load_splice_saes(sae_root, names, seeds, device):
    if not names or len(set(names)) != len(names) or not set(names) <= set(SAE_NAMES.values()):
        raise ValueError("Select unique, known SAE names.")
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Select at least one seed, with no duplicates.")
    paths = {(name, seed): _checkpoint(sae_root, name, seed) for name in names for seed in seeds}
    for path in paths.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    return {key: TopKSAE.from_checkpoint(path, map_location=device).to(device).float().eval()
            for key, path in paths.items()}


def ink_loss(merged, true):
    return np.logaddexp.reduce(merged, axis=-1) - merged[..., true]


def _merged(scores):
    return np.logaddexp(scores[:, ::2], scores[:, 1::2])


def _prompts(data, group, size, backend, names, sequences):
    if len({int(name[1:]) for name in names}) != len(names):
        raise ValueError("Selected SAE names share a capture layer.")
    with Image.open(data / group["mask"]) as mask:
        weights = coverage_weights(mask, size)
    variants = {v["variant"]: v["image"] for v in group["variants"]}
    for true, ink in enumerate(COLOR_WORDS):
        with Image.open(data / variants[ink]) as source, source.convert("RGB") as image:
            for t, question in enumerate(QUESTIONS["ink"]):
                inputs = backend.prepare(image, [question])
                pos = site_positions(inputs["input_ids"][0].tolist(), backend.model.config.image_token_id,
                                     None, n_image_tokens=len(weights))
                positions = {"a": pos["image"], "c": [pos["c"]]}
                capture = {int(name[1:]): positions[name[0]] for name in names}
                scores, states = run_conditions(backend, inputs, None, [], CLEAN, sequences, capture)
                merged = _merged(scores)[0]
                row = {k: group[k] for k in ("group_id", "font", "word")}
                row.update(ink=ink, template=t)
                yield row, inputs, positions, states, float(ink_loss(merged, true))


def _key(name, template):
    return name if name.startswith("a") else f"{name}_t{template}"


def _means(output, identity, groups, prompts):
    archive, metadata = output / "means.npz", output / "means.json"
    if metadata.exists() and archive.exists():
        previous = read_json(metadata)
        if previous["identity"] == digest(identity) and previous["sha256"] == file_hash(archive):
            with np.load(archive, allow_pickle=False) as saved:
                return dict(saved), previous["sha256"]
    sums, counts, losses = {}, defaultdict(int), []
    n_image_tokens = None
    for group in groups:
        group_losses = []
        for row, _, positions, states, loss in prompts(group):
            if n_image_tokens is None:
                n_image_tokens = len(positions["a"])
            elif len(positions["a"]) != n_image_tokens:
                raise ValueError(f"Image-token count differs across prompts for {row}.")
            group_losses.append(loss)
            for name in identity["names"]:
                key = _key(name, row["template"])
                h = states[int(name[1:])]
                values = h if name.startswith("a") else h[0]
                if key not in sums:
                    sums[key] = np.zeros_like(values, dtype=np.float64)
                sums[key] += values
                counts[key] += 1
        losses.append(group_losses)
    arrays = {"clean_losses": np.array(losses)}
    for key, total in sums.items():
        arrays["mean_" + key] = total / counts[key]
        arrays["count_" + key] = counts[key]
        if key.startswith("a"):
            pooled_key = "pooled_" + key
            counts[pooled_key] = counts[key] * n_image_tokens
            arrays["mean_" + pooled_key] = total.sum(axis=0) / counts[pooled_key]
            arrays["count_" + pooled_key] = counts[pooled_key]
    atomic_npz(archive, **arrays)
    sha = file_hash(archive)
    atomic_json(metadata, {"identity": digest(identity), "group_ids": identity["group_ids"],
                           "counts": counts, "sha256": sha})
    return arrays, sha


@torch.inference_mode()
def _measure(backend, inputs, positions, h, means, row, name, saes, seeds, device, sequences, max_batch):
    site, layer = name[0], int(name[1:])
    true = COLOR_WORDS.index(row["ink"])
    key = _key(name, row["template"])
    mean = means["mean_" + key]
    writes = [("self", "self", None), ("replay", "replace", h)]
    if site == "a":
        if mean.shape != h.shape:
            raise ValueError(f"Site-a state shape differs from the per-position mean for {row}, {name}.")
        writes.append(("mean", "replace", mean))
        writes.append(("mean_pooled", "replace", np.broadcast_to(means["mean_pooled_" + key], h.shape).copy()))
    else:
        writes.append(("mean", "replace", mean[None, :]))
    hidden = torch.as_tensor(h, device=device, dtype=torch.float32)
    for seed in seeds:
        sae = saes[name, seed]
        reconstruction = sae.decode_raw(sae.encode_raw(hidden))
        writes.append((f"s{seed}", "replace", reconstruction.cpu().numpy()))
    n_chunks = -(-len(writes) // (max_batch - 1))
    width = -(-len(writes) // n_chunks)
    reference, losses = None, {}
    for start in range(0, len(writes), width):
        chunk = writes[start:start + width]
        pads = [(f"_pad{i}", "self", None) for i in range(width - len(chunk))]
        scores, _ = run_conditions(backend, inputs, layer, positions, [*CLEAN, *chunk, *pads], sequences)
        if reference is None:
            reference = scores[0].copy()
        if not np.allclose(scores[0], reference, atol=CHUNK_TOL, rtol=0):
            raise ValueError(f"Clean scores changed across chunks for {row['group_id']}, {name}.")
        merged = _merged(scores)
        values = ink_loss(merged, true)
        losses.update((entry[0], float(value)) for entry, value in zip(chunk, values[1:]))
        if start == 0:
            losses["none"] = float(values[0])
            clean_correct = int(merged[0].argmax()) == true
            check_self(abs(losses["self"] - values[0]), row["group_id"], site, layer)
    result = {**row, "site": site, "layer": layer, "key": key, "clean_correct": clean_correct,
              "L_clean": losses["none"], "L_self": losses["self"], "L_replay": losses["replay"],
              "L_mean": losses["mean"],
              "L_splice": {str(s): losses[f"s{s}"] for s in seeds}}
    if site == "a":
        result["L_mean_pooled"] = losses["mean_pooled"]
    return result


def splice_run(data, sae_root, output, backend, model_spec, names=tuple(SAE_NAMES.values()),
               seeds=SEEDS, max_groups=None, max_batch=32, device="cuda"):
    if max_batch < 2 or (max_groups is not None and max_groups < 1):
        raise ValueError("Require max_batch >= 2 and positive max_groups.")
    data, output = Path(data), Path(output)
    manifest = load_dataset(data)
    groups = [g for g in manifest["groups"] if g["split"] == "dev" and g["word_type"] == "neutral"][:max_groups]
    if not groups:
        raise ValueError("No dev-neutral groups.")
    saes = load_splice_saes(sae_root, names, seeds, device)
    sae_spec = _sae_spec(sae_root, saes)
    sequences = backend.candidate_ids([form for word in COLOR_WORDS for form in surface_forms(word)])
    identity = {"dataset_id": manifest["dataset_id"], "group_ids": [g["group_id"] for g in groups],
                "names": list(names), "model_spec": model_spec,
                "stroop_source_sha256": {p.name: file_hash(p) for p in Path(__file__).parent.glob("*.py")},
                "sae_source_sha256": file_hash(Path(__file__).parents[1] / "sae_analysis" / "sae.py")}

    def prompts(group):
        return _prompts(data, group, manifest["config"]["size"], backend, names, sequences)

    arrays, sha = _means(output, identity, groups, prompts)
    config = {**identity, "means_sha256": sha, "sae_spec": sae_spec, "seeds": list(seeds),
              "max_batch": max_batch, "complete": max_groups is None}
    directory = output / "runs" / digest(config)
    run_id = initialize_run(directory, config)
    atomic_json(output / "run.json", read_json(directory / "run.json"))
    for i, group in enumerate(groups):
        folder = directory / "groups" / group["group_id"]
        if complete_shard(folder, run_id):
            continue
        rows = []
        for j, (row, inputs, positions, states, loss) in enumerate(prompts(group)):
            if not np.isclose(loss, arrays["clean_losses"][i, j], atol=CHUNK_TOL, rtol=0):
                raise ValueError(f"Clean loss changed between passes for {row}.")
            for name in names:
                rows.append(_measure(backend, inputs, positions[name[0]], states[int(name[1:])],
                                     arrays, row, name, saes, seeds, device, sequences, max_batch))
        atomic_json(folder / "rows.json", rows)
        finish_shard(folder, run_id, ["rows.json"])
    return run_id


def _recovery(clean, mean, splice, clean_draws, mean_draws, splice_draws):
    gap = mean - clean
    point = float(1 - (splice - clean) / gap) if gap else None
    denom = mean_draws - clean_draws
    valid = denom != 0
    ratios = (mean_draws[valid] - splice_draws[valid]) / denom[valid]
    ci = np.percentile(ratios, [2.5, 97.5]).tolist() if len(ratios) else None
    return point, ci


def splice_accepted(gap, recovery_replay, replay_ok):
    """Apply inclusive splice thresholds with absolute tolerance for aggregation roundoff."""
    tolerance = 1e-9
    if gap < 0.1 - tolerance:
        return None
    return replay_ok and recovery_replay is not None and bool(recovery_replay >= 0.90 - tolerance)


def _cell(rows, seed, n_boot, rng):
    groups = defaultdict(list)
    site_a = rows[0]["site"] == "a"
    for row in rows:
        values = [row["L_clean"], row["L_mean"], row["L_splice"][str(seed)],
                  row["L_replay"], row["clean_correct"]]
        if site_a:
            if "L_mean_pooled" not in row:
                raise ValueError("Run the revised splice experiment to measure the per-position baseline.")
            values.append(row["L_mean_pooled"])
        groups[row["group_id"]].append(values)
    totals = np.array([np.sum(values, axis=0) for values in groups.values()])
    averages = totals.sum(axis=0) / len(rows)
    clean, mean, splice, replay, accuracy = averages[:5]
    gap = mean - replay
    replay_shift = replay - clean
    replay_ratio = float(abs(replay_shift) / gap) if gap > 0 else None
    replay_ok = replay_ratio is not None and replay_ratio <= 0.10 + 1e-9
    draws = totals[rng.integers(len(groups), size=(n_boot, len(groups)))].sum(axis=1).T
    recovery, ci = _recovery(clean, mean, splice, *draws[:3])
    recovery_replay, ci_replay = _recovery(replay, mean, splice, draws[3], draws[1], draws[2])
    accepted = splice_accepted(gap, recovery_replay, replay_ok)
    verdict = "uninformative" if accepted is None else accepted
    cell = {"L_clean": clean, "L_mean": mean, "L_splice": splice, "L_replay": replay,
            "gap": gap, "recovery": recovery, "ci95": ci,
            "recovery_replay": recovery_replay, "ci95_replay": ci_replay,
            "replay_shift": replay_shift, "replay_ratio": replay_ratio, "replay_ok": replay_ok,
            "clean_accuracy": accuracy, "accepted_splice": verdict,
            "n_groups": len(groups), "n_prompts": len(rows)}
    if site_a:
        pooled = averages[5]
        point, interval = _recovery(clean, pooled, splice, draws[0], draws[5], draws[2])
        cell.update(L_mean_pooled=pooled, recovery_pooled=point, ci95_pooled=interval)
    return cell


def _interval(value, ci):
    point = "n/a" if value is None else f"{value:.4f}"
    interval = ", ".join(f"{v:.4f}" for v in ci) if ci else "n/a"
    return f"{point} [{interval}]"


def summarize(runs, n_boot=1000, seed=20261202):
    runs = Path(runs)
    run = read_json(runs / "run.json")
    config = run["spec"]["config"]
    expected_groups = len(config["group_ids"])
    expected_prompts = expected_groups * len(COLOR_WORDS) * len(QUESTIONS["ink"])
    buckets = defaultdict(list)
    for gid in config["group_ids"]:
        folder = runs / "runs" / digest(config) / "groups" / gid
        if not complete_shard(folder, run["run_id"]):
            continue
        for row in read_json(folder / "rows.json"):
            name = f"{row['site']}{row['layer']}"
            buckets[name, "all"].append(row)
            buckets[name, row["template"]].append(row)
    rng = np.random.default_rng(seed)
    cells, by_ink, verdicts = [], [], {}
    for name in config["names"]:
        pooled = []
        for s in config["seeds"]:
            for template in ["all", *range(len(QUESTIONS["ink"]))]:
                rows = buckets[name, template]
                if rows and all(str(s) in row["L_splice"] for row in rows):
                    cell = _cell(rows, s, n_boot, rng)
                    if template == "all":
                        cell["full_coverage"] = (cell["n_groups"] == expected_groups and
                                                 cell["n_prompts"] == expected_prompts)
                        pooled.append(cell["accepted_splice"])
                        for ink in COLOR_WORDS:
                            ink_rows = [r for r in rows if r["ink"] == ink]
                            if ink_rows:
                                by_ink.append(dict(name=name, seed=s, ink=ink, **_cell(ink_rows, s, n_boot, rng)))
                    cells.append(dict(name=name, seed=s, template=template, **cell))
        verdicts[name] = ("incomplete" if len(pooled) != len(config["seeds"]) else
                          "uninformative" if "uninformative" in pooled else all(pooled))
    pooled_cells = [cell for cell in cells if cell["template"] == "all"]
    complete = (config.get("complete") is True and
                len(pooled_cells) == len(config["names"]) * len(config["seeds"]) and
                all(cell["full_coverage"] for cell in pooled_cells))
    if not complete:
        verdicts = dict.fromkeys(config["names"], "incomplete")
        for cell in pooled_cells:
            cell["accepted_splice"] = "incomplete"
    summary = {"run_id": run["run_id"], "complete": complete,
               "expected_groups": expected_groups, "expected_prompts_per_cell": expected_prompts,
               "rows": cells, "by_ink": by_ink, "accepted_splice": verdicts, "n_boot": n_boot,
               "seed": seed, "seeds": config["seeds"], "sae_sha256": {
                   k: v["sha256"] for k, v in config["sae_spec"]["checkpoints"].items()}}
    (runs / "splice_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                               encoding="utf-8", newline="\n")
    lines = ["# SAE splice recovery", "",
             "Site-a acceptance uses the per-position mean. The pooled-token baseline is secondary.", "",
             "| SAE | Seed | Template | L_clean | L_mean | L_splice | Replay gap | Recovery [95% CI] "
             "| Replay recovery [95% CI] | Replay ratio "
             "| Pooled-token recovery [95% CI] | Accuracy | Verdict |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    if not complete:
        lines[2:2] = ["Truncated run: verdicts are not certifying.", ""]
    for cell in cells:
        primary = _interval(cell["recovery"], cell["ci95"])
        replay = _interval(cell["recovery_replay"], cell["ci95_replay"])
        ratio = "n/a" if cell["replay_ratio"] is None else f"{cell['replay_ratio']:.4f}"
        secondary = _interval(cell["recovery_pooled"], cell["ci95_pooled"]) if "recovery_pooled" in cell else "n/a"
        lines.append("| {name} | {seed} | {template} | {L_clean:.4f} | {L_mean:.4f} | {L_splice:.4f} "
                     "| {gap:.4f} | ".format(**cell) + f"{primary} | {replay} | {ratio} | {secondary} | "
                     f"{cell['clean_accuracy']:.4f} | {cell['accepted_splice']} |")
    lines += ["", "## Pooled verdicts", "", *(f"- {k}: {v}" for k, v in verdicts.items())]
    lines += ["", "## Recovery by ink across templates", "",
              "| SAE | Seed | " + " | ".join(COLOR_WORDS) + " |",
              "| " + " | ".join(["---"] * (2 + len(COLOR_WORDS))) + " |"]
    ink_values = defaultdict(dict)
    for cell in by_ink:
        value = cell["recovery"]
        ink_values[cell["name"], cell["seed"]][cell["ink"]] = "n/a" if value is None else f"{value:.4f}"
    for (name, s), values in ink_values.items():
        lines.append(f"| {name} | {s} | " + " | ".join(values.get(ink, "n/a") for ink in COLOR_WORDS) + " |")
    (runs / "splice_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    for flag in ("data", "sae-root", "output", "revision"):
        run.add_argument("--" + flag, required=True)
    run.add_argument("--names", default="a6,a12,c21,c24")
    run.add_argument("--seeds", default="0,1,2")
    run.add_argument("--max-groups", type=int)
    run.add_argument("--max-batch", type=int, default=32)
    run.add_argument("--model", default="Qwen/Qwen2-VL-7B-Instruct")
    run.add_argument("--device", default="cuda")
    run.add_argument("--dtype", choices=("bfloat16", "float16", "float32"), default="bfloat16")
    run.add_argument("--candidate-batch", type=int, default=8)
    run.add_argument("--seed", type=int, default=20261115)
    report = commands.add_parser("summarize")
    report.add_argument("--runs", required=True)
    report.add_argument("--n-boot", type=int, default=1000)
    report.add_argument("--seed", type=int, default=20261202)
    args = parser.parse_args()
    if args.command == "summarize":
        summarize(args.runs, args.n_boot, args.seed)
        return
    from experiments.visual_binding.collect import backend_from_args

    args.layers = None
    backend = backend_from_args(args, load_dataset(args.data, verify_images=False)["config"]["size"])
    spec = {k: getattr(args, k) for k in ("model", "revision", "dtype", "seed", "device", "layers", "candidate_batch")}
    spec["processor"] = backend.processor_spec()
    splice_run(args.data, args.sae_root, args.output, backend, spec, args.names.split(","),
               list(map(int, args.seeds.split(","))), args.max_groups, args.max_batch, args.device)


if __name__ == "__main__":
    main()
