"""Test how a swapped position-word state changes final-token selection."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager, nullcontext
from pathlib import Path

import numpy as np

from .analyze_selection import _fmt, bootstrap_median_ci, margins
from .collect import backend_from_args
from .common import atomic_json, initialize_run, read_json
from .dataset import SHAPES
from .model import Patch
from .selection_decompose import _candidate_logp
from .selection_direction_compare import OUTCOMES, capture_group, fit_direction
from .selection_pairs import SPLITS, load_pairs


SUBLAYERS = {"attn": "self_attn", "mlp": "mlp"}


@contextmanager
def freeze_hooks(backend, layers_after, position, clean):
    """Use clean outputs for the supplied sublayers at the same token in every batch row."""
    blocks = backend.model.model.language_model.layers

    def replace(kind, value):
        def hook(module, args, output):
            states = (output[0] if kind == "attn" else output).clone()
            states[:, position, :] = value.to(states)
            return (states, *output[1:]) if kind == "attn" else states
        return hook

    with ExitStack() as handles:
        for layer in layers_after:
            for kind, attribute in SUBLAYERS.items():
                if (kind, layer) in clean:
                    sublayer = getattr(blocks[layer], attribute)
                    handles.enter_context(sublayer.register_forward_hook(replace(kind, clean[kind, layer])))
        yield


def capture_sublayers(backend, inputs, layers, position):
    """Capture attention and MLP outputs at one token of the clean receiver prompt."""
    blocks = backend.model.model.language_model.layers
    saved = {}

    def capture(kind, layer):
        def hook(module, args, output):
            states = output[0] if kind == "attn" else output
            saved[kind, layer] = states[0, position, :].detach().clone()
        return hook

    with ExitStack() as handles:
        for layer in layers:
            for kind, attribute in SUBLAYERS.items():
                sublayer = getattr(blocks[layer], attribute)
                handles.enter_context(sublayer.register_forward_hook(capture(kind, layer)))
        backend.forward(inputs, logit_start=-1)
    return saved


def conditions_for(receiver_final, receiver_position, donor_final, donor_position, direction):
    """Yield the condition name, replacement residual, and sublayer kind to freeze."""
    swap_edit = donor_position - receiver_final
    parallel = (swap_edit @ direction) * direction.unsqueeze(0)
    yield "raw", donor_final, None
    yield "swap_donor", donor_position, None
    yield "swap_self", receiver_position, None
    yield "add_dP", receiver_final + (donor_position - receiver_position), None
    yield "swap_donor_par", receiver_final + parallel, None
    yield "swap_donor_perp", receiver_final + (swap_edit - parallel), None
    yield "swap_donor_attnfreeze", donor_position, "attn"
    yield "swap_donor_mlpfreeze", donor_position, "mlp"
    yield "raw_attnfreeze", donor_final, "attn"
    yield "raw_mlpfreeze", donor_final, "mlp"


def _fit(data, backend, groups, layers, config):
    edits = {layer: [] for layer in layers}
    for group in groups:
        for state in capture_group(backend, data, group, layers, score_baselines=False):
            receiver, donor = (state["states"][role] for role in ("receiver", "donor"))
            for layer in layers:
                site = ("final", layer)
                edits[layer].append((donor[site].cpu().double() - receiver[site].cpu().double()).numpy())
    if not edits[layers[0]]:
        raise ValueError("The selection split contains no rows.")
    directions, ranks = {}, {}
    for layer in layers:
        try:
            direction, _, _, rank = fit_direction(np.concatenate(edits[layer]))
        except ValueError as exc:
            raise ValueError(f"Layer {layer}: {exc}") from exc
        directions[str(layer)], ranks[str(layer)] = direction.tolist(), rank
    return {"config": config, "directions": directions, "ranks": ranks, "n_rows": len(edits[layers[0]])}


def evaluate(data, output, backend, model_spec, split="test", select_split="dev",
             layers=(12, 18, 21), groups_limit=None, seed=20261130) -> str:
    data, output = Path(data), Path(output)
    layers = sorted(set(layers))
    depth = len(backend.model.model.language_model.layers)
    if not layers or any(layer not in range(depth) for layer in layers):
        raise ValueError("Expected valid zero-based language-model block indices.")
    if split not in SPLITS or select_split not in SPLITS:
        raise ValueError("Invalid evaluation or selection split.")
    if groups_limit is not None and groups_limit < 1:
        raise ValueError("groups_limit must be positive.")

    manifest = load_pairs(data)
    config = {"dataset_id": manifest["dataset_id"], "model": model_spec, "split": split,
              "select_split": select_split, "layers": layers, "groups_limit": groups_limit,
              "seed": seed}
    fit_path = output / "fit.json"
    fit = read_json(fit_path) if fit_path.exists() else None
    if fit is not None and fit.get("config") != config:
        raise ValueError("Existing fit has a different configuration.")
    run_id = initialize_run(output, config)
    if fit is None:
        select_groups = [group for group in manifest["groups"] if group["split"] == select_split]
        fit = _fit(data, backend, select_groups[:groups_limit], layers, config)
        atomic_json(fit_path, fit)

    eval_groups = [group for group in manifest["groups"] if group["split"] == split]
    for group in eval_groups[:groups_limit]:
        group_id = group["group_id"]
        target = output / "groups" / f"{group_id}.json"
        if target.exists():
            if read_json(target).get("run_id") == run_id:
                continue
            raise ValueError(f"Mismatched group file: {target}")

        candidates = group["candidates"]
        outcomes = {candidates[label]: label for label in OUTCOMES if label != "other"}
        baselines, rows = {}, []
        for state in capture_group(backend, data, group, layers, score_baselines=True):
            template, baseline = state["template"], state["baseline"]
            baselines[str(template)] = baseline
            base_sel, base_cont = margins(_candidate_logp(candidates, baseline["receiver"]["log_probs"]))
            final = state["positions"]["final"]
            clean = capture_sublayers(backend, state["R"], range(layers[0] + 1, depth), final)
            clean_by_kind = {kind: {key: value for key, value in clean.items() if key[0] == kind}
                             for kind in SUBLAYERS}
            receiver, donor = (state["states"][role] for role in ("receiver", "donor"))
            for layer in layers:
                receiver_final = receiver["final", layer].float()
                direction = receiver_final.new_tensor(fit["directions"][str(layer)])
                for name, h_new, kind in conditions_for(
                    receiver_final, receiver["position", layer].float(),
                    donor["final", layer].float(), donor["position", layer].float(), direction,
                ):
                    edit = h_new - receiver_final
                    freeze = (freeze_hooks(backend, range(layer + 1, depth), final, clean_by_kind[kind])
                              if kind else nullcontext())
                    with freeze:
                        scored = backend.score(state["R"], list(SHAPES), patch=Patch(layer, h_new),
                                               patch_position=final)
                    log_probs, prediction = scored["log_probs"], scored["prediction"]
                    logp = _candidate_logp(candidates, log_probs)
                    m_sel, m_cont = margins(logp)
                    rows.append({"group_id": group_id, "split": split, "template": template, "layer": layer,
                                 "name": name, "edit_norm": edit.norm().item(), "coef_u": (edit @ direction).item(),
                                 "logp": logp, "log_probs": log_probs, "prediction": prediction,
                                 "outcome": outcomes.get(prediction, "other"),
                                 "d_sel": m_sel - base_sel, "d_cont": m_cont - base_cont})
        atomic_json(target, {"run_id": run_id, "group_id": group_id, "split": split,
                             "candidates": candidates, "baselines": baselines, "rows": rows})
    return run_id


def _ratio(numerator, denominator):
    return numerator / denominator if denominator and numerator is not None else None


def summarize(output, n_boot=1000, seed=0) -> dict:
    output = Path(output)
    run_id = read_json(output / "run.json")["run_id"]
    group_values = defaultdict(lambda: defaultdict(list))
    outcomes = defaultdict(Counter)
    n_files_skipped = 0
    for path in sorted((output / "groups").glob("*.json")):
        group = read_json(path)
        if group.get("run_id") != run_id:
            n_files_skipped += 1
            continue
        included = {int(template) for template, baseline in group["baselines"].items()
                    if baseline["receiver"]["correct"] and baseline["donor"]["correct"]}
        for row in group["rows"]:
            key = (row["layer"], row["name"])
            per_group = group_values[key]
            if row["template"] in included:
                per_group[group["group_id"]].append((row["d_sel"], row["coef_u"]))
                outcomes[key][row["outcome"]] += 1

    layers = {}
    for (layer, name), per_group in group_values.items():
        result = {"n_groups": len(per_group),
                  "outcomes": {label: outcomes[layer, name][label] for label in OUTCOMES}}
        means = [np.mean(rows, axis=0) for rows in per_group.values()]
        for index, metric in enumerate(("d_sel", "coef_u")):
            values = [mean[index] for mean in means]
            result[f"median_{metric}"] = float(np.median(values)) if values else None
            result[f"ci_{metric}"] = list(bootstrap_median_ci(values, n_boot, seed))
        layers.setdefault(str(layer), {})[name] = result
    for edits in layers.values():
        for result in edits.values():
            median = result["median_d_sel"]
            result["fraction_of_swap_donor"] = _ratio(median, edits["swap_donor"]["median_d_sel"])
            result["fraction_of_raw"] = _ratio(median, edits["raw"]["median_d_sel"])
            result["coef_u_ratio_to_raw"] = _ratio(result["median_coef_u"], edits["raw"]["median_coef_u"])

    summary = {"run_id": run_id, "n_files_skipped": n_files_skipped, "n_boot": n_boot,
               "seed": seed, "layers": layers}
    atomic_json(output / "summary.json", summary)
    (output / "summary.md").write_text(summary_markdown(summary), encoding="utf-8")
    return summary


def summary_markdown(summary):
    lines = ["# Swapped-site mechanism", "",
             "Only templates with correct receiver and donor baselines contribute to the summary.",
             "Selection shifts and direction coefficients are averaged within each group before taking medians.",
             "The intervals use a group bootstrap. Ratios compare medians within the same layer.",
             "Other predictions include the donor's left object.", ""]
    columns = ["Condition", "Groups", "Median selection shift [95% CI]", "Fraction of swap donor",
               "Fraction of raw", "Median direction coefficient [95% CI]", "Coefficient ratio to raw",
               *OUTCOMES]
    for layer in sorted(summary["layers"], key=int):
        lines.extend([f"## Layer {layer}", "", "| " + " | ".join(columns) + " |",
                      "|---|" + "---:|" * (len(columns) - 1)])
        for name, result in summary["layers"][layer].items():
            swap, raw, coef = ("n/a" if result[key] is None else f"{result[key]:.3f}"
                               for key in ("fraction_of_swap_donor", "fraction_of_raw", "coef_u_ratio_to_raw"))
            shift = _fmt(result["median_d_sel"], result["ci_d_sel"])
            coefficient = _fmt(result["median_coef_u"], result["ci_coef_u"])
            counts = " | ".join(str(result["outcomes"][label]) for label in OUTCOMES)
            lines.append(f"| `{name}` | {result['n_groups']} | {shift} | {swap} | {raw} | "
                         f"{coefficient} | {coef} | {counts} |")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", choices=SPLITS, default="test")
    parser.add_argument("--select-split", choices=SPLITS, default="dev")
    parser.add_argument("--layers", default="12,18,21", help="Comma-separated zero-based block indices")
    parser.add_argument("--groups-limit", type=int)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--model", default="Qwen/Qwen2-VL-7B-Instruct")
    parser.add_argument("--revision", required=True, help="Immutable Hugging Face commit SHA")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--candidate-batch", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args(argv)
    try:
        args.layers = sorted({int(layer) for layer in args.layers.split(",")})
    except ValueError:
        parser.error("--layers must contain comma-separated integer block indices")
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")
    manifest = load_pairs(args.data)
    backend = backend_from_args(args, manifest["config"]["size"])
    model_spec = {"name": args.model, "revision": args.revision, "device": args.device,
                  "dtype": args.dtype, "candidate_batch": args.candidate_batch, "seed": args.seed}
    evaluate(args.data, args.output, backend, model_spec, split=args.split, select_split=args.select_split,
             layers=args.layers, groups_limit=args.groups_limit, seed=args.seed)
    summarize(args.output, n_boot=args.bootstrap, seed=args.seed)
    print(Path(args.output) / "summary.json")


if __name__ == "__main__":
    main()
