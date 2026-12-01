"""Compare selection and position-word directions with geometry and projection patches."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from experiments.sae_analysis.sae import TopKSAE

from .analyze_selection import _fmt, bootstrap_median_ci, margins
from .collect import backend_from_args
from .common import atomic_json, file_hash, initialize_run, read_json
from .dataset import SHAPES
from .model import Patch
from .selection_decompose import _candidate_logp
from .selection_pairs import SPLITS, load_pairs
from .selection_sweep import POSITION_WORDS, capture_sites, locate_word

OUTCOMES = ("original", "transfer", "content", "other")


def capture_group(backend, data, group, layers, *, score_baselines):
    images = {}
    for role in ("receiver", "donor"):
        with Image.open(data / group[role]["image"]) as source:
            images[role] = source.convert("RGB")
    queries = {(query["role"], query["template"]): query for query in group["queries"]}
    tokenizer = backend.processor.tokenizer
    left, right = POSITION_WORDS
    for template in (0, 1):
        receiver, donor = queries["receiver", template], queries["donor", template]
        prompts = (
            ("receiver", "receiver", receiver, left),
            ("donor", "donor", donor, right),
            ("donor_same_query", "donor", receiver, left),
        )
        states, baseline = {}, {}
        for role, image_role, query, word in prompts:
            inputs = backend.prepare(images[image_role], [query["question"]])
            ids = inputs["input_ids"][0]
            positions = {"position": locate_word(tokenizer, ids, word), "final": len(ids) - 1}
            states[role] = capture_sites(backend, inputs, layers, positions)
            if role == "receiver":
                receiver_inputs, receiver_positions = inputs, positions
            if score_baselines and role != "donor_same_query":
                scored = backend.score(inputs, list(SHAPES))
                baseline[role] = {"log_probs": scored["log_probs"], "prediction": scored["prediction"],
                                  "correct": scored["prediction"] == query["answer"]}
        yield {"template": template, "R": receiver_inputs, "positions": receiver_positions,
               "states": states, "baseline": baseline}


def fit_direction(dh):
    """Return the unit direction, supported basis, median projection, and numerical rank."""
    dh = np.asarray(dh, dtype=np.float64)
    _, s, vt = np.linalg.svd(dh, full_matrices=False)
    rank = int((s > s[0] * 1e-10).sum()) if s.size and s[0] > 0 else 0
    if rank == 0:
        raise ValueError("Edit matrix has no signal; cannot fit a direction.")
    basis = vt[:min(4, rank)].copy()
    projections = dh @ basis[0]
    mean = projections.mean()
    median = float(np.median(projections))
    if mean < 0 or (mean == 0 and median < 0):
        basis[0] *= -1
        median = -median
    return basis[0], basis, median, rank


def principal_cosines(a, b):
    return np.linalg.svd(a @ b.T, compute_uv=False).clip(0, 1)


def _direction_sites(final, early):
    return {f"F{final}": ("final", final), f"P{final}": ("position", final),
            f"P{early}": ("position", early)}


def _random_units(rng, n, d):
    vectors = rng.standard_normal((n, d))
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


@torch.no_grad()
def _sae_alignment(specs, h_r, h_d, directions, device):
    alignment = []
    for spec in specs:
        sae = TopKSAE.from_checkpoint(spec["path"])
        if sae.d != h_r.shape[1]:
            raise ValueError(f"SAE {spec['path']} has input dimension {sae.d}, expected {h_r.shape[1]}.")
        sae = sae.to(device=device, dtype=torch.float32).eval()
        dz = sae.encode_raw(h_d.to(device)) - sae.encode_raw(h_r.to(device))
        scores = (dz.abs().mean(dim=0) * sae.W_dec.norm(dim=0)).cpu().numpy()
        ranking = np.argsort(-scores, kind="stable")
        ranks = np.empty_like(ranking)
        ranks[ranking] = np.arange(1, len(ranking) + 1)
        decoder = sae.W_dec.double().cpu().numpy()
        decoder /= np.linalg.norm(decoder, axis=0, keepdims=True)
        metrics = {}
        for name, u in directions.items():
            cosines = u @ decoder
            latent = np.abs(cosines).argmax()
            metrics[name] = {"max_abs_cos": float(abs(cosines[latent])), "argmax_latent": int(latent),
                             "decomposition_rank": int(ranks[latent]),
                             "top_ranked_latent": int(ranking[0]),
                             "top_ranked_cos": float(cosines[ranking[0]])}
        alignment.append({**spec, "directions": metrics})
    return alignment


def fit_comparison(dev_rows, final, early, seed, sae_specs, device):
    if not dev_rows:
        raise ValueError("The selection split contains no rows.")
    f, p, e = f"F{final}", f"P{final}", f"P{early}"
    sites = _direction_sites(final, early)
    same = f"{f}same"
    sites[same] = sites[f]
    directions, bases, medians, ranks = {}, {}, {}, {}
    for name, site in sites.items():
        donor = "donor_same_query" if name == same else "donor"
        h_r = torch.cat([row["receiver"][site] for row in dev_rows])
        h_d = torch.cat([row[donor][site] for row in dev_rows])
        dh = (h_d.double() - h_r.double()).numpy()
        try:
            directions[name], bases[name], medians[name], ranks[name] = fit_direction(dh)
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from exc
        if name == f:
            final_receiver, final_donor, final_edits = h_r.float(), h_d.float(), dh

    medians[f"{f}p"] = float(np.median(final_edits @ directions[p]))
    random = _random_units(np.random.default_rng(seed), 100, final_edits.shape[1])
    geometry = {
        "cosines": {f"{a}/{b}": float(directions[a] @ directions[b])
                    for a, b in combinations(sites, 2)},
        "principal_angle_cosines": {f"{a}/{b}": principal_cosines(bases[a], bases[b]).tolist()
                                    for a, b in combinations((f, p, e), 2)},
        "random_mean_abs_cos": float(np.abs(random @ directions[f]).mean()),
    }
    if sae_specs:
        geometry["sae_alignment"] = _sae_alignment(
            sae_specs, final_receiver, final_donor, {f: directions[f], p: directions[p]}, device)
    return {"n_rows": len(dev_rows), "directions": {name: u.tolist() for name, u in directions.items()},
            "bases": {name: basis.tolist() for name, basis in bases.items()},
            "c": medians, "ranks": ranks, "geometry": geometry}


def edits_for(dh_final, dh_early, dh_same, fit, final, early, seed):
    """Yield the name, site, layer, coefficient and additive edit for each patch."""
    f, p, e = f"F{final}", f"P{final}", f"P{early}"
    prefix = f"p{early}_"
    directions = {name: dh_final.new_tensor(fit["directions"][name]) for name in (f, p, e)}

    def projection(name, site, layer, dh, u):
        coefficient = (dh @ u).item()
        return name, site, layer, coefficient, coefficient * u.unsqueeze(0)

    yield "raw", "final", final, None, dh_final
    projected_final = projection(f"proj_{f}", "final", final, dh_final, directions[f])
    yield projected_final
    for name in (p, e):
        yield projection(f"proj_{name}", "final", final, dh_final, directions[name])
    for name, key in ((f, f), (p, f"{f}p")):
        coefficient = fit["c"][key]
        yield f"const_{name}", "final", final, coefficient, coefficient * directions[name].unsqueeze(0)
    matched_norm = projected_final[-1].norm().item()
    for r in range(5):
        q = dh_final.new_tensor(_random_units(np.random.default_rng([seed, r]), 1, dh_final.shape[1]))
        coefficient = (dh_final @ q.T).item()
        edit = np.copysign(matched_norm, coefficient) * (q / q.norm())
        yield f"rand1_r{r}", "final", final, coefficient, edit
    yield projection(f"proj_{f}_samequery", "final", final, dh_same, directions[f])
    yield "raw_samequery", "final", final, None, dh_same
    yield f"{prefix}raw", "position", early, None, dh_early
    for name in (e, f, p):
        yield projection(f"{prefix}proj_{name}", "position", early, dh_early, directions[name])


def compare(data, output, backend, model_spec, split="test", select_split="dev", sae_paths=(),
            groups_limit=None, seed=20261130, final=21, early=12) -> str:
    data, output = Path(data), Path(output)
    layers = sorted({early, final})
    depth = len(backend.model.model.language_model.layers)
    if len(layers) != 2 or any(layer not in range(depth) for layer in layers):
        raise ValueError("Expected distinct, valid zero-based language-model block indices.")
    if split not in SPLITS or select_split not in SPLITS:
        raise ValueError("Invalid evaluation or selection split.")
    if groups_limit is not None and groups_limit < 1:
        raise ValueError("groups_limit must be positive.")
    manifest = load_pairs(data)
    sae_specs = [{"path": str(path), "sha256": file_hash(path)} for path in sae_paths]
    config = {"dataset_id": manifest["dataset_id"], "model": model_spec, "split": split,
              "select_split": select_split, "sae": sae_specs, "groups_limit": groups_limit,
              "seed": seed, "final": final, "early": early}
    fit_path = output / "fit.json"
    fit = read_json(fit_path) if fit_path.exists() else None
    if fit is not None and fit.get("config") != config:
        raise ValueError("Existing fit has a different configuration.")
    run_id = initialize_run(output, config)
    if fit is None:
        select_groups = [group for group in manifest["groups"] if group["split"] == select_split]
        sites = tuple(_direction_sites(final, early).values())
        dev_rows = [{role: {site: states[site].cpu() for site in sites}
                     for role, states in state["states"].items()}
                    for group in select_groups[:groups_limit]
                    for state in capture_group(backend, data, group, layers, score_baselines=False)]
        fit = fit_comparison(dev_rows, final, early, seed, sae_specs, backend.device)
        atomic_json(fit_path, {**fit, "config": config})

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
            states = state["states"]
            receiver = {site: h.float() for site, h in states["receiver"].items()}
            final_site, early_site = ("final", final), ("position", early)
            dh_final = states["donor"][final_site].float() - receiver[final_site]
            dh_early = states["donor"][early_site].float() - receiver[early_site]
            dh_same = states["donor_same_query"][final_site].float() - receiver[final_site]
            for name, site, layer, coefficient, edit in edits_for(dh_final, dh_early, dh_same,
                                                                  fit, final, early, seed):
                scored = backend.score(state["R"], list(SHAPES),
                                       patch=Patch(layer, receiver[site, layer] + edit),
                                       patch_position=state["positions"][site])
                log_probs, prediction = scored["log_probs"], scored["prediction"]
                logp = _candidate_logp(candidates, log_probs)
                m_sel, m_cont = margins(logp)
                rows.append({"group_id": group_id, "split": split, "template": template, "name": name,
                             "site": site, "layer": layer, "edit_norm": edit.norm().item(),
                             "coefficient": coefficient, "logp": logp, "log_probs": log_probs,
                             "prediction": prediction, "outcome": outcomes.get(prediction, "other"),
                             "d_sel": m_sel - base_sel, "d_cont": m_cont - base_cont})
        atomic_json(target, {"run_id": run_id, "group_id": group_id, "split": split,
                             "candidates": candidates, "baselines": baselines, "rows": rows})
    return run_id


def summarize(output, n_boot=1000, seed=0) -> dict:
    output = Path(output)
    run_id = read_json(output / "run.json")["run_id"]
    fit = read_json(output / "fit.json")
    group_values = defaultdict(lambda: defaultdict(list))
    outcomes = defaultdict(Counter)
    raw_names = {}
    n_files_skipped = 0
    for path in sorted((output / "groups").glob("*.json")):
        group = read_json(path)
        if group.get("run_id") != run_id:
            n_files_skipped += 1
            continue
        included = {int(template) for template, baseline in group["baselines"].items()
                    if baseline["receiver"]["correct"] and baseline["donor"]["correct"]}
        for row in group["rows"]:
            name = row["name"]
            per_group = group_values[name]
            raw_names[name] = "raw" if row["site"] == "final" else f"p{row['layer']}_raw"
            if row["template"] in included:
                per_group[group["group_id"]].append(row["d_sel"])
                outcomes[name][row["outcome"]] += 1

    edits = {}
    for name, per_group in group_values.items():
        values = [float(np.mean(shifts)) for shifts in per_group.values()]
        edits[name] = {"median_d_sel": float(np.median(values)) if values else None,
                       "ci_d_sel": list(bootstrap_median_ci(values, n_boot, seed)),
                       "n_groups": len(values), "outcomes": {label: outcomes[name][label] for label in OUTCOMES}}
    for name, result in edits.items():
        median = result["median_d_sel"]
        raw = edits[raw_names[name]]["median_d_sel"]
        result["fraction_of_raw"] = median / raw if raw and median is not None else None
    summary = {"run_id": run_id, "n_files_skipped": n_files_skipped, "n_boot": n_boot, "seed": seed,
               "geometry": fit["geometry"], "edits": edits}
    atomic_json(output / "summary.json", summary)
    (output / "summary.md").write_text(summary_markdown(summary), encoding="utf-8")
    return summary


def summary_markdown(summary):
    geometry = summary["geometry"]
    lines = ["# Selection and position-word directions", "", "## Geometry on the fit split", "",
             "| Measure | Comparison | Value |", "|---|---|---|"]
    for pair, cosine in geometry["cosines"].items():
        lines.append(f"| Direction cosine | {pair} | {cosine:.3f} |")
    for pair, cosines in geometry["principal_angle_cosines"].items():
        values = ", ".join(f"{value:.3f}" for value in cosines)
        lines.append(f"| Principal-angle cosines | {pair} | {values} |")
    random = geometry["random_mean_abs_cos"]
    lines.append(f"| Mean absolute cosine | Final direction vs. 100 random unit vectors | {random:.3f} |")
    for sae in geometry.get("sae_alignment", []):
        path = sae["path"].replace("|", "&#124;")
        for name, result in sae["directions"].items():
            lines.append(f"| SAE decoder alignment | {name}, `{path}` | "
                         f"Max absolute cosine {result['max_abs_cos']:.3f} "
                         f"(latent {result['argmax_latent']}, decomposition rank {result['decomposition_rank']}); "
                         f"top-ranked cosine {result['top_ranked_cos']:.3f} (latent {result['top_ranked_latent']}) |")
    lines.extend(["", "## Projection patches on the evaluation split", "",
                  "Margins and outcome counts include templates with correct receiver and donor baselines.",
                  "Other predictions include the donor's left object.", "",
                  "| Edit | Median selection shift [95% CI] | Fraction of raw | " + " | ".join(OUTCOMES) + " |",
                  "|---|---:|---:|" + "---:|" * len(OUTCOMES)])
    for name, result in summary["edits"].items():
        shift = _fmt(result["median_d_sel"], result["ci_d_sel"])
        fraction = result["fraction_of_raw"]
        fraction_text = "n/a" if fraction is None else f"{fraction:.3f}"
        counts = " | ".join(str(result["outcomes"][label]) for label in OUTCOMES)
        lines.append(f"| `{name}` | {shift} | {fraction_text} | {counts} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", choices=SPLITS, default="test")
    parser.add_argument("--select-split", choices=SPLITS, default="dev")
    parser.add_argument("--sae-checkpoints", nargs="*", default=[])
    parser.add_argument("--groups-limit", type=int)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--model", default="Qwen/Qwen2-VL-7B-Instruct")
    parser.add_argument("--revision", required=True, help="Immutable Hugging Face commit SHA")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--candidate-batch", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--layers-final", type=int, default=21)
    parser.add_argument("--layer-position-early", type=int, default=12)
    args = parser.parse_args(argv)
    args.layers = sorted({args.layers_final, args.layer_position_early})
    manifest = load_pairs(args.data)
    backend = backend_from_args(args, manifest["config"]["size"])
    model_spec = {"name": args.model, "revision": args.revision, "device": args.device,
                  "dtype": args.dtype, "candidate_batch": args.candidate_batch, "seed": args.seed}
    compare(args.data, args.output, backend, model_spec, split=args.split, select_split=args.select_split,
            sae_paths=args.sae_checkpoints, groups_limit=args.groups_limit, seed=args.seed,
            final=args.layers_final, early=args.layer_position_early)
    summarize(args.output, n_boot=args.bootstrap, seed=args.seed)
    print(Path(args.output) / "summary.json")


if __name__ == "__main__":
    main()
