"""Q1 phase B: decompose the donor-receiver residual difference and test each part as an edit."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from experiments.sae_analysis.sae import TopKSAE

from .analyze_selection import bootstrap_median_ci, margins
from .collect import backend_from_args
from .common import atomic_json, file_hash, initialize_run, read_json
from .dataset import SHAPES
from .model import Patch
from .selection_pairs import SPLITS, load_pairs
from .selection_sweep import POSITION_WORDS, SITES, capture_sites, locate_word, parse_list


def group_states(backend, data, group, site, layer) -> list[dict]:
    images = {}
    for role in ("receiver", "donor"):
        with Image.open(Path(data) / group[role]["image"]) as source:
            images[role] = source.convert("RGB")
    queries = {(query["role"], query["template"]): query for query in group["queries"]}
    tokenizer = backend.processor.tokenizer
    rows = []
    for template in (0, 1):
        prompts, positions, states, baseline = {}, {}, {}, {}
        for role, word in zip(("receiver", "donor"), POSITION_WORDS):
            query = queries[role, template]
            inputs = backend.prepare(images[role], [query["question"]])
            ids = inputs["input_ids"][0]
            sites = {"position": locate_word(tokenizer, ids, word), "final": len(ids) - 1}
            prompts[role] = inputs
            positions[role] = sites[site]
            states[role] = capture_sites(backend, inputs, [layer], sites)[site, layer].float()
            scored = backend.score(inputs, list(SHAPES))
            baseline[role] = {"log_probs": scored["log_probs"], "prediction": scored["prediction"],
                              "correct": scored["prediction"] == query["answer"]}
        rows.append({"template": template, "R": prompts["receiver"], "pos": positions["receiver"],
                     "h_r": states["receiver"], "h_d": states["donor"], "baseline": baseline})
    return rows


@torch.no_grad()
def fit_selection(dev_rows, saes, ks, n_random, seed, sae_paths=None) -> dict:
    if not dev_rows:
        raise ValueError("The selection split contains no rows.")
    h_r = torch.cat([row["h_r"] for row in dev_rows]).float()
    h_d = torch.cat([row["h_d"] for row in dev_rows]).float()
    dh = (h_d - h_r).cpu().numpy().astype(np.float64)
    k_max = max(ks)
    _, _, vt = np.linalg.svd(dh, full_matrices=False)
    # The uncentered basis retains the mean edit direction in the fit.
    pca = vt[:k_max]
    rankings = []
    for i, sae in enumerate(saes):
        device = sae.W_dec.device
        dz = sae.encode_raw(h_d.to(device)) - sae.encode_raw(h_r.to(device))
        scores = (dz.abs().mean(dim=0) * sae.W_dec.norm(dim=0)).cpu().numpy()
        ranking = np.argsort(-scores, kind="stable")[:k_max]
        path = None if sae_paths is None else str(sae_paths[i])
        rankings.append({"path": path, "sha256": None if path is None else file_hash(path),
                         "ranking": ranking.tolist(), "scores_top": scores[ranking].tolist()})
    return {"n_rows": dh.shape[0], "d": dh.shape[1], "pca": "uncentered_svd",
            "pca_components": pca.tolist(), "pca_rank": len(pca), "sae": rankings,
            "ks": list(ks), "n_random": n_random, "seed": seed}


@torch.no_grad()
def edits_for(h_r, h_d, fit, saes, ks, n_random) -> list[tuple[dict, torch.Tensor]]:
    h_r, h_d = h_r.float(), h_d.float()
    dh = h_d - h_r
    dh_norm = dh.norm()
    edits = []

    def add(name, family, edit, *, k=None, sae=None, random_seed=None, match_norm=False):
        meta = {"name": name, "family": family, "k": k, "sae": sae, "random_seed": random_seed,
                "norm_matched": False}
        edits.append((meta, edit))
        if match_norm:
            norm = edit.norm()
            matched = edit * (dh_norm / norm) if norm.item() else torch.zeros_like(edit)
            edits.append(({**meta, "name": f"{name}_nm", "norm_matched": True}, matched))

    add("raw", "raw", dh)
    for i, sae in enumerate(saes):
        dz = sae.encode_raw(h_d) - sae.encode_raw(h_r)
        decoded = (dz @ sae.W_dec.T) * sae.scale
        add(f"sae_decoded[s{i}]", "sae_decoded", decoded, sae=i)
        ranking = fit["sae"][i]["ranking"]
        for k in ks:
            indices = ranking[:k]
            masked = torch.zeros_like(dz)
            masked[:, indices] = dz[:, indices]
            edit = (masked @ sae.W_dec.T) * sae.scale
            add(f"sae_topk_k{k}[s{i}]", "sae_topk", edit, k=k, sae=i, match_norm=True)

    pca = dh.new_tensor(fit["pca_components"])
    for k in ks:
        p = pca[:k]
        add(f"pca_k{k}", "pca", (dh @ p.T) @ p, k=k, match_norm=True)

    for k in ks:
        for r in range(n_random):
            rng = np.random.default_rng([fit["seed"], k, r])
            q, _ = np.linalg.qr(rng.standard_normal((fit["d"], k)))
            q = dh.new_tensor(q)
            add(f"random_k{k}_r{r}", "random", (dh @ q) @ q.T, k=k, random_seed=r,
                match_norm=True)
    return edits


def _candidate_logp(candidates, log_probs):
    by_shape = dict(zip(SHAPES, log_probs))
    return {label: by_shape[shape] for label, shape in candidates.items()}


def decompose(data, output, backend, model_spec, site, layer, split, select_split, sae_paths,
              ks=(1, 4, 16, 64), n_random=5, seed=20261130, groups_limit=None) -> str:
    data, output = Path(data), Path(output)
    ks = list(ks)
    sae_paths = [str(path) for path in sae_paths]
    if site not in SITES:
        raise ValueError("Invalid patch site.")
    if layer not in range(len(backend.model.model.language_model.layers)):
        raise ValueError("Invalid zero-based language-model block index.")
    if split not in SPLITS or select_split not in SPLITS:
        raise ValueError("Invalid evaluation or selection split.")
    if not ks or any(k < 1 for k in ks):
        raise ValueError("ks must contain positive edit budgets.")
    if n_random < 1:
        raise ValueError("n_random must be positive.")
    hidden_size = backend.model.config.text_config.hidden_size
    if max(ks) > hidden_size:
        raise ValueError(f"ks must not exceed the hidden size {hidden_size}.")
    saes = []
    for path in sae_paths:
        sae = TopKSAE.from_checkpoint(path)
        if sae.d != hidden_size:
            raise ValueError(f"SAE {path} has input dimension {sae.d}, expected {hidden_size}.")
        saes.append(sae.to(device=backend.device, dtype=torch.float32).eval())

    manifest = load_pairs(data)
    sae_specs = [{"path": path, "sha256": file_hash(path)} for path in sae_paths]
    selection_spec = {"ks": ks, "n_random": n_random, "seed": seed, "select_split": select_split,
                      "site": site, "layer": layer}
    config = {**selection_spec, "dataset_id": manifest["dataset_id"], "model": model_spec,
              "split": split, "sae": sae_specs, "groups_limit": groups_limit}
    selection_path = output / "selection.json"
    fit = None
    if selection_path.exists():
        fit = read_json(selection_path)
        if (any(fit.get(key) != value for key, value in selection_spec.items())
                or [sae["sha256"] for sae in fit["sae"]] != [sae["sha256"] for sae in sae_specs]):
            raise ValueError("Existing selection has a different configuration.")

    run_id = initialize_run(output, config)
    if fit is None:
        select_groups = [group for group in manifest["groups"] if group["split"] == select_split]
        # Retain only the residuals for fitting, so prompts do not accumulate on the device.
        dev_rows = [{"h_r": row["h_r"], "h_d": row["h_d"]}
                    for group in select_groups[:groups_limit]
                    for row in group_states(backend, data, group, site, layer)]
        fit = fit_selection(dev_rows, saes, ks, n_random, seed, sae_paths)
        fit.update(selection_spec)
        atomic_json(selection_path, fit)

    eval_groups = [group for group in manifest["groups"] if group["split"] == split]
    shapes = list(SHAPES)
    for group in eval_groups[:groups_limit]:
        group_id = group["group_id"]
        target = output / "groups" / f"{group_id}.json"
        if target.exists():
            if read_json(target).get("run_id") == run_id:
                continue
            raise ValueError(f"Mismatched group file: {target}")

        candidates = group["candidates"]
        outcomes = {shape: label for label, shape in candidates.items()}
        baselines, rows = {}, []
        for state in group_states(backend, data, group, site, layer):
            template = state["template"]
            baseline = state["baseline"]
            baselines[str(template)] = baseline
            base_sel, base_cont = margins(_candidate_logp(candidates, baseline["receiver"]["log_probs"]))
            h_r, h_d = state["h_r"], state["h_d"]
            dh_norm = (h_d - h_r).norm().item()
            for meta, edit in edits_for(h_r, h_d, fit, saes, ks, n_random):
                scored = backend.score(state["R"], shapes, patch=Patch(layer, h_r + edit),
                                       patch_position=state["pos"])
                log_probs, prediction = scored["log_probs"], scored["prediction"]
                logp = _candidate_logp(candidates, log_probs)
                m_sel, m_cont = margins(logp)
                rows.append({"group_id": group_id, "split": split, "template": template, **meta,
                             "edit_norm": edit.norm().item(), "dh_norm": dh_norm, "logp": logp,
                             "log_probs": log_probs, "prediction": prediction,
                             "outcome": outcomes.get(prediction, "other"),
                             "d_sel": m_sel - base_sel, "d_cont": m_cont - base_cont})
        atomic_json(target, {"run_id": run_id, "group_id": group_id, "split": split,
                             "candidates": candidates, "baselines": baselines, "rows": rows})
    return run_id


def summarize(output, n_boot=1000, seed=0) -> dict:
    output = Path(output)
    run_id = read_json(output / "run.json")["run_id"]
    group_values = defaultdict(lambda: defaultdict(list))
    sae_indices = {}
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
            sae_indices[name] = row["sae"]
            per_group = group_values[name]
            if row["template"] in included:
                per_group[group["group_id"]].append(row["d_sel"])

    edits = {}
    for name, per_group in group_values.items():
        values = [float(np.mean(shifts)) for shifts in per_group.values()]
        edits[name] = {"median_d_sel": float(np.median(values)) if values else None,
                       "ci_d_sel": list(bootstrap_median_ci(values, n_boot, seed)),
                       "n_groups": len(values)}
    median_raw = edits.get("raw", {}).get("median_d_sel")
    per_sae = defaultdict(dict)
    for name, result in edits.items():
        median = result["median_d_sel"]
        result["fraction_of_raw"] = median / median_raw if median_raw and median is not None else None
        sae = sae_indices[name]
        if sae is not None:
            per_sae[str(sae)][name] = result
    summary = {"run_id": run_id, "n_files_skipped": n_files_skipped,
               "n_boot": n_boot, "seed": seed, "edits": edits, "per_sae": dict(per_sae)}
    atomic_json(output / "summary.json", summary)
    return summary


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--site", choices=SITES, required=True)
    parser.add_argument("--layer", type=int, required=True)
    parser.add_argument("--split", choices=SPLITS, default="test")
    parser.add_argument("--select-split", choices=SPLITS, default="dev")
    parser.add_argument("--sae-checkpoints", nargs="+", required=True)
    parser.add_argument("--ks", default="1,4,16,64", type=lambda text: parse_list(text, int))
    parser.add_argument("--n-random", type=int, default=5)
    parser.add_argument("--groups-limit", type=int)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--model", default="Qwen/Qwen2-VL-7B-Instruct")
    parser.add_argument("--revision", required=True, help="Immutable Hugging Face commit SHA")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("float32", "bfloat16", "float16"), default="bfloat16")
    parser.add_argument("--candidate-batch", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args(argv)
    args.layers = [args.layer]
    manifest = load_pairs(args.data)
    backend = backend_from_args(args, manifest["config"]["size"])
    model_spec = {"name": args.model, "revision": args.revision, "device": args.device,
                  "dtype": args.dtype, "candidate_batch": args.candidate_batch, "seed": args.seed}
    decompose(args.data, args.output, backend, model_spec, args.site, args.layer,
              args.split, args.select_split, args.sae_checkpoints, ks=args.ks,
              n_random=args.n_random, seed=args.seed, groups_limit=args.groups_limit)
    summarize(args.output, n_boot=args.bootstrap, seed=args.seed)
    print(Path(args.output) / "summary.json")


if __name__ == "__main__":
    main()
