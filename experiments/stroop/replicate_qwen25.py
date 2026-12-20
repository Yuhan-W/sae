"""Compact Qwen2.5 replication and paired OOD transfer of frozen Qwen2 parameters."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
import re

import numpy as np
import torch

from experiments.stroop import behavior, circuit as c, ood_stylized as ood, transfer
from experiments.stroop.attention_hooks import (
    QWEN2_MODEL, QWEN2_REVISION, QWEN25_MODEL, QWEN25_REVISION,
    load_stroop_backend, score_stroop_candidates,
)
from experiments.stroop.dataset import COLOR_WORDS, load_dataset
from experiments.stroop.geometry import PAIRS, TEST_SPLITS
from experiments.stroop.sae_transfer import sae_budget_write
from experiments.visual_binding.common import (
    atomic_json, atomic_npz, complete_shard, digest, file_hash, finish_shard, initialize_run, read_json,
)

OUTPUT = c.ROOT / "phase3b"


def prefetch(revision=QWEN25_REVISION):
    if not re.fullmatch(r"[0-9a-fA-F]{40}", revision) or revision != QWEN25_REVISION:
        raise ValueError("Expected the pinned Qwen2.5-VL 40-character hex SHA.")
    from huggingface_hub import snapshot_download
    path = snapshot_download(repo_id=QWEN25_MODEL, revision=revision)
    print(f"Qwen2.5-VL snapshot {revision} cached at {path}")
    return path


def _start(root, manifest, backend, groups, **settings):
    return initialize_run(root, dict(dataset_id=manifest["dataset_id"], model=backend.stroop_spec,
                                     groups=[g["group_id"] for g in groups],
                                     source=c.source_hash(), **settings))


def _behavior(root, data, manifest, groups, backend, sites, frozen=None, batch_size=16):
    """Keep c endpoint states in original residual units for Phase 1 transfer."""
    run_id = _start(root, manifest, backend, groups, sites=sites, batch_size=batch_size,
                    frozen_sha256=frozen["sha256"] if frozen else None)
    for g in groups:
        folder = root / "groups" / g["group_id"]
        if complete_shard(folder, run_id):
            continue
        variants = {v["ink"]: v for v in g["variants"]}
        arrays = {}
        rows, effects = [], []
        for row in behavior.plan_rows(g, manifest["config"]):
            ink, question, t = row["ink"], row["question"], row["template"]
            x = c.inputs_for(backend, data, variants[ink], t, question)
            if question == "ink":
                ablate = frozen and t == 0 and row["condition"] in ("incongruent", "neutral")
                rec = c.capture_prompt(backend, x, frozen["layers"] if ablate else (), sites, bool(ablate))
                scored = rec["score"]
                for site in sites:
                    arrays[f"c{site}_t{t}_{ink}"] = rec[site].cpu().numpy()
                if ablate:
                    plans = c.edit_plans(frozen["layers"], None, None, frozen, compact=True)
                    for name, heads in c.head_sets(frozen, include_ink=False):
                        if name.startswith("random"):
                            plans[f"zero/{name}/total"] = c.plan_edit("head_zero", heads=heads)
                    scores, delta = c.replay(backend, rec, plans, batch_size)
                    changes = {k: c.observation(v, ink, g["word"]) for k, v in scores.items()}
                    effects.append(dict(row, effects=changes, t0=scored, self_abs=delta))
                del rec
            else:
                scored = score_stroop_candidates(backend, x, row["candidates"])
            rows.append(dict(row, **scored, pair_id=g.get("pair_id", g["group_id"]),
                             correct=scored["prediction"] == row["answer"]))
        atomic_json(folder / "rows.json", rows)
        atomic_json(folder / "effects.json", effects)
        atomic_npz(folder / "states.npz", **arrays)
        finish_shard(folder, run_id, ["rows.json", "effects.json", "states.npz"])
        print(f"Scored {g['group_id']}", flush=True)
    return run_id


def fit_directions(root, groups, sites):
    """Dev neutral mean of paired differences h_j - h_i for each template and site."""
    c.check_split(groups, True)
    if not groups or any(g["word_type"] != "neutral" for g in groups):
        raise ValueError("Neutral direction fitting requires dev neutral groups.")
    values = defaultdict(list)
    for g in groups:
        with np.load(root / "groups" / g["group_id"] / "states.npz") as archive:
            for key in archive.files:
                values[key].append(archive[key])
    result = {}
    for layer in sites:
        for t in (0, 1):
            for i, j in PAIRS:
                a, b = COLOR_WORDS[i], COLOR_WORDS[j]
                delta = np.subtract(values[f"c{layer}_t{t}_{b}"], values[f"c{layer}_t{t}_{a}"])
                result[f"c_ink_t{t}_L{layer}_{a}_{b}"] = delta.mean(0, dtype=float).astype(np.float32)
    return result


def frozen_directions(geometry, selection, site):
    geometry = Path(geometry)
    meta = read_json(geometry / "directions.json")
    if (meta["dataset_id"] != selection["dataset_id"] or meta["inks"] != list(COLOR_WORDS)
            or site not in meta["layers"] or meta["n_neutral_dev_groups"] <= 0):
        raise ValueError("Expected clean dev directions from the discovery dataset.")
    with np.load(geometry / "directions.npz") as archive:
        keys = [f"c_ink_t{t}_L{site}_{COLOR_WORDS[i]}_{COLOR_WORDS[j]}"
                for i, j in PAIRS for t in (0, 1)]
        return {k: archive[k] for k in keys}


def _pair_rows(backend, group, data, states, scores, sites, directions, sae_data, seed):
    """Use the Phase 1 pairing, endpoint exclusion, self and five norm-matched controls."""
    meta = {k: group[k] for k in transfer.GROUP_FIELDS}
    # Sharing the pairing key also shares the random residual controls across OOD arms.
    key = group.get("pair_id", group["group_id"])
    variants = {v["ink"]: v for v in group["variants"]}
    sequences = backend.candidate_ids(c.SURFACES)
    for i, j, kind in transfer.plan_pairs(dict(group, group_id=key), seed):
        a, b = COLOR_WORDS[i], COLOR_WORDS[j]
        for t in (0, 1):
            x = c.inputs_for(backend, data, variants[a], t)
            receiver, target = scores[t, a], scores[t, b]
            excluded = kind in ("neutral", "letters") and not (receiver["correct"] and target["correct"])
            m_i, m_j = (r["log_probs"][b] - r["log_probs"][a] for r in (receiver, target))
            for layer in sites:
                direction = directions[f"c_ink_t{t}_L{layer}_{a}_{b}"]
                norm = float(np.linalg.norm(direction))
                h_i, h_j = (states[f"c{layer}_t{t}_{ink}"] for ink in (a, b))
                if direction.shape != h_i.shape or not np.isfinite(direction).all():
                    raise ValueError("Direction and model widths differ or values are non-finite.")
                conditions = transfer._writes(
                    "test", "ink", np.ones(1, np.float32), direction, norm, "c", h_i[None], h_j[None],
                    seed, f"{key}|{i}|{j}|c|{layer}|ink|{t}")
                if sae_data:
                    saes, ranks, _ = sae_data
                    for s, sae in saes.items():
                        z = sae.encode_raw(torch.from_numpy(np.stack([h_i, h_j])))
                        indices = torch.as_tensor(ranks[s, t][PAIRS.index((i, j))])
                        write = sae_budget_write(z[:1], z[1:], sae, indices)
                        conditions.append((f"sae4_s{s}", "add", write.numpy()))
                raw, _ = transfer.run_conditions(backend, x, layer, [x["input_ids"].size(1) - 1],
                                                 conditions, sequences)
                merged = np.logaddexp(raw[:, ::2], raw[:, 1::2])
                margins = merged[:, j] - merged[:, i]
                changes = {name: float(m - margins[0]) for m, (name, _, _) in zip(margins, conditions)}
                self_abs = abs(changes["self"])
                transfer.check_self(self_abs, group["group_id"], "c", layer)
                yield dict(meta, ink_from=a, ink_to=b, pair_id=key, pair_type=kind, question="ink",
                           template=t, site="c", layer=layer, M_I=m_i, M_J=m_j, natural=m_j - m_i,
                           dM=changes, self_abs=self_abs, cached_abs=abs(changes["cached"]),
                           direction_norm=norm, excluded=excluded)


def _transfer(root, data, manifest, groups, backend, sites, directions, sae_data, seed, provenance):
    run_id = _start(root / "transfer", manifest, backend, groups, sites=sites, seed=seed,
                    calibration=provenance, sae=sae_data[2] if sae_data else None)
    for g in groups:
        folder = root / "transfer/groups" / g["group_id"]
        if complete_shard(folder, run_id):
            continue
        src = root / "behavior/groups" / g["group_id"]
        scores = {(r["template"], r["ink"]): r for r in read_json(src / "rows.json")
                  if r["question"] == "ink"}
        with np.load(src / "states.npz") as archive:
            states = dict(archive)
        rows = list(_pair_rows(backend, g, data, states, scores, sites, directions, sae_data, seed))
        atomic_json(folder / "rows.json", rows)
        finish_shard(folder, run_id, ["rows.json"])
        print(f"Transfer {g['group_id']}", flush=True)


@torch.inference_mode()
def qwen25(data, output, backend, *, max_dev_groups=None, max_test_groups=None,
           sites=(21, 24), layers=c.LAYERS, budgets=c.BUDGETS, batch_size=16):
    manifest = load_dataset(data)
    root = Path(output) / "qwen25"
    dev = c.select_groups(manifest, "dev", max_dev_groups)
    test = [g for split in TEST_SPLITS for g in c.select_groups(manifest, split, max_test_groups)]
    neutral = [g for g in dev if g["word_type"] == "neutral"]
    if not neutral:
        # A one-group smoke test still needs its matched dev calibration donor.
        neutral = [c.match_neutral(dev[0], c.select_groups(manifest, "dev"))]
        dev += neutral
    behavior_id = _behavior(root / "behavior", data, manifest, dev + test, backend, sites)
    directions = fit_directions(root / "behavior", neutral, sites)
    calibration = dict(dataset_id=manifest["dataset_id"], split="dev", behavior_run_id=behavior_id,
                       calibration_groups=[g["group_id"] for g in neutral], layers=sites,
                       inks=COLOR_WORDS, n_neutral_dev_groups=len(neutral))
    atomic_npz(root / "geometry/directions.npz", **directions)
    atomic_json(root / "geometry/directions.json", calibration)
    _transfer(root, data, manifest, test, backend, sites, directions, None, transfer.PAIR_SEED, calibration)
    for mode, limit in (("discover", max_dev_groups), ("test", max_test_groups)):
        c.run_circuit(data, root / "circuit", backend, mode, layers=layers, site=sites[-1],
                      budgets=budgets, max_groups=limit, compact=True, batch_size=batch_size)


@torch.inference_mode()
def ood_transfer(data, output, backend, geometry, head_selection, *, sae_root=None, prepared=None,
                 max_groups=None, batch_size=16):
    if (sae_root is None) != (prepared is None):
        raise ValueError("Provide both --sae-root and --prepared for the frozen SAE write.")
    manifest = load_dataset(data)
    root = Path(output) / "ood-transfer"
    if set(manifest["config"]["splits"]) != set(ood.SPLITS):
        raise ValueError("Expected paired OOD splits.")
    arms = [c.select_groups(manifest, split, max_groups) for split in ood.SPLITS]
    for a, b in zip(*arms, strict=True):
        if any(a.get(k) != b.get(k) for k in ("word", "text", "font", "pair_id", "seed")):
            raise ValueError("OOD arms do not align.")
    groups = arms[0] + arms[1]
    selection = c.read_selection(head_selection, model=backend.stroop_spec)
    if (selection["dataset_id"] == manifest["dataset_id"]
            or set(selection["groups"]) & {g["group_id"] for g in groups}):
        raise ValueError("OOD evaluation requires an independent clean dev freeze.")
    site = selection["site"]
    directions = frozen_directions(geometry, selection, site)
    sae = None
    if sae_root is not None:
        sae = c.load_saes(sae_root, prepared, selection["dataset_id"])
    else:
        print("Skipping SAE4 because no archived SAE inputs were requested.")
    provenance = dict(clean_dataset_id=selection["dataset_id"], selection=selection["sha256"],
                      directions={s: file_hash(Path(geometry) / f"directions.{s}") for s in ("json", "npz")})
    _behavior(root / "behavior", data, manifest, groups, backend, [site], selection, batch_size)
    _transfer(root, data, manifest, groups, backend, [site], directions, sae, transfer.PAIR_SEED, provenance)


def _paired_ood(rows, transfers, n_boot, seed):
    """Stylized minus flat, resampling common scene IDs and keeping arms paired."""
    result = {}
    for t in (0, 1):
        cells = defaultdict(dict)
        for r in rows:
            if r["template"] == t and r["condition"] == "incongruent" and r["question"] == "ink":
                cells[r["pair_id"], r["ink"]][r["split"]] = r
        matched = [v for v in cells.values() if len(v) == 2]
        pairs = [dict(group_id=v[ood.SPLITS[0]]["pair_id"]) for v in matched]
        diffs = [int(v[ood.SPLITS[1]]["correct"]) - int(v[ood.SPLITS[0]]["correct"]) for v in matched]
        result[f"T{t}/accuracy"] = c.estimate(pairs, diffs, n_boot, seed)
    cells = defaultdict(dict)
    for r in transfers:
        if not r["excluded"]:
            cells[r["pair_id"], r["ink_from"], r["ink_to"], r["template"]][r["split"]] = r
    for key in ("aligned", "sae4_s0", "sae4_s1", "sae4_s2"):
        rows, diffs = [], []
        for (gid, _, _, _), cell in cells.items():
            if len(cell) == 2:
                a, b = (cell[s] for s in ood.SPLITS)
                if key in a["dM"]:
                    rows.append(dict(group_id=gid))
                    diffs.append(b["dM"][key] - a["dM"][key])
        if rows:
            result[f"transfer/{key}"] = c.estimate(rows, diffs, n_boot, seed)
    return result


def summarize(output, n_boot=1000, seed=c.SEED):
    output = Path(output)
    result = dict(n_boot=n_boot, seed=seed)
    for name in ("qwen25", "ood-transfer"):
        root = output / name
        if not (root / "behavior/run.json").exists():
            continue
        rows = c.load_rows(root / "behavior")
        transfers = c.load_rows(root / "transfer")
        spec = read_json(root / "transfer/run.json")["spec"]["config"]
        item = dict(behavior=c.behavior_summary(rows, n_boot, seed),
                    transfer=transfer.summarize(transfers, n_boot, seed),
                    model=spec["model"], dataset_id=spec["dataset_id"],
                    n_test_groups=len({r["group_id"] for r in transfers}),
                    expected_test_groups=len(spec["groups"]), sae=spec["sae"])
        if name == "qwen25":
            circuit = c.summarize(root / "circuit", n_boot, seed)
            item.update(effects=circuit["effects"], selection_sha256=circuit["selection"]["sha256"])
        else:
            effects = [r for folder in c.completed(root / "behavior")
                       for r in read_json(folder / "effects.json")]
            item.update(effects=c.summarize_effects(effects, n_boot, seed),
                        stylized_minus_clean=_paired_ood(rows, transfers, n_boot, seed),
                        frozen=spec["calibration"])
        result[name] = item
    if not result.keys() & {"qwen25", "ood-transfer"}:
        raise ValueError("No replication runs found.")
    atomic_json(output / "summary.json", result)
    print(f"Saved {output / 'summary.json'}")
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prefetch", "qwen25", "ood-transfer", "summarize"))
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--data", type=Path)
    p.add_argument("--revision", default=QWEN25_REVISION, help="Pinned prefetch revision")
    p.add_argument("--max-groups", type=int)
    p.add_argument("--max-dev-groups", type=int)
    p.add_argument("--max-test-groups", type=int)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--geometry", type=Path, default=c.ROOT / "geometry")
    p.add_argument("--head-selection", type=Path, default=c.OUTPUT / "head_selection.json")
    p.add_argument("--sae-root", type=Path)
    p.add_argument("--prepared", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--n-boot", type=int, default=1000)
    args = p.parse_args(argv)
    if args.command == "prefetch":
        prefetch(args.revision)
    elif args.command == "summarize":
        summarize(args.output, args.n_boot)
    elif args.command == "qwen25":
        backend = load_stroop_backend(QWEN25_MODEL, QWEN25_REVISION, args.device, args.dtype)
        qwen25(args.data or c.DATA, args.output, backend, batch_size=args.batch_size,
               max_dev_groups=args.max_dev_groups or args.max_groups,
               max_test_groups=args.max_test_groups or args.max_groups)
    else:
        backend = load_stroop_backend(QWEN2_MODEL, QWEN2_REVISION, args.device, args.dtype)
        ood_transfer(args.data or ood.OUTPUT, args.output, backend, args.geometry, args.head_selection,
                     max_groups=args.max_groups, batch_size=args.batch_size,
                     sae_root=args.sae_root, prepared=args.prepared)


if __name__ == "__main__":
    main()
