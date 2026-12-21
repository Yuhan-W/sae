"""Dev-only head discovery, locked Stroop interventions and c24 SAE analysis.

The DLA is a local readout derivative. Every behavioral effect runs the edited
decoder suffix with live residuals, attention, MLPs and final normalization.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack, contextmanager
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from experiments.sae_analysis.sae import TopKSAE
from experiments.stroop import behavior
from experiments.stroop.attention_hooks import (
    QWEN2_MODEL, QWEN2_REVISION, Intervention, attention_session, head_residual_write,
    decoder, head_count, load_stroop_backend, merge_batch, score_stroop_candidates, surface_sequences,
)
from experiments.stroop.dataset import COLOR_WORDS, QUESTIONS, load_dataset
from experiments.stroop.geometry import PAIRS, TEST_SPLITS
from experiments.stroop.sae_codes import SEEDS, _checkpoint
from experiments.stroop.transfer import GROUP_FIELDS, N_RANDOM
from experiments.visual_binding.common import (
    atomic_json, atomic_npz, complete_shard, digest, file_hash, finish_shard, initialize_run, read_json,
)

LAYERS = tuple(range(15, 28))
WINDOWS = ((15, 18), (19, 21), (22, 24), (25, 27))
BUDGETS = (4, 8, 16)
SEED = 20261220
DATA = Path("data/stroop/seed20261202")
ROOT = Path("runs/q2_stroop")
OUTPUT = ROOT / "phase3a"
SAE_ROOT = ROOT / "sae_v6_mw"
PREPARED = ROOT / "sae_codes_v6_mw/prepared"
SURFACES = [s for c in COLOR_WORDS for s in behavior.surface_forms(c)]


def source_hash():
    return digest({p.name: file_hash(p) for p in Path(__file__).parent.glob("*.py")})


def select_groups(manifest, split, limit=None):
    """Cycle fonts and words for balanced dev subsets, interleaving neutral smoke controls."""
    if limit is not None and limit < 1:
        raise ValueError("Group limits must be positive.")
    groups = [g for g in manifest["groups"] if g["split"] == split]
    pools = defaultdict(list)
    for g in groups:
        pools[g["word_type"]].append(g)
    if not pools["color"] or (not pools["neutral"] and not split.startswith("ood_")):
        raise ValueError(f"Missing color or neutral groups in {split}")
    if split == "dev":
        for kind, cap in (("color", 24), ("neutral", 12)):
            by_font = defaultdict(list)
            for group in pools[kind]:
                by_font[group["font"]].append(group)
            ordered = []
            for i, pool in enumerate(by_font.values()):
                layouts = defaultdict(list)
                for g in pool:
                    layouts[g["word"]].append(g)
                words = sorted(layouts)
                start = i % len(words)
                cycle = words[start:] + words[:start]
                ordered.append([layouts[w][j] for j in range(max(map(len, layouts.values())))
                                for w in cycle if j < len(layouts[w])])
            pools[kind] = [pool[j] for j in range(max(map(len, ordered))) for pool in ordered
                           if j < len(pool)][:cap]
    kinds = ("color", "neutral", "letters") if split.startswith("ood_") else ("color", "neutral")
    if split.startswith("ood_") and limit is not None:
        # Preserve matched references when slicing a full OOD manifest for smoke evaluation.
        fonts = list(dict.fromkeys(g["font"] for g in pools["color"]))
        priority = {font: j for j, font in enumerate(fonts)}
        pools["neutral"].sort(key=lambda g: priority.get(g["font"], len(fonts)))
    result = [pools[k][j] for j in range(max(len(pools[k]) for k in kinds))
              for k in kinds if j < len(pools[k])]
    if len({g["group_id"] for g in result}) != len(result):
        raise ValueError("Duplicate group ID.")
    return result[:limit]


def check_split(groups, discovery, forbidden=()):
    allowed = ("dev",) if discovery else TEST_SPLITS
    for g in groups:
        if g["split"] not in allowed or g["group_id"] in forbidden:
            raise ValueError(f"Split leakage in {g['group_id']}")


def check_self(reference, edited, *, candidate_ids=None, vocab_tol=1e-3):
    delta = float((reference.float() - edited.float()).abs().max())
    if candidate_ids is not None:
        cand_delta = float((reference.float().log_softmax(-1)[candidate_ids]
                            - edited.float().log_softmax(-1)[candidate_ids]).abs().max())
        if not np.isfinite(cand_delta) or cand_delta >= 1e-3:
            raise ValueError(f"Self intervention changed candidate log-probs by {cand_delta} (vocab {delta})")
        if np.isfinite(delta) and delta >= 1e-3 and delta < vocab_tol:
            print(f"Note: BF16 full-vocab self delta={delta:.6g} (candidate logp delta={cand_delta:.6g})",
                  flush=True)
    if not np.isfinite(delta) or delta >= vocab_tol:
        raise ValueError(f"Self intervention changed logits by {delta}")
    return delta


def inputs_for(backend, data, variant, template=0, question="ink"):
    with Image.open(Path(data) / variant["image"]) as source, source.convert("RGB") as image:
        return backend.prepare(image, [QUESTIONS[question][template]])


def _single_token_forms(backend, candidates):
    surfaces, sequences = surface_sequences(backend, candidates)
    if tuple(c.lower() for c in candidates) in (("a", "b"), ("a", "b", "c", "d")):
        if (any(c != c.lower() for c in candidates)
                or len(set(map(tuple, sequences))) != len(surfaces)):
            raise ValueError("Letter scoring requires lowercase candidates and distinct single tokens.")
    if any(len(seq) != 1 for seq in sequences):
        raise ValueError("Head DLA and batched decoder replay require single-token ink forms.")
    return surfaces, sequences


def ink_ids(backend, candidates=COLOR_WORDS):
    _, sequences = _single_token_forms(backend, candidates)
    return list(dict.fromkeys(seq[0] for seq in sequences))


@torch.inference_mode()
def capture_prompt(backend, inputs, layers, states=(24,), replay=False, *,
                   candidates=COLOR_WORDS, capture_post=False, capture_mlp=False):
    """Capture one unpadded prompt. Keep the first edited block's inputs for live replay."""
    lm = decoder(backend)
    if len(inputs["input_ids"]) != 1 or not inputs["attention_mask"].all():
        raise ValueError("Circuit capture expects a single unpadded prompt.")
    saved = {}

    def save_state(index):
        def save(_module, args, out):
            h = out[0] if isinstance(out, tuple) else out
            saved[index] = h[0, -1].float().clone()
        return save

    def prefix(_module, args, kwargs):
        saved["hidden"] = args[0] if args else kwargs["hidden_states"]
        saved["rope"] = kwargs["position_embeddings"]
        saved["mask"] = kwargs.get("attention_mask")

    with ExitStack() as stack:
        for index in set(states) | {len(lm.layers) - 1}:
            stack.callback(lm.layers[index].register_forward_hook(save_state(index)).remove)
        if replay:
            first = min(layers)
            stack.callback(lm.layers[first].register_forward_pre_hook(prefix, with_kwargs=True).remove)
            indices = (inputs["input_ids"][0] == backend.model.config.image_token_id).nonzero().flatten()
            tiled = getattr(backend, "image_splitting", False)
            if not len(indices) or (not tiled and int(indices[-1] - indices[0] + 1) != len(indices)):
                raise ValueError("Expected one contiguous image.")
            saved.update(span=(int(indices[0]), int(indices[-1]) + 1), first=first,
                         visual_indices=indices if tiled else None)
        traces = stack.enter_context(attention_session(backend, layers, None, capture=True,
                                                       capture_post=capture_post, capture_mlp=capture_mlp))
        logits, _ = backend.forward(inputs, logit_start=-1)
    logits = logits[0, -1].float()
    surfaces, seqs = _single_token_forms(backend, candidates)
    score, = merge_batch(backend, candidates, surfaces, seqs, logits.log_softmax(-1)[None])
    saved.update(trace=traces, logits=logits, final=saved[len(lm.layers) - 1],
                 candidates=candidates, score=score)
    return saved


@torch.inference_mode()
def rms_contrast(backend, record, word, ink):
    """Pull the case-merged word-minus-ink logit contrast through final RMSNorm.

    For x in R^d and s^2 = x^T x / d + eps, the gradient is
    g / s - x (x^T g) / (d s^3), where g includes the learned norm gains.
    """
    norm = decoder(backend).norm
    x = record["final"]

    def unembedding(label):
        tokens = ink_ids(backend, [label])
        mix = record["logits"][tokens].softmax(0)
        return backend.model.lm_head.weight[tokens].float().T @ mix

    g = (unembedding(word) - unembedding(ink)) * norm.weight.float()
    variance = x.square().mean() + norm.variance_epsilon
    return (g - x * (x * g).mean() / variance) / variance.sqrt()


@torch.inference_mode()
def direct_attribution(backend, record, layers, word, ink):
    contrast = rms_contrast(backend, record, word, ink)
    result = []
    for layer in layers:
        attn = decoder(backend).layers[layer].self_attn
        t = record["trace"][layer]
        # Pull back once through W_O^T, then contract each d_h block.
        axis = (attn.o_proj.weight.float().T @ contrast).reshape(head_count(attn), -1)
        result.append(torch.stack([(axis * t[k][0]).sum(-1) for k in ("vis_ov", "text_ov", "head_out")]))
    return torch.stack(result, 1).cpu().numpy()


def random_matched(heads, n_heads, rng):
    """Match the layer histogram exactly. Exclude selected heads wherever possible."""
    draws = []
    for _ in range(N_RANDOM):
        sample = []
        for layer, count in sorted(Counter(l for l, _ in heads).items()):
            unused = [h for h in range(n_heads) if [layer, h] not in heads]
            pool = unused if len(unused) >= count else range(n_heads)
            sample.extend([[layer, int(h)] for h in rng.choice(pool, count, replace=False)])
        draws.append(sample)
    return draws


def nominate(rows, layers, seed=SEED, budgets=BUDGETS, *, site=24):
    """Freeze both the full-window and site-bounded rankings on T0 dev word errors."""
    check_split(rows, True)
    conflict = [r for r in rows if r["condition"] == "incongruent"]
    errors = [r for r in conflict if r["t0"]["prediction"] == r["word"]]
    if not conflict:
        raise ValueError("No dev conflict trials.")
    mean = np.mean([r["dla"] for r in (errors or conflict)], axis=0)
    if not np.isfinite(mean).all() or mean.shape[:2] != (3, len(layers)):
        raise ValueError("Invalid DLA scores.")
    result = dict(split="dev", seed=seed, layers=list(layers), site=site, n_heads=mean.shape[-1],
                  n_conflict=len(conflict), n_errors=len(errors),
                  dla_population="word_errors" if errors else "all_conflicts_no_nomination",
                  dla=dict(zip(("vis_ov", "text_ov", "total"), mean.tolist())),
                  word_heads={}, ink_heads={}, random_matched={}, random_ink_matched={},
                  site_word_heads={}, site_ink_heads={}, site_random_matched={},
                  site_random_ink_matched={}, counts_at_site={"word_heads": {}, "ink_heads": {}})
    if not errors:
        print("No dev word errors. Skipping head nomination and dependent tests.", flush=True)
        return result
    # The additional controls must not change the original full-window draws.
    rng = np.random.default_rng(seed)
    site_rng = np.random.default_rng([seed, site, 1])
    nh = mean.shape[-1]
    for kind, sign, controls in (("word_heads", -1, "random_matched"),
                                 ("ink_heads", 1, "random_ink_matched")):
        order = np.argsort(sign * mean[2].ravel(), kind="stable")
        ranked = [[layers[i // nh], i % nh] for i in order.tolist()]
        eligible = [head for head in ranked if head[0] <= site]
        for k in budgets:
            if not 1 <= k <= len(eligible):
                raise ValueError(f"Cannot select k={k} from {len(eligible)} heads through L{site}.")
            key = str(k)
            result["counts_at_site"][kind][key] = sum(l <= site for l, _ in ranked[:k])
            for prefix, heads, generator in (("", ranked, rng), ("site_", eligible, site_rng)):
                result[prefix + kind][key] = heads[:k]
                result[prefix + controls][key] = random_matched(heads[:k], nh, generator)
    return result


def read_selection(path, *, dataset_id=None, model=None):
    frozen = read_json(path)
    sha = frozen.pop("sha256")
    if sha != digest(frozen) or frozen["split"] != "dev":
        raise ValueError("Invalid selection digest or discovery split.")
    if dataset_id is not None and frozen["dataset_id"] != dataset_id:
        raise ValueError("Dataset differs from discovery.")
    if model is not None and digest(frozen["model"]) != digest(model):
        raise ValueError("Model differs from discovery.")
    return dict(frozen, sha256=sha)


def head_sets(selection, include_ink=True, *, bounded=False):
    prefix = "site_" if bounded else ""
    for k, heads in selection[prefix + "word_heads"].items():
        yield f"{prefix}word_{k}", heads
        for j, sample in enumerate(selection[prefix + "random_matched"][k]):
            yield f"{prefix}random{j}_{k}", sample
        if include_ink:
            yield f"{prefix}ink_{k}", selection[prefix + "ink_heads"][k]
            for j, sample in enumerate(selection[prefix + "random_ink_matched"][k]):
                yield f"{prefix}random_ink{j}_{k}", sample


def plan_edit(mode, donor=None, layers=(), heads=None, part="total", *, scope="last"):
    by_layer = defaultdict(list)
    if heads is not None:
        for layer, head in heads:
            by_layer[layer].append(head)
        layers = by_layer
    return {layer: Intervention(mode, donor[layer] if donor else None, by_layer.get(layer), part, scope=scope)
            for layer in layers}


def edit_plans(layers, neutral, t1, selection, compact=False):
    plans = {"self": plan_edit("self", layers=layers)}
    if t1 and not compact:
        for mode in ("q_vis", "vis_ov", "text_ov", "all_attn"):
            plans[f"rescue/{mode}"] = plan_edit(mode, t1, layers)
            for low, high in WINDOWS:
                window = [l for l in layers if low <= l <= high]
                if window:
                    plans[f"rescue/{mode}/{low}-{high}"] = plan_edit(mode, t1, window)
        if selection:
            for kind in ("word_heads", "ink_heads"):
                for k, heads in selection[kind].items():
                    plans[f"rescue/{kind}/{k}"] = plan_edit("all_attn", t1, heads=heads)
    if neutral:
        for mode in ("v_vis", "k_vis"):
            plans[mode] = plan_edit(mode, neutral, layers, scope="post")
            plans[f"{mode}_last"] = plan_edit(mode, neutral, layers, scope="last")
    if selection:
        for name, heads in head_sets(selection, include_ink=False):
            if not neutral and not name.startswith("word_"):
                continue
            for part in (("total",) if compact else ("total", "vis_only", "text_only")):
                plans[f"zero/{name}/{part}"] = plan_edit("head_zero", heads=heads, part=part)
                if neutral:
                    plans[f"replace/{name}/{part}"] = plan_edit("head_replace", neutral,
                                                                heads=heads, part=part)
    return plans


@torch.inference_mode()
def replay(backend, record, plans, batch_size=16, *, observer=None, paired=False):
    """Run the live suffix after the shared clean prefix.

    BF16 GEMMs may round differently at different batch sizes. Verify a singleton
    self against the original full forward, then compare every batched edit with
    an unedited row of the same shape. The original protocol falls back to
    singletons on label drift. The paired protocol pads the final chunk with
    unedited rows so every matched comparison uses the same batch geometry.
    """
    from dataclasses import replace

    lm = decoder(backend)
    candidates = record.get("candidates", COLOR_WORDS)
    if paired and any(layer < record["first"] for plan in plans.values() for layer in plan):
        raise ValueError("Capture the prompt at or before the earliest edited layer.")
    surfaces, seqs = _single_token_forms(backend, candidates)
    ids = list(dict.fromkeys(seq[0] for seq in seqs))

    def forward(plans_in_batch):
        edits = defaultdict(list)
        for row, plan in enumerate(plans_in_batch):
            for layer, items in plan.items():
                for edit in (items,) if isinstance(items, Intervention) else items:
                    edits[layer].append(replace(edit, row=row))
        b = len(plans_in_batch)
        hidden = record["hidden"].expand(b, -1, -1)
        rope = tuple(t.expand(*t.shape[:-3], b, -1, -1) for t in record["rope"])
        layers = set(edits)
        if observer:
            layers.update(observer.layers)
        with attention_session(backend, layers, record["span"], interventions=edits,
                               visual_indices=record.get("visual_indices"), capture=bool(observer),
                               capture_fields=("head_out", "vis_ov", "vis_mass")) as trace:
            for layer in lm.layers[record["first"]:]:
                out = layer(hidden, position_embeddings=rope, attention_mask=record["mask"],
                            use_cache=False)
                hidden = out[0] if isinstance(out, tuple) else out
        # Match Backend.forward(logit_start=-1): run final RMSNorm over the full sequence before slicing.
        logits = backend.model.lm_head(lm.norm(hidden)[:, -1:])[:, 0].float()
        return logits, observer(trace) if observer else None

    vocab_tol = 0.13 if record["hidden"].dtype == torch.bfloat16 else 1e-3

    def verify(ref, test):
        delta = check_self(ref, test, candidate_ids=ids, vocab_tol=vocab_tol)
        if paired and record["hidden"].dtype == torch.bfloat16:
            return float((ref.log_softmax(-1)[ids] - test.log_softmax(-1)[ids]).abs().max())
        return delta

    identity = plans["self"]
    singleton, single_readout = forward([identity])
    self_abs = verify(record["logits"], singleton[0])
    scores = {"self": record["score"]}
    items = [(key, plan) for key, plan in plans.items() if key != "self"]
    for start in range(0, len(items), batch_size):
        chunk = items[start:start + batch_size]
        conditions = [p for _, p in chunk]
        batched = paired or len(chunk) > 1
        if batched:
            padding = min(len(items), batch_size) - len(chunk) if paired else 0
            logits, readouts = forward([{}, identity, *conditions, *([{}] * padding)])
            self_abs = max(self_abs, verify(logits[0], logits[1]))
            ref, edited = logits[0], logits[2:2 + len(chunk)]
            baseline, = merge_batch(backend, candidates, surfaces, seqs, ref.log_softmax(-1)[None])
            drift = float((ref - record["logits"]).abs().max())
            batched = paired or baseline["prediction"] == record["score"]["prediction"]
        if not batched:
            baseline, drift = record["score"], 0.
            runs = [forward([p]) for p in conditions]
            edited = torch.cat([logits for logits, _ in runs])
            if observer:
                readouts = torch.cat([single_readout, single_readout, *(r for _, r in runs)])
        values = merge_batch(backend, candidates, surfaces, seqs, edited.log_softmax(-1))
        if observer:
            changes = (readouts[2:2 + len(chunk)] - readouts[:1]).cpu().tolist()
        for i, ((name, _), value) in enumerate(zip(chunk, values)):
            scores[name] = dict(value, baseline=baseline, batch_logit_drift=drift)
            if paired:
                scores[name]["batch_label_drift"] = baseline["prediction"] != record["score"]["prediction"]
            if observer:
                scores[name].update(zip(observer.metrics, changes[i]))
    return scores, self_abs


def margin(score, ink, word):
    logp = score["log_probs"]
    rival = word if word in COLOR_WORDS and word != ink else max(
        (c for c in COLOR_WORDS if c != ink), key=logp.get)
    return logp[ink] - logp[rival]


def observation(score, ink, word):
    result = dict(prediction=score["prediction"], margin=margin(score, ink, word))
    if "baseline" in score:
        result.update(baseline_margin=margin(score["baseline"], ink, word),
                      batch_logit_drift=score["batch_logit_drift"])
    return result


def match_neutral(group, pool):
    same = [g for g in pool if g["split"] == group["split"] and g["word_type"] == "neutral"]
    exact = [g for g in same if g["font"] == group["font"]]
    options = exact or same
    index = int(digest(group["group_id"])[:8], 16) % len(options)
    return options[index]


def _trial(backend, data, group, variant, layers, site, selection, donor, compact, batch_size):
    ink, word = variant["ink"], group["word"]
    conflict = variant["condition"] == "incongruent"
    control = group["word_type"] == "neutral"
    x = inputs_for(backend, data, variant)
    rec = capture_prompt(backend, x, layers, (site,), replay=True)
    t0 = rec["score"]
    y = inputs_for(backend, data, variant, 1)
    t1 = score_stroop_candidates(backend, y, COLOR_WORDS)
    row = {k: group[k] for k in GROUP_FIELDS}
    row.update(ink=ink, condition=variant["condition"], t0=t0, t1=t1, effects={})
    paired = conflict and t0["prediction"] == word and t1["prediction"] == ink
    if conflict or (control and selection):
        neutral = source = None
        if conflict:
            other = next(v for v in donor["variants"] if v["ink"] == ink)
            neutral = capture_prompt(backend, inputs_for(backend, data, other), layers, ())["trace"]
            row.update(donor=donor["group_id"], matched_font=donor["font"] == group["font"])
            if selection is None:
                row["dla"] = direct_attribution(backend, rec, layers, word, ink).tolist()
            if paired and not compact:
                source = capture_prompt(backend, y, layers, ())["trace"]
        plans = edit_plans(layers, neutral, source, selection, compact)
        scores, row["self_abs"] = replay(backend, rec, plans, batch_size)
        row["effects"] = {name: observation(score, ink, word) for name, score in scores.items()}
    z = torch.stack([rec["trace"][l]["native_head"][0] for l in layers])
    return row, rec[site].cpu().numpy(), z.cpu().numpy()


def sum_writes(backend, selection, z, site):
    """Sum only writes that entered the stream by the output of the chosen block."""
    layers = selection["layers"]
    blocks = backend.model.model.language_model.layers
    sets = dict(head_sets(selection))
    if "site_word_heads" in selection:
        if site != selection["site"]:
            raise ValueError("Write site differs from the frozen head selection.")
        sets.update(head_sets(selection, bounded=True))
    d = blocks[layers[0]].self_attn.o_proj.out_features
    value = torch.as_tensor(z, device=backend.device)
    sums = torch.zeros((len(sets), len(z), d), device=backend.device)
    for i, layer in enumerate(layers):
        if layer > site or not sets:
            continue
        coefficients = [[float([layer, h] in group) for h in range(z.shape[-2])]
                        for group in sets.values()]
        writes = head_residual_write(blocks[layer].self_attn, value[:, i])
        sums += torch.einsum("sh,bhd->sbd", value.new_tensor(coefficients), writes)
    return dict(zip(sets, sums.cpu().numpy()))


def completed(root, require_all=False):
    run = read_json(root / "run.json")
    for gid in run["spec"]["config"]["groups"]:
        folder = root / "groups" / gid
        if complete_shard(folder, run["run_id"]):
            yield folder
        elif require_all:
            raise ValueError(f"Missing shard {gid}")


def load_rows(root, require_all=False):
    return [r for folder in completed(Path(root), require_all) for r in read_json(folder / "rows.json")]


@torch.inference_mode()
def run_circuit(data, output, backend, mode, *, layers=LAYERS, site=24, budgets=BUDGETS,
                max_groups=None, seed=SEED, compact=False, batch_size=16, splits=None):
    data, output = Path(data), Path(output)
    if mode not in ("discover", "test"):
        raise ValueError("Choose discover or test.")
    dev = mode == "discover"
    splits = tuple(splits or (("dev",) if dev else TEST_SPLITS))
    if (dev and splits != ("dev",)) or (not dev and not set(splits) <= set(TEST_SPLITS)):
        raise ValueError("Split leakage in circuit request.")
    if batch_size < 1 or not layers or len(set(layers)) != len(layers):
        raise ValueError("Require a positive batch size and unique layers.")
    manifest = load_dataset(data)
    model = backend.stroop_spec
    selection = None
    path = output / "head_selection.json"
    if not dev:
        selection = read_selection(path, dataset_id=manifest["dataset_id"], model=model)
        if list(layers) != selection["layers"] or site != selection["site"]:
            raise ValueError("Layer specification differs from discovery.")
    groups = [g for s in splits for g in select_groups(manifest, s, max_groups)]
    check_split(groups, dev, () if dev else selection["groups"])
    pool = [g for s in splits for g in select_groups(manifest, s)]
    # A one-group smoke run can still draw a same-split neutral donor.
    donors = {g["group_id"]: match_neutral(g, pool) for g in groups if g["word_type"] == "color"}
    check_split(donors.values(), dev, () if dev else selection["groups"])
    config = dict(mode=mode, dataset_id=manifest["dataset_id"], model=model,
                  layers=layers, site=site, budgets=budgets, seed=seed, compact=compact,
                  groups=[g["group_id"] for g in groups], batch_size=batch_size,
                  donors={k: v["group_id"] for k, v in donors.items()},
                  selection_sha256=None if dev else selection["sha256"], source=source_hash())
    root = output / mode
    run_id = initialize_run(root, config)
    for i, group in enumerate(groups):
        gid = group["group_id"]
        folder = root / "groups" / gid
        if complete_shard(folder, run_id):
            continue
        triples = [_trial(backend, data, group, v, layers, site, selection, donors.get(gid),
                          compact, batch_size) for v in group["variants"] if v["ink"] in COLOR_WORDS]
        rows, h, z = zip(*triples)
        atomic_json(folder / "rows.json", rows)
        arrays = {"head_out": np.stack(z)} if dev else sum_writes(backend, selection, np.stack(z), site)
        atomic_npz(folder / "writes.npz", c24=np.stack(h), **arrays)
        finish_shard(folder, run_id, ["rows.json", "writes.npz"])
        print(f"{mode} {gid} ({i + 1}/{len(groups)})", flush=True)
    if dev:
        selection = nominate(load_rows(root, True), layers, seed, budgets, site=site)
        selection.update(dataset_id=manifest["dataset_id"], model=model, run_id=run_id,
                         groups=config["groups"], donors=config["donors"])
        selection["sha256"] = digest(selection)
        if path.exists() and read_json(path)["sha256"] != selection["sha256"]:
            raise ValueError("Refusing to change a frozen selection.")
        atomic_json(path, selection)
        # Select after the last dev shard, then reduce saved z without any held-out pass.
        dest = output / "dev_writes"
        write_id = initialize_run(dest, dict(groups=config["groups"], selection=selection["sha256"]))
        for folder in completed(root, True):
            target = dest / "groups" / folder.name
            if complete_shard(target, write_id):
                continue
            with np.load(folder / "writes.npz") as f:
                writes = sum_writes(backend, selection, f["head_out"], site)
                atomic_npz(target / "writes.npz", c24=f["c24"], **writes)
            atomic_json(target / "rows.json", read_json(folder / "rows.json"))
            finish_shard(target, write_id, ["rows.json", "writes.npz"])
    return selection


def load_saes(root, prepared, dataset_id):
    """Validate archived W hashes and read just the c24 pair-specific rankings."""
    path = Path(prepared)
    archive = path if path.suffix == ".npz" else path / "prepared.npz"
    meta_path = archive.with_suffix(".json")
    meta = read_json(meta_path)
    if (meta["dataset_id"] != dataset_id or meta["inks"] != list(COLOR_WORDS)
            or [tuple(x) for x in meta["pairs"]] != list(PAIRS) or meta["n_dev_neutral"] <= 0):
        raise ValueError("Prepared data provenance or ink pairs mismatch.")
    saes, ranks = {}, {}
    with np.load(archive) as arrays:
        for s in SEEDS:
            checkpoint = _checkpoint(root, "c24", s)
            if file_hash(checkpoint) != meta["sae_sha256"][f"c24_s{s}"]:
                raise ValueError(f"Checkpoint hash mismatch for seed {s}")
            sae = TopKSAE.from_checkpoint(checkpoint, map_location="cpu").float().eval()
            saes[s] = sae
            for t in (0, 1):
                a = arrays[f"rank_c24_t{t}_s{s}"][:, :4]
                if (a.shape != (len(PAIRS), 4) or a.dtype.kind not in "iu" or a.min() < 0
                        or a.max() >= sae.width or (np.diff(np.sort(a, axis=1)) == 0).any()):
                    raise ValueError(f"Bad prepared c24 ranking for T{t}, seed {s}")
                ranks[s, t] = a.astype(np.int64)
    return saes, ranks, {p.name: file_hash(p) for p in (archive, meta_path)}


def projection_metrics(writes, columns):
    """Cosine with each decoder column and fraction of energy in their joint span.

    For r in R^d, report ||P r|| / ||r|| and its square. A zero write has
    conventionally zero alignment and is flagged explicitly.
    """
    r = np.atleast_2d(np.asarray(writes, dtype=float))
    basis = np.asarray(columns, dtype=float)
    u, singular, _ = np.linalg.svd(basis, full_matrices=False)
    u = u[:, singular > singular[0] * max(basis.shape) * np.finfo(float).eps]
    norm = np.linalg.norm(r, axis=1, keepdims=True)
    unit = np.divide(r, norm, out=np.zeros_like(r), where=norm > 0)
    lengths = np.linalg.norm(basis, axis=0)
    cosines = unit @ (basis / np.where(lengths == 0, 1, lengths))
    fraction = np.linalg.norm(unit @ u, axis=1).clip(0, 1)
    return dict(cosine=fraction, fractional_projection=fraction ** 2,
                latent_cosines=cosines, zero=(norm[:, 0] == 0))


def _bridge_records(root, dev, keys):
    for folder in completed(root, True):
        rows = read_json(folder / "rows.json")
        check_split(rows, dev)
        idx = [i for i, row in enumerate(rows) if row["condition"] == "incongruent"]
        if not idx:
            continue
        with np.load(folder / "writes.npz") as archive:
            arrays = {key: torch.from_numpy(archive[key][idx]) for key in ("c24", *keys)}
        yield folder.name, [rows[i] for i in idx], arrays


def intrusion_delta(sae, h, write):
    return sae.encode_raw(h) - sae.encode_raw(h - write)


def _nominate_intrusion(root, saes, key):
    totals = {s: torch.zeros(sae.width, dtype=torch.float64) for s, sae in saes.items()}
    n = 0
    for _, rows, arrays in _bridge_records(root, True, [key]):
        for s, sae in saes.items():
            totals[s] += intrusion_delta(sae, arrays["c24"], arrays[key]).double().sum(0)
        n += len(rows)
    if not n:
        raise ValueError("No dev conflict writes.")
    for s, total in totals.items():
        if not torch.isfinite(total).all() or not total.any():
            raise ValueError(f"Non-finite or all-zero dev intrusion totals for {key}, SAE seed {s}.")
    return {s: torch.argsort(-total, stable=True)[:4].tolist() for s, total in totals.items()}


def matched_subtractions(sae, h, ids, rng):
    """Move the same four coefficients to four disjoint random dictionary atoms."""
    coeff = sae.encode_raw(h)[ids] * sae.scale
    pool = np.setdiff1d(np.arange(sae.width), ids)
    random_ids = rng.choice(pool, 4, replace=False).tolist()
    edit = -(sae.W_dec[:, ids] @ coeff)
    control = -(sae.W_dec[:, random_ids] @ coeff)
    if edit.norm() and not control.norm():
        raise ValueError("Cannot norm-match a degenerate random write.")
    control *= edit.norm() / control.norm().clamp_min(1e-30)
    return edit, control, random_ids


@contextmanager
def residual_add(backend, site, write, position):
    def add(_module, args, out):
        state = out[0] if isinstance(out, tuple) else out
        new = state.clone()
        new[:, position] = (state[:, position].float() + write.to(state.device)).to(state.dtype)
        return (new, *out[1:]) if isinstance(out, tuple) else new

    handle = backend.model.model.language_model.layers[site].register_forward_hook(add)
    try:
        yield
    finally:
        handle.remove()


def _projection_rows(sae, ranks, arrays, rows, names):
    # Multiply the full dictionary in one batch per group and seed.
    writes = torch.stack([arrays[k] for k in names], dim=1)
    normalized = torch.nn.functional.normalize(writes, dim=-1)
    decoder = torch.nn.functional.normalize(sae.W_dec, dim=0)
    peaks = (normalized @ decoder).abs().amax(-1)
    for i, row in enumerate(rows):
        pair = tuple(COLOR_WORDS.index(row[k]) for k in ("word", "ink"))
        ids = ranks[PAIRS.index(pair)]
        metrics = projection_metrics(writes[i].numpy(), decoder[:, ids].detach().numpy())
        yield dict(ink_latents=ids.tolist(), projections={
            name: dict(**{k: a[j].tolist() for k, a in metrics.items()},
                       dictionary_max_abs_cosine=float(peaks[i, j]))
            for j, name in enumerate(names)})


@torch.inference_mode()
def sae_bridge(data, output, sae_root, prepared, *, backend=None, k=8, seed=SEED,
               max_groups=None):
    output = Path(output)
    selection = read_selection(output / "head_selection.json")
    if not selection["word_heads"]:
        print("Skipping bridge because there are no nominated heads.")
        return
    bounded = "site_word_heads" in selection
    if str(k) not in selection["site_word_heads" if bounded else "word_heads"]:
        raise ValueError("Bridge head budget absent from frozen selection.")
    for branch, field in (("dev_writes", "selection"), ("test", "selection_sha256")):
        cfg = read_json(output / branch / "run.json")["spec"]["config"]
        if cfg[field] != selection["sha256"]:
            raise ValueError("Bridge shard selection mismatch.")
    saes, ranks, hashes = load_saes(sae_root, prepared, selection["dataset_id"])
    word = f"site_word_{k}" if bounded else f"word_{k}"
    names = [name for name, _ in head_sets(selection, bounded=bounded) if name.endswith(f"_{k}")]
    ids = _nominate_intrusion(output / "dev_writes", saes, word)
    manifest = load_dataset(data)
    if manifest["dataset_id"] != selection["dataset_id"]:
        raise ValueError("Bridge dataset differs from discovery.")
    if backend and digest(backend.stroop_spec) != digest(selection["model"]):
        raise ValueError("Live model differs from discovery.")
    by_id = {g["group_id"]: g for g in manifest["groups"]}
    groups = [g for g in cfg["groups"] if by_id[g]["word_type"] == "color"]
    if max_groups:
        groups = [g for split in TEST_SPLITS for g in
                  [gid for gid in groups if by_id[gid]["split"] == split][:max_groups]]
    root = output / ("bridge_causal" if backend else "bridge")
    config = dict(selection=selection["sha256"], k=k, groups=groups, seed=seed, prepared=hashes,
                  word_intrusion=ids, nomination_split="dev", source=source_hash(),
                  causal=backend is not None, site=selection["site"], site_bounded=bounded)
    run_id = initialize_run(root, config)
    for gid, rows, arrays in _bridge_records(output / "test", False, names):
        folder = root / "groups" / gid
        if gid not in groups or complete_shard(folder, run_id):
            continue
        results = []
        for s, sae in saes.items():
            h = arrays["c24"]
            delta = intrusion_delta(sae, h, arrays[word])[:, ids[s]]
            projections = _projection_rows(sae, ranks[s, 0], arrays, rows, names)
            for i, (row, values) in enumerate(zip(rows, projections)):
                result = {key: row[key] for key in (*GROUP_FIELDS, "ink", "t0", "condition")}
                result.update(values, seed=s, delta_z=delta[i].tolist(), effects={})
                if backend and row["t0"]["prediction"] == row["word"]:
                    variant = next(v for v in by_id[gid]["variants"] if v["ink"] == row["ink"])
                    x = inputs_for(backend, data, variant)
                    rng = np.random.default_rng([seed, s, int(digest([gid, i])[:8], 16)])
                    edit, control, draw = matched_subtractions(sae, h[i], ids[s], rng)
                    result.update(random_ids=draw, norm=float(edit.norm()), random_norm=float(control.norm()))
                    for name, w in (("word_intrusion", edit), ("random_sae", control)):
                        cm = residual_add(backend, selection["site"], w, x["input_ids"].size(1) - 1)
                        score = score_stroop_candidates(backend, x, COLOR_WORDS, hook_cm=cm)
                        result["effects"][f"{name}/s{s}"] = observation(score, row["ink"], row["word"])
                results.append(result)
        atomic_json(folder / "rows.json", results)
        finish_shard(folder, run_id, ["rows.json"])
    return config


def estimate(rows, values, n_boot, seed=SEED, denominator=None):
    """Ratio of sums, resampling whole groups. Keep paired differences within each trial."""
    if n_boot < 1:
        raise ValueError("n_boot must be positive.")
    counts = defaultdict(lambda: np.zeros(2))
    if denominator is None:
        denominator = np.ones(len(rows))
    for row, a, b in zip(rows, values, denominator, strict=True):
        counts[row["group_id"]] += (a, b)
    data = np.asarray([counts[g] for g in sorted(counts)])
    if not len(data) or not data[:, 1].sum():
        return dict(estimate=None, ci95=[None, None])
    draws = np.random.default_rng(seed).integers(len(data), size=(n_boot, len(data)))
    totals = data[draws].sum(1)
    valid = totals[:, 1] > 0
    ratios = totals[valid, 0] / totals[valid, 1]
    return dict(estimate=float(data[:, 0].sum() / data[:, 1].sum()),
                ci95=np.percentile(ratios, [2.5, 97.5]).tolist() if len(ratios) else [None, None])


def summarize_effects(rows, n_boot=1000, seed=SEED):
    buckets = defaultdict(list)
    for row in rows:
        for name, effect in row["effects"].items():
            buckets[row["split"], row["condition"], name].append((row, effect))
    results = {}
    for (split, condition, name), entries in sorted(buckets.items()):
        trials, edits = zip(*entries)
        base, changed, errors, shift = [], [], [], []
        conflict = condition == "incongruent"
        for row, edit in entries:
            ink, word, score = row["ink"], row["word"], row["t0"]
            base.append(score["prediction"] == ink)
            changed.append(edit["prediction"] == ink)
            errors.append(score["prediction"] == word if conflict else not base[-1])
            shift.append(edit["margin"] - edit.get("baseline_margin", margin(score, ink, word)))
        flips = np.logical_and(errors, changed)
        results[f"{split}/{condition}/{name}"] = dict(
            n_trials=len(entries), n_groups=len({r["group_id"] for r in trials}),
            baseline_accuracy=float(np.mean(base)), accuracy=estimate(trials, changed, n_boot, seed),
            delta_accuracy=estimate(trials, np.subtract(changed, base, dtype=float), n_boot, seed),
            baseline_errors=sum(errors), flips=int(flips.sum()),
            rescue=estimate(trials, flips, n_boot, seed, errors),
            margin="ink_minus_word" if conflict else "ink_minus_best_other",
            delta_margin=estimate(trials, shift, n_boot, seed))
    return results


def behavior_summary(rows, n_boot=1000, seed=SEED):
    """Summarize case-merged behavior, preserving Phase 0's matched interference definition."""
    result = {}
    for split in sorted({r["split"] for r in rows}):
        group = [r for r in rows if r["split"] == split]
        for t in (0, 1):
            bucket = [r for r in group if r["template"] == t]
            ink = [r for r in bucket if r["question"] == "ink"]
            conflict = [r for r in ink if r["condition"] == "incongruent"]
            neutral = [r for r in ink if r["condition"] == "neutral"]
            accuracy = {}
            for q, condition in sorted({(r["question"], r["condition"]) for r in bucket}):
                subset = [r for r in bucket if r["question"] == q and r["condition"] == condition]
                accuracy[f"{q}/{condition}"] = estimate(subset, [r["correct"] for r in subset], n_boot, seed)
            result[f"{split}/T{t}"] = dict(
                accuracy=accuracy, interference=behavior._interference(
                    conflict, neutral, n_boot, seed, behavior._answer_logp),
                interference_normalized=behavior._interference(
                    conflict, neutral, n_boot, seed, behavior._normalized_answer_logp),
                n_conflict=len(conflict), word_errors=sum(r["prediction"] == r["word"] for r in conflict))
        t0 = [r for r in group if r["condition"] == "incongruent" and r["question"] == "ink"
              and r["template"] == 0]
        t1 = {(r["group_id"], r["ink"]): r["correct"] for r in group
              if r["question"] == "ink" and r["template"] == 1}
        differences = [int(t1[r["group_id"], r["ink"]]) - int(r["correct"]) for r in t0]
        result[f"{split}/asymmetry"] = estimate(t0, differences, n_boot, seed)
    return result


def _bridge_summary(root, n_boot, seed):
    config = read_json(root / "run.json")["spec"]["config"]
    rows = load_rows(root)
    cells = {}
    for split in TEST_SPLITS:
        for s in SEEDS:
            subset = [r for r in rows if r["split"] == split and r["seed"] == s]
            if not subset:
                continue
            metrics = {}
            for name in subset[0]["projections"]:
                metrics[name] = {
                    metric: estimate(subset, [r["projections"][name][metric] for r in subset], n_boot, seed)
                    for metric in ("cosine", "fractional_projection", "dictionary_max_abs_cosine", "zero")}
            cells[f"{split}/s{s}"] = dict(projections=metrics, delta_z=np.mean(
                [r["delta_z"] for r in subset], axis=0).tolist())
    return dict(k=config["k"], site=config["site"], site_bounded=config.get("site_bounded", False),
                word_intrusion=config["word_intrusion"], cells=cells,
                causal=summarize_effects(rows, n_boot, seed))


def summarize(output, n_boot=1000, seed=SEED):
    root = Path(output)
    frozen = read_selection(root / "head_selection.json")
    trials = []
    coverage = {}
    for mode in ("discover", "test"):
        if not (root / mode / "run.json").exists():
            continue
        cfg = read_json(root / mode / "run.json")["spec"]["config"]
        if mode == "test" and cfg["selection_sha256"] != frozen["sha256"]:
            raise ValueError("Frozen selection differs from test run.")
        rows = load_rows(root / mode)
        check_split(rows, mode == "discover", () if mode == "discover" else frozen["groups"])
        coverage[mode] = dict(expected=len(cfg["groups"]), complete=len({r["group_id"] for r in rows}))
        trials.extend(rows)
    baseline = [dict(r, **r[f"t{t}"], question="ink", answer=r["ink"], template=t,
                     correct=r[f"t{t}"]["prediction"] == r["ink"]) for r in trials for t in (0, 1)]
    result = dict(selection=frozen, coverage=coverage, n_boot=n_boot, seed=seed,
                  max_batch_logit_drift=max((e.get("batch_logit_drift", 0) for r in trials
                                             for e in r["effects"].values()), default=None),
                  behavior=behavior_summary(baseline, n_boot, seed),
                  effects=summarize_effects(trials, n_boot, seed),
                  max_self_abs=max((r["self_abs"] for r in trials if "self_abs" in r), default=None))
    for folder in ("bridge_causal", "bridge"):
        if (root / folder / "run.json").exists():
            result["bridge"] = _bridge_summary(root / folder, n_boot, seed)
            break
    atomic_json(root / "summary.json", result)
    print(f"Saved {root / 'summary.json'} with group coverage {coverage}")
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("discover", "test", "sae-bridge", "summarize"))
    p.add_argument("--data", type=Path, default=DATA)
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--max-groups", type=int, help="Fixed smoke subset per split")
    p.add_argument("--device", default="cuda")
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--sae-root", type=Path, default=SAE_ROOT)
    p.add_argument("--prepared", type=Path, default=PREPARED)
    p.add_argument("--causal-gpu", action="store_true")
    p.add_argument("--bridge-k", type=int, choices=BUDGETS, default=8)
    args = p.parse_args(argv)
    if args.command == "summarize":
        summarize(args.output, args.n_boot, args.seed)
        return
    backend = None
    if args.command != "sae-bridge" or args.causal_gpu:
        backend = load_stroop_backend(QWEN2_MODEL, QWEN2_REVISION, args.device, args.dtype)
    if args.command == "sae-bridge":
        sae_bridge(args.data, args.output, args.sae_root, args.prepared, backend=backend,
                   k=args.bridge_k, max_groups=args.max_groups, seed=args.seed)
    else:
        run_circuit(args.data, args.output, backend, args.command, max_groups=args.max_groups,
                    seed=args.seed, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
