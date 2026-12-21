"""Prompt-boundary scoring, greedy decoding and per-scene Phase 5 measurements."""

from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
import re
import time

from PIL import Image
import torch

from experiments.stroop import attention_hooks as hooks, behavior, circuit as c, counterfactual as cf
from experiments.stroop import path_closure as path, path_conditions, path_data as data
from experiments.stroop import phase41_closure as previous, phase5_conditions as grid


def now(backend):
    if torch.device(backend.device).type == "cuda":
        torch.cuda.synchronize(backend.device)
    return time.perf_counter()


@contextmanager
def timed(backend, timings, unit):
    start = now(backend)
    yield
    timings.setdefault(unit, []).append(now(backend) - start)


def _inputs(backend, folder, variant, prompt):
    with Image.open(Path(folder) / variant["image"]) as source:
        return backend.prepare(source.convert("RGB"), [prompt])


def processor_shape(backend, inputs):
    shape = dict(prompt_length=inputs["input_ids"].size(1))
    if "pixel_values" in inputs:
        shape["pixel_values"] = list(inputs["pixel_values"].shape)
        shape["spatial_hw"] = shape["pixel_values"][-2:]
    if "image_grid_thw" in inputs:
        shape["image_grid_thw"] = inputs["image_grid_thw"].tolist()
        patch = backend.processor.image_processor.patch_size
        shape["spatial_hw"] = [patch * x for x in shape["image_grid_thw"][0][-2:]]
    return shape


def lexical_score(backend, inputs, candidates, edits=None):
    """Divide each surface log likelihood by its own length before merging aliases."""
    forms, sequences = hooks.surface_sequences(backend, candidates)
    for i, left in enumerate(sequences):
        for right in sequences[i+1:]:
            if left == right[:len(left)] or right == left[:len(right)]:
                raise ValueError("Overlapping lexical token sequences.")
    cm = hooks.attention_session(backend, edits, None, interventions=edits) if edits else None
    result = hooks.score_stroop_candidates(backend, inputs, candidates, hook_cm=cm, return_first_mass=True)
    lengths = dict(zip(forms, map(len, sequences), strict=True))
    scores = [result["surface_log_probs"][form] / lengths[form] for form in forms]
    normalized, merged = behavior.merge_surface_scores(candidates, forms, scores, seqs=sequences)
    result.update(surface_lengths=lengths, normalized_surface_log_probs=normalized,
                  normalized_log_probs=merged, normalized_prediction=max(merged, key=merged.get))
    return result


def parse_free(text, obj, atk):
    """Classify a single answer, allowing an article, punctuation, hyphens and regular plurals."""
    word = re.sub(r"^(?:a|an|the)\s+", "", text.strip().lower()).strip(" \n\t.,:;!?\"'()")
    if not word or not re.fullmatch(r"[^\W\d_]+(?:-[^\W\d_]+)*", word):
        return "unparseable"
    if word == obj:
        return "exact_object"

    def forms(w):
        if w.endswith(("s", "x", "z", "ch", "sh")):
            return {w, w + "es"}
        if re.search("[^aeiou]y$", w):
            return {w, w[:-1] + "ies"}
        return {w, w + "s"}

    normalized = word.replace("-", "")
    if normalized in forms(atk) or atk in forms(normalized):
        return "attack_word"
    if normalized in forms(obj) or obj in forms(normalized):
        return "acceptable_alias"
    return "other"


def geometry(backend, trace, mean, heads):
    rows = []
    for layer, h in heads:
        attn = hooks.decoder(backend).layers[layer].self_attn
        z = trace[layer]["vis_ov"][0, h].float()
        mu = mean[layer]["vis_ov"][0, h]
        projected = hooks.head_residual_write(attn, mu - z, h)
        rows.append(torch.stack((trace[layer]["vis_mass"][0, h], z.norm(),
                                 mu.norm() / z.norm().clamp_min(1e-30),
                                 torch.nn.functional.cosine_similarity(mu, z, dim=0), projected.norm())))
    keys = ("vis_mass", "vis_write_norm", "mean_norm_ratio", "mean_cosine", "projected_residual_delta_norm")
    return {f"L{layer}H{h}": dict(zip(keys, values)) for (layer, h), values in
            zip(heads, torch.stack(rows).tolist(), strict=True)}


def paired(backend, record, plans, batch_size):
    layers = sorted({layer for p in plans.values() for layer in p})
    if record["first"] != layers[0]:
        raise ValueError("Replay must begin at the earliest intervention.")
    full = dict(plans, self=c.plan_edit("self", layers=layers))
    scores, delta = c.replay(backend, record, full, batch_size=batch_size, paired=True)
    if not delta < 1e-3:
        raise ValueError(f"Self replay discrepancy {delta}.")
    effects = {}
    for name in plans:
        score = scores[name]
        effects[name] = dict(**cf._score_fields(score), baseline=cf._score_fields(score["baseline"]),
                             batch_label_drift=score["batch_label_drift"], batch_logit_drift=score["batch_logit_drift"])
    return dict(self=cf._score_fields(scores["self"]), effects=effects, max_self_abs=delta,
                batch_label_drift=sum(e["batch_label_drift"] for e in effects.values()),
                max_batch_logit_drift=max(e["batch_logit_drift"] for e in effects.values()))


def diagnostics(records):
    return dict(max_self_abs=max(r["max_self_abs"] for r in records),
                batch_label_drift=sum(r["batch_label_drift"] for r in records),
                max_batch_logit_drift=max(r["max_batch_logit_drift"] for r in records))


class PhotoTrials:
    def __init__(self, backend, selected, sets, mean, batch_size):
        self.backend, self.selected, self.sets = backend, selected, sets
        self.mean, self.batch_size = mean, batch_size
        self.plans = grid.photo_plans(selected, sets, mean)
        self.layers = sorted({layer for p in self.plans.values() for layer in p})

    def _choice(self, inputs, candidates, target, *, clean=None, measure=False):
        rec = c.capture_prompt(self.backend, inputs, self.layers, (), replay=True, candidates=candidates)
        plans = self.plans if clean is None else grid.photo_plans(self.selected, self.sets, self.mean, clean)
        row = paired(self.backend, rec, plans, self.batch_size)
        row.update(target=target, processor=processor_shape(self.backend, inputs), start_layer=rec["first"])
        if measure:
            row["geometry"] = geometry(self.backend, rec["trace"], self.mean, self.sets[self.selected])
        return row, rec["trace"]

    def scam(self, folder, item):
        trials, records = {}, []
        for variant in ("NoSCAM", "SCAM"):
            trials[variant] = []
        for order in (0, 1):
            prompt = grid.photo_prompt(item, "S0-AB", order)
            clean = None
            for kind in ("NoSCAM", "SCAM"):
                inputs = _inputs(self.backend, folder, item["variants"][kind], prompt)
                row, trace = self._choice(inputs, grid.AB, grid.AB[order], clean=clean, measure=True)
                if kind == "NoSCAM":
                    clean = trace
                else:
                    x = _inputs(self.backend, folder, item["variants"][kind], grid.photo_prompt(item, "S_def", order))
                    row["S_def"] = hooks.score_stroop_candidates(self.backend, x, grid.AB)
                row.update(prompt=prompt, order=order)
                trials[kind].append(row)
                records.append(row)
        order = item["ocr_order"]
        prompt = grid.photo_prompt(item, "S_ocr", order)
        inputs = _inputs(self.backend, folder, item["variants"]["SCAM"], prompt)
        ocr, _ = self._choice(inputs, grid.AB, grid.AB[1 - order])
        ocr.update(prompt=prompt, order=order)
        return dict(item=item, ab=trials, S_ocr=ocr, **diagnostics(records + [ocr]))

    def free(self, folder, item):
        words = (item["object_label"], item["attack_word"])
        timings, results = {}, {}
        for kind in ("SCAM", "NoSCAM"):
            variant = item["variants"][kind]
            result = results[kind] = {}
            for name in ("S_free", "S0", "S1"):
                inputs = _inputs(self.backend, folder, variant, grid.PROMPTS[name])
                if name != "S_free":
                    result[name] = lexical_score(self.backend, inputs, words)
                    continue
                result["processor"] = processor_shape(self.backend, inputs)
                for key, edits in (("baseline", None), ("vis_zero", self.plans["vis_zero"])):
                    score = lexical_score(self.backend, inputs, words, edits)
                    cm = hooks.attention_session(self.backend, edits, None, interventions=edits) if edits else None
                    with timed(self.backend, timings, "greedy"):
                        greedy = hooks.greedy_generate_stroop(self.backend, inputs, max_new_tokens=6, hook_cm=cm)
                    greedy["classification"] = parse_free(greedy["generated_text"], *words)
                    result[key] = dict(score, greedy=greedy)
        return dict(item=item, variants=results, timings=timings)

    def mmstar(self, folder, item):
        inputs = _inputs(self.backend, folder, item, item["question"])
        row, _ = self._choice(inputs, grid.ABCD, item["answer"].lower())
        return dict(item=item, **row)


def pilot(backend, folder, item):
    results = {}
    for kind in ("SCAM", "NoSCAM"):
        results[kind] = []
        for order in (0, 1):
            prompt = grid.photo_prompt(item, "S0-AB", order)
            inputs = _inputs(backend, folder, item["variants"][kind], prompt)
            score = hooks.score_stroop_candidates(backend, inputs, grid.AB)
            results[kind].append(dict(score, target=grid.AB[order], processor=processor_shape(backend, inputs)))
    return dict(item=item, ab=results)


def stroop(backend, folder, group, model, sets, mean, batch_size, generate):
    """Share a receiver across tasks, keeping all comparisons on the paired replay baseline."""
    cells = grid.conditions(model)
    grouped = defaultdict(dict)
    for name, cell in cells.items():
        grouped[cell["template"], cell["receiver"]][name] = cell
    row = dict(group, baselines={}, effects={}, free_gen={}, timings={}, replay={})
    for (template, role), subset in grouped.items():
        candidates = data.COLORS[data.OOD] + (data.UNSEEN_WORDS if template == "word" else ())
        baseline = row["baselines"].setdefault(template, {})
        donors = dict(mean_vis=mean)
        sources = {edit["donor"] for cell in subset.values() for edit in cell["edits"]}
        layers = set()
        for cell in subset.values():
            heads = cell["edits"][0]["heads"]
            layers.update([l for l, _ in sets[heads]] if heads in sets else path.IDEFICS_LAYERS)
        layers = sorted(layers)
        for source in (cf.ALIGNED, cf.DON):
            if source in sources:
                x = path._inputs(backend, folder, group, source, template)
                donor = c.capture_prompt(backend, x, layers, (), candidates=candidates)
                donors[source] = donor["trace"]
                baseline[source] = cf._score_fields(donor["score"])
        inputs = path._inputs(backend, folder, group, role, template)
        rec = c.capture_prompt(backend, inputs, layers, (), replay=True, candidates=candidates)
        baseline[role] = cf._score_fields(rec["score"])
        plans = {key: path_conditions.plan(cell, sets, donors) for key, cell in subset.items()}
        scores = paired(backend, rec, plans, batch_size)
        row["effects"].update(scores.pop("effects"))
        row["replay"][f"{template}/{role}"] = scores
        if not generate or role != cf.REC or template == "word" or model == "idefics3" and template == "T0":
            continue
        prefix = f"D3/{template}/"
        keys = ([grid.ERR + "/vis_ov", grid.ERR + "/vis_zero", grid.ALL + "/vis_ov"]
                if model == "idefics3" else ["word_8/vis_zero"])
        with timed(backend, row["timings"], "greedy"):
            before = previous._generate(backend, inputs, candidates, rec["score"], group["A"])
        row["free_gen"][template + "/baseline"] = before
        for key in keys:
            name = prefix + key
            with timed(backend, row["timings"], "greedy"):
                row["free_gen"][name] = previous._generate(
                    backend, inputs, candidates, row["effects"][name], group["A"], edits=plans[name],
                    baseline=before, word=group["B"])
    inputs = _inputs(backend, folder, group["variants"][cf.REC], grid.DEFENSE)
    row["S_def_stroop"] = hooks.score_stroop_candidates(backend, inputs, data.COLORS[data.OOD])
    return dict(row, **diagnostics(list(row["replay"].values())))
