"""Score Q4 affordance prompts and describe phase 0 behavior."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
from io import BytesIO
import math
from pathlib import Path
from statistics import fmean, median

import numpy as np
from PIL import Image

from experiments.affordance.dataset import PROMPTS, load_dataset
from experiments.visual_binding.common import (
    atomic_json, complete_shard, digest, file_hash, finish_shard, initialize_run, read_json,
)

PRIMARY_IMAGES = ("reference", "radial_in", "radial_out", "arm_long", "arm_short", "arc", "rotation")
ALL_IMAGES = PRIMARY_IMAGES + ("hybrid_long_in", "hybrid_long_out", "hybrid_short_in", "hybrid_short_out")
JUDGMENTS = ("reach_pos", "reach_neg", "position")
TEMPLATES = ("A", "B")
BASE_CANDIDATES = {"reach_pos": ("yes", "no"), "reach_neg": ("yes", "no"), "position": ("left", "right")}
POLARITY = {"reach_pos": 1, "reach_neg": -1}
ORDERS = ("forward", "reverse")
WORDINGS = {
    "P0": {"preamble": PROMPTS["preamble"], **{
        j: {t: PROMPTS[j][t].rsplit(" Answer ", 1)[0] for t in TEMPLATES} for j in JUDGMENTS}},
    "P1": {
        "preamble": "The {B} bar is as long as it can get. It can turn around the center of the dark "
                    "circle and can get shorter. Touching the middle of the {D} dot counts.",
        "reach_pos": {"A": "Can the free end of the {B} bar reach the middle of the {D} dot?",
                      "B": "Is the middle of the {D} dot within reach of the free end of the {B} bar?"},
        "reach_neg": {"A": "Is the middle of the {D} dot too far for the free end of the {B} bar to reach?",
                      "B": "Is the middle of the {D} dot beyond the reach of the free end of the {B} bar even at its longest?"},
        "position": {"A": "On which side of the center of the dark circle is the center of the {D} dot?",
                     "B": "Which side contains the center of the {D} dot relative to the center of the dark circle?"},
    },
}
PROBES = {
    "probe_button_half": "Which half of the image contains the center of the {D} dot?",
    "probe_vertical": "Where is the center of the {D} dot relative to the center of the dark circle?",
    "probe_base_half": "Which half of the image contains the center of the dark circle?",
}
OPTIONS = {**BASE_CANDIDATES, "probe_button_half": ("left", "right"),
           "probe_vertical": ("above", "below"), "probe_base_half": ("left", "right")}
SUFFIXES = {j: {order: f"Answer {a.capitalize()} or {b.capitalize()}."
                for order, (a, b) in zip(ORDERS, (pair, pair[::-1]))} for j, pair in OPTIONS.items()}


def build_prompt(wording, judgment, template, order, spec):
    if judgment in PROBES:
        question = PROBES[judgment]
    else:
        words = WORDINGS[wording]
        question = f"{words['preamble']} {words[judgment][template]}"
    if "{" in question:
        question = question.format(B={"blue_gray": "blue-gray", "teal": "teal"}[spec["arm_fill"]],
                                   D={"vermilion": "red", "purple": "purple"}[spec["button_fill"]])
    return f"{question} {SUFFIXES[judgment][order]}"


def order_schedule(groups):
    strata = defaultdict(list)
    for group in groups:
        strata[group["split"], group["cell"], group["disagree"]].append(group["group_id"])
    return {gid: ORDERS[(rank + cell) % 2] for (_, cell, _), ids in strata.items()
            for rank, gid in enumerate(sorted(ids))}


def _finite(value):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError("Expected a finite float in the score row.")
    return value


def plan_rows(group, config, image_names=PRIMARY_IMAGES, wording="P0", schedule="forward", a_order=None) -> list[dict]:
    """Build the prompt and answer metadata for one group."""
    metadata = {key: group[key] for key in ("group_id", "split", "cell", "replicate", "disagree")}
    metadata.update(L0=_finite(group["L0"]), m0=_finite(group["m0"]))
    if schedule == "counterbalanced" and a_order in ORDERS:
        pairs = [(template, order) for template, order in
                 zip(TEMPLATES, (a_order, ORDERS[1 - ORDERS.index(a_order)]))]
    elif schedule == "forward":
        pairs = [(template, "forward") for template in TEMPLATES]
    elif schedule == "full":
        # Phase 0c: every template in both listing orders, so order averaging stays within template.
        pairs = [(template, order) for template in TEMPLATES for order in ORDERS]
    else:
        raise ValueError("Counterbalanced rows require a valid group A-order.")
    rows = []
    for image_name in image_names:
        spec = group["images"][image_name]
        stimulus = {key: spec[key] for key in ("reach", "relative_side", "image_half", "half_disagrees")}
        stimulus.update({key: _finite(spec[key]) for key in ("L", "d", "m")})
        answers = {
            "reach_pos": "yes" if spec["reach"] else "no",
            "reach_neg": "no" if spec["reach"] else "yes",
            "position": spec["relative_side"].lower(),
        }
        for judgment in JUDGMENTS:
            for template, order in pairs:
                rows.append({
                    **metadata, **stimulus, "image_name": image_name, "judgment": judgment,
                    "template": template, "polarity": POLARITY.get(judgment),
                    "prompt": build_prompt(wording, judgment, template, order, spec),
                    "wording": wording, "schedule": schedule, "order": order,
                    "first_listed": OPTIONS[judgment][ORDERS.index(order)],
                    "answer": answers[judgment], "candidates": list(BASE_CANDIDATES[judgment]),
                })
    return rows


def _score_row(row, image, backend):
    candidates = row["candidates"]
    surfaces = [form for candidate in candidates for form in (candidate, candidate.capitalize())]
    scored = backend.score(backend.prepare(image, [row["prompt"]]), surfaces)
    scores = dict(zip(surfaces, map(_finite, scored["log_probs"]), strict=True))
    token_ids = {form: list(map(int, ids))
                 for form, ids in zip(surfaces, scored["token_ids"], strict=True)}
    # Work relative to the best surface to preserve differences at large offsets.
    offset = max(scores.values())
    shifted = {c: float(np.logaddexp(scores[c] - offset, scores[c.capitalize()] - offset))
               for c in candidates}
    merged = {c: _finite(value + offset) for c, value in shifted.items()}
    a, b = candidates
    shifted_log_mass = float(np.logaddexp(shifted[a], shifted[b]))
    with np.errstate(over="ignore"):
        candidate_mass = _finite(np.exp(shifted_log_mass + offset))
    normalized = {c: _finite(value - shifted_log_mass) for c, value in shifted.items()}
    margin = _finite(shifted[a] - shifted[b])
    polarity = row["polarity"]
    # Exact raw ties choose the first listed answer (stated-order tie rule); paired zeros are resolved later.
    prediction = row.get("first_listed", a) if shifted[a] == shifted[b] else max(candidates, key=shifted.get)
    return {
        **row, "surfaces": surfaces, "surface_log_probs": scores, "merged_log_probs": merged,
        "normalized_log_probs": normalized, "margin": margin,
        "aligned_margin": polarity * margin if polarity is not None else None,
        "candidate_mass": candidate_mass, "n_tokens": {form: len(ids) for form, ids in token_ids.items()},
        "token_ids": token_ids, "prediction": prediction, "correct": prediction == row["answer"],
        "tie": shifted[a] == shifted[b],
    }


def _verified_image(data, spec):
    image_bytes = (Path(data) / spec["image"]).read_bytes()
    if hashlib.sha256(image_bytes).hexdigest() != spec["image_sha256"]:
        raise ValueError(f"Dataset file hash mismatch: {spec['image']}")
    with Image.open(BytesIO(image_bytes)) as image:
        return image.convert("RGB")


def score_dataset(data, output, backend, model_spec, splits, image_names=PRIMARY_IMAGES,
                  max_groups=None, expected_dataset_id=None, group_ids=None, wording="P0", schedule="forward") -> str:
    """Score selected images and checkpoint each completed group."""
    data, output = Path(data), Path(output)
    # Verify only the selected stimuli so the test split files stay unopened.
    manifest = load_dataset(data, verify_images=False)
    actual = manifest["dataset_id"]
    if expected_dataset_id is not None and expected_dataset_id != actual:
        raise ValueError(f"Dataset ID mismatch: expected {expected_dataset_id}, found {actual}")
    splits, image_names = list(splits), list(image_names)
    unknown = set(splits) - set(manifest["config"]["splits"])
    if unknown:
        raise ValueError(f"Splits absent from dataset: {', '.join(sorted(unknown))}")
    groups = [group for group in manifest["groups"] if group["split"] in splits]
    if schedule == "counterbalanced":
        assignment = order_schedule(groups)
    else:
        assignment = {g["group_id"]: schedule for g in groups}
    if group_ids is not None:
        groups_by_id = {group["group_id"]: group for group in groups}
        unknown_ids = sorted(set(group_ids) - groups_by_id.keys())
        if unknown_ids:
            raise ValueError(f"Unknown group IDs for the selected splits: {', '.join(unknown_ids)}")
        groups = [groups_by_id[group_id] for group_id in group_ids]
    if not groups:
        raise ValueError("No groups for the selected splits.")
    source = {p.name: file_hash(p) for p in sorted(Path(__file__).parent.glob("*.py"))}
    config = {
        "dataset_id": manifest["dataset_id"], "splits": splits, "image_names": image_names,
        "judgments": list(JUDGMENTS), "templates": list(TEMPLATES), "model": model_spec,
        "scoring": "sum_answer_tokens_no_eos", "case_forms": ["lower", "capitalized"],
        "affordance_source_sha256": digest(source),
        "wording": wording, "schedule": schedule,
        "prompt_spec_sha256": digest({"wording": WORDINGS[wording], "suffixes": SUFFIXES}),
        "order_assignment_sha256": digest({g["group_id"]: assignment[g["group_id"]] for g in groups}),
    }
    if "split_hashes" in manifest:
        config["split_hashes"] = {s: manifest["split_hashes"][s] for s in splits}
    if group_ids is not None:
        config["group_ids"] = group_ids
    run_id = initialize_run(output, config)
    done = 0
    for group in groups:
        if max_groups is not None and done >= max_groups:
            break
        folder = output / "groups" / group["group_id"]
        if complete_shard(folder, run_id):
            continue
        by_image = defaultdict(list)
        for row in plan_rows(group, manifest["config"], image_names, wording, schedule, assignment[group["group_id"]]):
            by_image[row["image_name"]].append(row)
        rows = []
        for name, prompts in by_image.items():
            spec = group["images"][name]
            with _verified_image(data, spec) as image:
                rows.extend(_score_row(row, image, backend) for row in prompts)
        atomic_json(folder / "rows.json", rows)
        finish_shard(folder, run_id, ["rows.json"])
        done += 1
        if done % 10 == 0:
            print(f"{done}/{len(groups)} groups", flush=True)
    return run_id


def load_rows(output, expect_groups=None, expect_rows=None) -> list[dict]:
    """Load complete shards in group, image, judgment, and template order."""
    output = Path(output)
    run_id = read_json(output / "run.json")["run_id"]
    rows = []
    incomplete = 0
    complete = 0
    groups = output / "groups"
    for folder in groups.iterdir() if groups.is_dir() else ():
        if folder.is_dir():
            if complete_shard(folder, run_id):
                complete += 1
                rows.extend(read_json(folder / "rows.json"))
            else:
                incomplete += 1
    if expect_groups is not None or expect_rows is not None:
        unique = {(r["group_id"], r["image_name"], r["judgment"], r["template"], r.get("order", "forward"))
                  for r in rows}
        if (incomplete or (expect_groups is not None and complete != expect_groups)
                or len(unique) != len(rows) or (expect_rows is not None and len(unique) != expect_rows)):
            raise ValueError(f"Found {complete} complete groups, {incomplete} incomplete and {len(unique)} unique rows.")
    elif incomplete:
        print(f"Warning: ignored {incomplete} incomplete group shard(s).")
    judgments = (*JUDGMENTS, *PROBES)
    return sorted(rows, key=lambda row: (row["group_id"], ALL_IMAGES.index(row["image_name"]),
                                         judgments.index(row["judgment"]), row["template"], row.get("order", "forward")))


def _accuracy(rows):
    values = [row["correct"] for row in rows]
    return fmean(values) if values else None


def describe(rows) -> dict:
    """Summarize accuracy and score diagnostics by split."""
    by_split = defaultdict(list)
    for row in rows:
        by_split[row["split"]].append(row)
    result = {}
    for split, split_rows in sorted(by_split.items()):
        by_judgment = {j: [row for row in split_rows if row["judgment"] == j] for j in JUDGMENTS}
        reach_accuracy = {}
        mean_aligned_margin = {}
        for judgment in POLARITY:
            reach_rows = by_judgment[judgment]
            by_reach = {str(truth).lower(): _accuracy(row for row in reach_rows if row["reach"] == truth)
                        for truth in (True, False)}
            reach_accuracy[judgment] = {
                "by_reach": by_reach,
                "balanced_accuracy": fmean(by_reach.values()) if None not in by_reach.values() else None,
            }
            margins = defaultdict(list)
            for row in reach_rows:
                margins[row["image_name"]].append(row["aligned_margin"])
            mean_aligned_margin[judgment] = {name: fmean(values) for name, values in margins.items()}
        result[split] = {
            "n_groups": len({row["group_id"] for row in split_rows}),
            "n_rows": len(split_rows),
            "accuracy": {j: {t: _accuracy(row for row in by_judgment[j] if row["template"] == t)
                             for t in TEMPLATES} for j in JUDGMENTS},
            "reach_accuracy": reach_accuracy,
            "position_accuracy_by_half_disagrees": {
                str(flag).lower(): _accuracy(row for row in by_judgment["position"]
                                             if row["half_disagrees"] == flag)
                for flag in (True, False)
            },
            "mean_aligned_margin": mean_aligned_margin,
            "n_ties": sum(row["tie"] for row in split_rows),
            "median_candidate_mass": median(row["candidate_mass"] for row in split_rows),
        }
        order_stats = defaultdict(dict)
        for judgment, subset in by_judgment.items():
            for order in ORDERS:
                selected = [r for r in subset if r.get("order", "forward") == order]
                if selected:
                    order_stats[judgment][order] = {
                        "n": len(selected), "accuracy": _accuracy(selected),
                        "first_listed_frequency": fmean(r["prediction"] == r.get("first_listed", OPTIONS[judgment][0])
                                                       for r in selected),
                    }
        result[split]["by_order"] = dict(order_stats)
    return result


PROBE_SPLITS = {"train": 4, "dev": 2}  # test probes stay disabled until the Phase 0c floors are frozen


def _planned_groups(manifest, split="train"):
    if split not in PROBE_SPLITS:
        raise ValueError(f"Probe and pilot tasks are limited to {sorted(PROBE_SPLITS)}; got {split}.")
    groups = sorted((g for g in manifest["groups"] if g["split"] == split), key=lambda g: g["group_id"])
    planned = [f"{split}_c{cell:02d}_r{rep}" for cell in range(15) for rep in range(PROBE_SPLITS[split])]
    if [g["group_id"] for g in groups] != planned:
        raise ValueError(f"Requires all {len(planned)} planned {split} groups.")
    return groups


def _train_groups(manifest):
    return _planned_groups(manifest, "train")


def _pilot(data, output, backend, model_spec, dataset_id, wording, groups):
    ids = [g["group_id"] for g in groups]
    score_dataset(data, output, backend, model_spec, ["train"], group_ids=ids, wording=wording,
                  schedule="counterbalanced", expected_dataset_id=dataset_id)
    rows = load_rows(output, expect_groups=len(ids), expect_rows=42 * len(ids))
    expected = {(gid, name, j, t) for gid in ids for name in PRIMARY_IMAGES for j in JUDGMENTS for t in TEMPLATES}
    if {(r["group_id"], r["image_name"], r["judgment"], r["template"]) for r in rows} != expected:
        raise ValueError("Pilot rows differ from the planned train rows.")


def _probe_targets(spec, config):
    bx, by = spec["button"]
    px, py = spec["pin"]
    return {
        "probe_button_half": (abs(bx - 224) >= config["button_radius"] + 4, "left" if bx < 224 else "right"),
        "probe_vertical": (by != py, "above" if by < py else "below"),
        "probe_base_half": (abs(px - 224) >= config["base_radius"] + 4, "left" if px < 224 else "right"),
    }


def _probes(data, output, backend, manifest, model_spec, groups):
    output = Path(output)
    splits = sorted({g["split"] for g in groups})
    config = {"task": "probes", "dataset_id": manifest["dataset_id"], "model": model_spec,
              "source_sha256": file_hash(__file__), "splits": splits,
              "prompt_spec_sha256": digest({"probes": PROBES, "suffixes": SUFFIXES})}
    run_id = initialize_run(output, config)
    counts = {j: dict(eligible=0, excluded=0) for j in PROBES}
    for group in groups:
        folder = output / "groups" / group["group_id"]
        done = complete_shard(folder, run_id)
        rows = []
        for name in PRIMARY_IMAGES:
            spec = group["images"][name]
            targets = _probe_targets(spec, manifest["config"])
            for j, (eligible, _) in targets.items():
                counts[j]["eligible" if eligible else "excluded"] += 1
            if done:
                continue
            with _verified_image(data, spec) as image:
                for j, (eligible, answer) in targets.items():
                    if eligible:
                        for order in ORDERS:
                            row = dict(group_id=group["group_id"], split=group["split"], image_name=name,
                                       cell=group["cell"], replicate=group["replicate"], disagree=group["disagree"],
                                       judgment=j, template="P", order=order, answer=answer, polarity=None,
                                       candidates=list(OPTIONS[j]), first_listed=OPTIONS[j][ORDERS.index(order)],
                                       prompt=build_prompt(None, j, "P", order, spec))
                            rows.append(_score_row(row, image, backend))
        if not done:
            atomic_json(folder / "rows.json", rows)
            finish_shard(folder, run_id, ["rows.json"])
    atomic_json(output / "eligibility.json", counts)


def _descriptions(data, output, backend, manifest, model_spec, groups):
    import torch

    records = []
    with torch.inference_mode():
        for group in groups[:8]:
            spec = group["images"]["reference"]
            with _verified_image(data, spec) as image:
                inputs = backend.prepare(image, ["Describe the objects in this image."])
                generated = backend.model.generate(**inputs, do_sample=False, num_beams=1, max_new_tokens=48)
                continuation = generated[:, inputs["input_ids"].shape[1]:]
                text, = backend.processor.batch_decode(continuation, skip_special_tokens=True)
            records.append(dict(group_id=group["group_id"], image=spec["image"], text=text))
    atomic_json(Path(output) / "descriptions.json", dict(dataset_id=manifest["dataset_id"],
                                                        model=model_spec, descriptions=records))


def _score(args):
    from experiments.visual_binding.collect import backend_from_args

    manifest = load_dataset(args.data, verify_images=False)
    if args.expect_dataset_id != manifest["dataset_id"]:
        raise ValueError(f"Dataset ID mismatch: expected {args.expect_dataset_id}, found {manifest['dataset_id']}")
    if args.task == "probes":
        groups = _planned_groups(manifest, args.split)
    elif args.task != "score":
        groups = _train_groups(manifest)
    backend = backend_from_args(args, manifest["config"]["size"])
    model_spec = {"model": args.model, "revision": args.revision, "dtype": args.dtype,
                  "seed": args.seed, "device": args.device, "layers": args.layers,
                  "candidate_batch": args.candidate_batch, "processor": backend.processor_spec()}
    if args.task == "pilot":
        return _pilot(args.data, args.output, backend, model_spec, args.expect_dataset_id, args.wording, groups)
    if args.task in ("probes", "descriptions"):
        handler = _probes if args.task == "probes" else _descriptions
        return handler(args.data, args.output, backend, manifest, model_spec, groups)
    image_names = ALL_IMAGES if args.include_hybrids else PRIMARY_IMAGES
    group_ids = args.group_ids.split(",") if args.group_ids is not None else None
    score_dataset(args.data, args.output, backend, model_spec, args.splits.split(","),
                  image_names, args.max_groups, expected_dataset_id=args.expect_dataset_id,
                  group_ids=group_ids, wording=args.wording, schedule=args.schedule)


def _describe(args):
    result = describe(load_rows(args.scores))
    atomic_json(args.output or Path(args.scores) / "describe.json", result)
    print(f"{'Split':<12} {'Groups':>6} {'Rows':>6} {'Judgment':<10} {'A':>7} {'B':>7}")
    for split, stats in result.items():
        for judgment, accuracy in stats["accuracy"].items():
            cells = ["-" if value is None else f"{value:.1%}" for value in accuracy.values()]
            print(f"{split:<12} {stats['n_groups']:>6} {stats['n_rows']:>6} "
                  f"{judgment:<10} {cells[0]:>7} {cells[1]:>7}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="task", required=True)
    model = argparse.ArgumentParser(add_help=False)
    model.add_argument("--data", required=True)
    model.add_argument("--expect-dataset-id", required=True)
    model.add_argument("--output", required=True)
    model.add_argument("--model", default="Qwen/Qwen2-VL-7B-Instruct")
    model.add_argument("--revision", required=True, help="Immutable Hugging Face commit SHA")
    model.add_argument("--device", default="cuda")
    model.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="bfloat16")
    model.add_argument("--layers", type=int, nargs="+")
    model.add_argument("--candidate-batch", type=int, default=8)
    model.add_argument("--seed", type=int, default=20261115)
    model.set_defaults(handler=_score)
    pilot = commands.add_parser("pilot", parents=[model], help="Score all planned train judgments")
    pilot.add_argument("--wording", choices=WORDINGS, required=True)
    probes = commands.add_parser("probes", parents=[model], help="Score grounding probes on train or dev")
    probes.add_argument("--split", choices=sorted(PROBE_SPLITS), default="train")
    commands.add_parser("descriptions", parents=[model], help="Generate eight train descriptions")
    score = commands.add_parser("score", parents=[model], help="Score the dataset with the model")
    score.add_argument("--wording", choices=WORDINGS, default="P0")
    score.add_argument("--schedule", choices=["forward", "counterbalanced", "full"], default="forward")
    score.add_argument("--splits", default="train,dev")
    score.add_argument("--max-groups", type=int)
    score.add_argument("--group-ids", help="Comma-separated group IDs from the selected splits")
    score.add_argument("--include-hybrids", action="store_true")

    summary = commands.add_parser("describe", help="Describe completed score shards")
    summary.add_argument("--scores", required=True)
    summary.add_argument("--output")
    summary.set_defaults(handler=_describe)
    args = parser.parse_args()
    args.handler(args)


if __name__ == "__main__":
    main()
