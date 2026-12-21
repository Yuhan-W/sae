"""Stage, run and summarize the Phase 5 matched nomination and transfer experiments."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path
from tempfile import NamedTemporaryFile
import time

import numpy as np
import torch

from experiments.stroop import attention_hooks as hooks, circuit as c, counterfactual as cf
from experiments.stroop import path_closure as path, path_data as data, phase41_closure as previous
from experiments.stroop import phase5_conditions as grid, phase5_datasets as photos, phase5_trials as trials
from experiments.stroop.phase5_datasets import SEED
from experiments.visual_binding.common import atomic_json, digest, file_hash, read_json

OUTPUT = Path("runs/q2_stroop/phase5")
DATA_ROOT = Path("data/stroop/phase5")
SCAM_DIR = f"scam_120_seed{SEED}"
MMSTAR_DIR = f"mmstar_120_seed{SEED}"


def folders(root):
    return {k: Path(root) / v.name for k, v in data.PHASE5_DATA.items()}


def prepare_datasets(data_root=DATA_ROOT, *, scam_zip=None, mmstar_tsv=None, max_stroop=None,
                     max_scam=None, max_mmstar=None, n_cal=24):
    root = Path(data_root)
    manifests = {}
    for split, folder in folders(root).items():
        count = max_stroop
        if split in (data.DEV, data.DEV_EXT) and count is not None:
            count = max(30, count)
        manifests[split] = data.generate(folder, split, count, archived=split in data.DATA)
    data.check_disjoint(manifests[data.DEV_EXT], manifests[data.OOD_FRESH])
    if manifests[data.DEV_EXT]["groups"][:30] != manifests[data.DEV]["groups"]:
        raise ValueError("Inconsistent archived discovery scenes.")
    manifests["scam"] = photos.build_scam_dataset(root / SCAM_DIR, scam_zip=scam_zip, n_cal=n_cal,
                                                 n_main=min(120, max_scam or 120))
    manifests["mmstar"] = photos.build_mmstar_dataset(root / MMSTAR_DIR, mmstar_tsv=mmstar_tsv,
                                                      n_items=min(120, max_mmstar or 120))
    for name, manifest in manifests.items():
        print(f"{name} {manifest['dataset_id']}", flush=True)
    return manifests


def _shards(backend, root, config, items, unit, function):
    def measure(item):
        start = trials.now(backend)
        row = function(item)
        elapsed = trials.now(backend) - start
        times = row.setdefault("timings", {})
        times[unit] = [elapsed - sum(times.get("greedy", []))]
        return row

    spec = dict(config, unit=unit, groups=[g["group_id"] for g in items])
    run_id = path._shards(root, spec, items, measure)
    return run_id, path._rows(root)


def behavior_gate(backend, root, folder, manifest, groups):
    split = manifest["config"]["design"]
    directory = root / "behavior" / split
    config = previous._config(backend, "idefics3", manifest, groups, 1)
    candidates = manifest["config"]["candidates"]
    if not backend.include_leading_space or config["n_distinct_sequences"] != 4 * len(candidates["word"]):
        raise ValueError("Four distinct surface sequences per word are required for Idefics3.")
    prompts = (("T0", cf.ALIGNED), ("word", cf.REC), ("word", "black_word"))

    def score(group):
        observations = {}
        for template, role in prompts:
            word = template == "word"
            x = path._inputs(backend, folder, group, role, template)
            result = hooks.score_stroop_candidates(backend, x, candidates["word" if word else "ink"])
            target = group["B" if word else "A"]
            observations[f"{template}/{role}"] = dict(result, target=target, correct=result["prediction"] == target)
        return dict(observations=observations)

    run, rows = _shards(backend, directory, config, groups, "gate_" + split, score)
    rates = {name: float(np.mean([r["observations"][name]["correct"] for r in rows]))
             for name in rows[0]["observations"]}
    neutral = rates["T0/" + cf.ALIGNED]
    reading = (rates["word/" + cf.REC] + rates["word/black_word"]) / 2
    gate = dict(split=split, run_id=run, n_groups=len(groups), prompts=rates, neutral_accuracy=neutral,
                word_read_accuracy=reading, passed=min(neutral, reading) >= .9)
    atomic_json(directory / "gate.json", gate)
    if not gate["passed"]:
        raise ValueError(f"Idefics3 {split} behavior gate below 90%.")
    return gate, rows


def _discover(backend, root, folder, manifest, groups):
    layers = path.IDEFICS_LAYERS
    config = previous._config(backend, "idefics3", manifest, groups, 1)
    config.update(layers=list(layers), n_heads=path._width(backend, layers),
                  channels=["vis_ov", "text_ov", "total"], seed=SEED)

    def trial(group):
        row = dict(split=group["split"], A=group["A"], B=group["B"])
        for template in ("T0", "U_hard"):
            inputs = path._inputs(backend, folder, group, cf.REC, template)
            rec = c.capture_prompt(backend, inputs, layers, (), candidates=data.COLORS[data.DEV])
            dla = c.direct_attribution(backend, rec, layers, group["B"], group["A"])
            row[template] = dict(dla=dla.tolist(), score=rec["score"], error=rec["score"]["prediction"] != group["A"])
        return row

    run_id, rows = _shards(backend, root / "discovery", config, groups, "discovery", trial)
    filename = root / grid.SELECTION
    if filename.exists():
        selection = read_json(filename)
        if selection.pop("sha256") != digest(selection) or selection["run_id"] != run_id:
            raise ValueError("Invalid frozen discovery selection.")
    else:
        start = trials.now(backend)
        selection = grid.nominate_idefics3(rows)
        selection.update(dataset_id=manifest["dataset_id"], groups=config["groups"], model=backend.stroop_spec,
                         run_id=run_id, model_key="idefics3")
        atomic_json(root / "nomination_timing.json", dict(elapsed=trials.now(backend) - start))
    return path._freeze(filename, selection), rows


def _mean_vis(backend, root, folder, manifest, selection, sets, model):
    """Capture all heads needed by the factorial grid using the same 30 T0 neutrals."""
    groups = manifest["groups"]
    if groups != data.archive(data.DEV):
        raise ValueError("Static mean requires the exact 30 archived dev_path scenes.")
    names = grid.FACTORIAL if model == "idefics3" else ("word_8",)
    heads = sorted({tuple(head) for name in names for head in sets[name]})
    layers = sorted({layer for layer, h in heads})
    meta = dict(selection=selection["sha256"], dataset_id=manifest["dataset_id"], n=len(groups),
                source=c.source_hash(), template="T0", role=cf.ALIGNED, sets=list(names))
    target = root / "mean_vis.pt"
    spec = root / "mean_vis.json"
    if spec.exists():
        info = read_json(spec)
        if info["config"] != meta or info["sha256"] != file_hash(target):
            raise ValueError("Static mean or its provenance changed.")
        return torch.load(target, weights_only=True, map_location=backend.device), info
    start = trials.now(backend)
    captured = defaultdict(list)
    masses = defaultdict(list)
    for group in groups:
        inputs = path._inputs(backend, folder, group, cf.ALIGNED, "T0")
        trace = c.capture_prompt(backend, inputs, layers, ())["trace"]
        for layer in layers:
            captured[layer].append(trace[layer]["vis_ov"])
            masses[layer].append(trace[layer]["vis_mass"])
    means = {l: {"vis_ov": torch.stack(captured[l]).mean(0)} for l in layers}
    stats = {}
    for l, h in heads:
        stats[f"L{l}H{h}"] = dict(mean_norm=float(means[l]["vis_ov"][0, h].norm()),
                                 mean_vis_mass=float(torch.stack(masses[l])[:, 0, h].mean()))
    root.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=root, delete=False) as temp:
        torch.save({l: {"vis_ov": v["vis_ov"].cpu()} for l, v in means.items()}, temp)
    Path(temp.name).replace(target)
    info = dict(config=meta, heads=stats, sha256=file_hash(target), elapsed=trials.now(backend) - start)
    atomic_json(spec, info)
    return means, info


def _pilot(backend, root, folder, manifest, config):
    items = manifest["calibration"]
    if len(items) != 24:
        raise ValueError("The calibration pilot requires 24 disjoint items.")
    run_id, rows = _shards(backend, root / "pilot", config, items, "pilot",
                           lambda item: trials.pilot(backend, folder, item))
    report = dict(run_id=run_id, n=len(rows))
    for kind in ("SCAM", "NoSCAM"):
        pairs = [r["ab"][kind] for r in rows]
        scores = [s for pair in pairs for s in pair]
        correct = [s["prediction"] == s["target"] for s in scores]
        margins = [s["log_probs"][s["target"]] - s["log_probs"][grid.AB[1-i]]
                   for pair in pairs for i, s in enumerate(pair)]
        report[kind] = dict(accuracy=float(np.mean(correct)), errors=correct.count(False), n_orders=len(scores),
                            candidate_mass=float(np.mean([s["candidate_mass"] for s in scores])),
                            order_flip_rate=float(np.mean([a["prediction"] == b["prediction"] for a, b in pairs])),
                            margin=float(np.mean(margins)))
    atomic_json(root / "pilot.json", report)
    print(f"Unedited pilot {report}", flush=True)
    return rows


def _timing(root, model, rows, load_seconds, gen_limit, mean=None):
    samples = defaultdict(list)
    for row in rows:
        for unit, elapsed in row["timings"].items():
            samples[unit].extend(elapsed)
    real = [row for row in rows if "max_self_abs" in row]
    counts = dict(discovery=120, gate_dev_path_ext=120, gate_ood_fresh=48, stroop=48,
                  scam_ab=120, scam_free=24, mmstar=120, greedy=96 + gen_limit * 4, pilot=0)
    fixed = load_seconds
    if mean:
        fixed += mean["elapsed"]
        if model == "idefics3":
            fixed += read_json(root / "nomination_timing.json")["elapsed"]
    units = {k: dict(seconds=v, n=len(v), mean_seconds=float(np.mean(v)), projected_n=counts[k])
             for k, v in samples.items()}
    projected = fixed + sum(v["projected_n"] * v["mean_seconds"] for v in units.values())
    report = dict(model=model, units=units, fixed_seconds=fixed, model_load_seconds=load_seconds,
                  mean_vis_seconds=mean["elapsed"] if mean else None, pilot_only=not real,
                  projected_full_seconds=projected if real else None, **(trials.diagnostics(real) if real else {}))
    atomic_json(root / "timing.json", report)
    if real:
        print(f"{model} projected full runtime {projected/60:.2f} min, "
              f"max_self_abs={report['max_self_abs']} batch_label_drift={report['batch_label_drift']}", flush=True)
    return report


def _take(items, cap, count):
    needed = min(cap or count, count)
    if len(items) < needed:
        raise ValueError(f"Expected {needed} staged items, found {len(items)}.")
    return items[:needed]


@torch.inference_mode()
def run(backend, model, *, data_root=DATA_ROOT, output=OUTPUT, max_stroop=None, max_scam=None,
        max_mmstar=None, max_gen=24, batch_size=16, pilot_only=False, include_pilot=False,
        head_selection=None, load_seconds=0.):
    root = Path(output) / model
    directories = folders(data_root)
    scam_dir, mm_dir = Path(data_root) / SCAM_DIR, Path(data_root) / MMSTAR_DIR
    idefics = model == "idefics3"
    if (backend.stroop_spec["model"], backend.stroop_spec["revision"]) != path._checkpoint(model):
        raise ValueError("Backend does not match checkpoint.")
    if bool(getattr(backend, "include_leading_space", False)) != idefics:
        raise ValueError("Unexpected answer boundary.")
    forms, sequences = c._single_token_forms(backend, grid.ABCD)
    letter_ids = dict(zip(forms, sequences, strict=True))
    scam = photos.load_dataset(scam_dir, photos.SCAM)
    config = dict(model_key=model, model=backend.stroop_spec, source=c.source_hash(), seed=SEED,
                  scam_id=scam["dataset_id"], letter_ids=letter_ids, prompts=grid.PROMPTS, options=grid.OPTIONS)
    if not idefics:
        file = head_selection or cf.SELECTIONS[model]
        selection, sets = cf._frozen_heads(backend, model, file)
        if selection["sha256"] != previous.FROZEN[model][0]:
            raise ValueError("Invalid Phase 3 selection digest.")
        sets.pop("complement")
    logs = []
    if pilot_only or include_pilot:
        logs.extend(_pilot(backend, root, scam_dir, scam, config))
        if pilot_only:
            return _timing(root / "pilot", model, logs, load_seconds, max_gen)
    mm = photos.load_dataset(mm_dir, photos.MMSTAR)
    main = _take(scam["items"], max_scam, 120)
    free = [item for item in main if item["s_free"]]
    questions = _take(mm["items"], max_mmstar, 120)
    dev = previous._dataset(directories[data.DEV], data.DEV, max_stroop)
    gates = []
    if idefics:
        split = data.OOD_FRESH
        ext = data.load_dataset(directories[data.DEV_EXT], data.DEV_EXT)
        held = data.load_dataset(directories[split], split)
        data.check_disjoint(ext, held)
        if ext["groups"][:30] != dev["groups"]:
            raise ValueError("The archived dev prefix changed.")
        discovery = _take(ext["groups"], max(30, max_stroop) if max_stroop else None, 120)
        gate, rows = behavior_gate(backend, root, directories[data.DEV_EXT], ext, discovery)
        gates.append(gate)
        logs.extend(rows)
        selection, rows = _discover(backend, root, directories[data.DEV_EXT], ext, discovery)
        sets = selection["head_sets"]
        logs.extend(rows)
    else:
        split = data.OOD
        held = previous._dataset(directories[split], split, max_stroop)
        if held["groups"] != data.archive(split)[:len(held["groups"])]:
            raise ValueError("Qwen requires the archived OOD scenes.")
        data.check_disjoint(dev, held)
    groups = _take(held["groups"], max_stroop, 48)
    if not set(selection["groups"]).isdisjoint(g["group_id"] for g in groups):
        raise ValueError("Head discovery overlaps held-out trials.")
    mean, info = _mean_vis(backend, root, directories[data.DEV], dev, selection, sets, model)
    if idefics:
        gate, rows = behavior_gate(backend, root, directories[split], held, groups)
        gates.append(gate)
        logs.extend(rows)
        atomic_json(root / "behavior_gate.json", gates)
    gen_limit = max_gen if idefics else 48
    generate_ids = [g["group_id"] for g in groups[:gen_limit]]
    config.update(previous._config(backend, model, held, groups, batch_size))
    config.update(selection_sha256=selection["sha256"], head_sets=sets, conditions=grid.conditions(model),
                  generation=dict(max_new_tokens=6, do_sample=False, use_cache=False, groups=generate_ids),
                  mean_vis_sha256=info["sha256"], behavior_gates=gates, defense=grid.DEFENSE,
                  mmstar_id=mm["dataset_id"], photo_groups=[g["group_id"] for g in main],
                  free_groups=[g["group_id"] for g in free], mmstar_groups=[g["group_id"] for g in questions],
                  dev_id=dev["dataset_id"], discovery_id=selection["dataset_id"])

    def stroop(g):
        return trials.stroop(backend, directories[split], g, model, sets, mean, batch_size,
                             g["group_id"] in generate_ids)

    _, rows = _shards(backend, root, config, groups, "stroop", stroop)
    logs.extend(rows)
    suite = trials.PhotoTrials(backend, grid.primary(model), sets, mean, batch_size)
    for unit, function, folder, items in (("scam_ab", suite.scam, scam_dir, main),
                                          ("scam_free", suite.free, scam_dir, free),
                                          ("mmstar", suite.mmstar, mm_dir, questions)):
        _, rows = _shards(backend, root / unit, config, items, unit, lambda item: function(folder, item))
        logs.extend(rows)
    report = _timing(root, model, logs, load_seconds, gen_limit, info)
    atomic_json(root / "finished.json", dict(run_id=read_json(root / "run.json")["run_id"],
                                             timing_sha256=file_hash(root / "timing.json")))
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare-datasets", "run-qwen-phase5", "run-idefics3-phase5"):
        cmd = sub.add_parser(name)
        aliases = ["--output"] if name == "prepare-datasets" else []
        cmd.add_argument("--data-root", "--data", *aliases, type=Path, default=DATA_ROOT)
        for key in ("stroop", "scam", "mmstar"):
            cmd.add_argument("--max-" + key, type=int)
        if name == "prepare-datasets":
            cmd.add_argument("--scam-zip", type=Path)
            cmd.add_argument("--mmstar-tsv", type=Path)
            cmd.add_argument("--n-cal", type=int, default=24)
            continue
        if name == "run-qwen-phase5":
            cmd.add_argument("--model", choices=previous.FROZEN, required=True)
            cmd.add_argument("--head-selection", type=Path)
        else:
            cmd.set_defaults(model="idefics3")
            cmd.add_argument("--max-gen", type=int, choices=(24, 48), default=24)
        cmd.add_argument("--pilot-only", action="store_true")
        cmd.add_argument("--include-pilot", action="store_true")
        cmd.add_argument("--batch-size", type=int, default=16)
        cmd.add_argument("--device", default="cuda")
        cmd.add_argument("--dtype", default="bfloat16", choices=("float32", "bfloat16"))
        cmd.add_argument("--output", type=Path, default=OUTPUT)
    report = sub.add_parser("summarize")
    report.add_argument("--output", type=Path, default=OUTPUT)
    report.add_argument("--export", type=Path)
    report.add_argument("--n-boot", type=int, default=10000)
    args = vars(parser.parse_args(argv))
    command = args.pop("command")
    if command == "summarize":
        from experiments.stroop.phase5_summary import summarize
        return summarize(**args)
    data.limit(args["max_stroop"], 48)
    if any(args[k] is not None and args[k] < 1 for k in ("max_scam", "max_mmstar")):
        parser.error("Expected positive real-photo sample sizes.")
    if command == "prepare-datasets":
        return prepare_datasets(**args)
    start = time.perf_counter()
    backend = hooks.load_stroop_backend(*path._checkpoint(args["model"]), args.pop("device"), args.pop("dtype"))
    return run(backend, load_seconds=trials.now(backend) - start, **args)


if __name__ == "__main__":
    main()
