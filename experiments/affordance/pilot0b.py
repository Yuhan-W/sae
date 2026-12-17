"""Train-only CPU analysis and frozen selection for the Q4 behavior repair pilot."""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from statistics import fmean

import numpy as np

from experiments.affordance import behavior, phase0
from experiments.affordance.dataset import load_dataset
from experiments.visual_binding.common import atomic_json, read_json

S1_OMITTED = "omitted: failed train admission (cross-length arm-area overlap 80/96 px; visible-mask defect)"
RULE = ("Rank variants with agreement-image localization >= 0.80 first. If none pass, rank all. "
        "Within each tier use unrounded reach balanced accuracy, then minimum family slope "
        "(both descending), fewer changed factors, then prefer S0.")
PAIRS = (("P1_S0", "P0_S0"), ("P1_S1", "P0_S1"), ("P0_S1", "P0_S0"), ("P1_S1", "P1_S0"))


def _image_groups(images):
    grouped = defaultdict(list)
    for (gid, _), value in images.items():
        grouped[gid].append(value)
    return {gid: fmean(values) for gid, values in grouped.items()}


def localization_screen(rows, n_cells=15):
    images = defaultdict(list)
    cells = {}
    for r in rows:
        cells[r["group_id"]] = r["cell"]
        if r["judgment"] == "position" and not r["half_disagrees"]:
            images[r["group_id"], r["image_name"]].append(r["correct"])
    values = _image_groups({k: fmean(v) for k, v in images.items()})
    stats = phase0.stratified(values, cells, n_cells, B=1, planned_groups=cells)
    return dict(stats, images=len(images), passed=stats["estimate"] is not None and stats["estimate"] >= .80)


def select(variants):
    ranking = []
    for name, v in variants.items():
        wording, rendering = name.split("_")
        ranking.append(dict(variant=name, passed=v["localization"]["passed"],
                            balanced_accuracy=v["balanced_accuracy"], min_slope=v["min_slope"],
                            changed_factors=int(wording == "P1") + int(rendering == "S1"),
                            prefer_s0=rendering == "S0"))
    ranking.sort(key=lambda r: (not r["passed"], -r["balanced_accuracy"], -r["min_slope"],
                                r["changed_factors"], not r["prefer_s0"]))
    return dict(winner=ranking[0]["variant"], ranking=ranking, rule=RULE)


def _comparison_config(variants):
    shared = None
    for name, path in variants.items():
        config = read_json(path / "run.json")["spec"]["config"]
        model = config.get("model")
        if not isinstance(model, dict) or not model.get("model") or not model.get("processor"):
            raise ValueError(f"Missing model or processor identity for {name}")
        if config.get("scoring") != "sum_answer_tokens_no_eos" or config.get("case_forms") != ["lower", "capitalized"]:
            raise ValueError(f"Unregistered scoring or case forms for {name}")
        scoring = {k: config[k] for k in ("model", "scoring", "case_forms")}
        if shared is not None and scoring != shared:
            raise ValueError(f"Model or processor identity mismatch for {name}")
        shared = scoring
    return shared


def _diagnostic_identity(config, manifest, scoring, label):
    if config.get("dataset_id") != manifest["dataset_id"]:
        raise ValueError(f"{label} dataset identity mismatch")
    if config.get("model") != scoring["model"]:
        raise ValueError(f"{label} model or processor identity mismatch")
    for key in ("scoring", "case_forms"):
        if key in config and config[key] != scoring[key]:
            raise ValueError(f"{label} {key} mismatch")


def _variant(path, wording, manifest, scoring):
    rows = behavior.load_rows(path, expect_groups=60, expect_rows=2520)
    identity = phase0.read_identity(path)
    if (identity["dataset_id"] != manifest["dataset_id"] or identity["wording"] != wording
            or identity["schedule"] != "counterbalanced" or not identity["prompt_spec_sha256"]
            or not identity["order_assignment_sha256"]):
        raise ValueError(f"Unexpected pilot run identity: {path}")
    train = behavior._train_groups(manifest)
    schedule = behavior.order_schedule(train)
    groups, cells, missing = phase0._index(rows, phase0.planned_groups("train"))
    if missing:
        raise ValueError("Pilot requires all planned train groups")
    for group in train:
        gid = group["group_id"]
        for trial in behavior.plan_rows(group, manifest["config"], wording=wording,
                                        schedule="counterbalanced", a_order=schedule[gid]):
            key = trial["image_name"], trial["judgment"], trial["template"]
            actual = groups[gid].get(key, {})
            fields = ("split", "cell", "replicate", "reach", "half_disagrees", "answer", "order",
                      "wording", "schedule", "first_listed", "polarity")
            if any(actual.get(k) != trial[k] for k in fields):
                raise ValueError(f"Unexpected pilot trial: {gid}, {key}")
    summary = phase0.summarize(rows, manifest)["train"]
    acc, slopes = [], []
    for data in phase0._reach(groups).values():
        a, s = phase0._family_values(data, (0, 1, 2))
        acc.append(a)
        slopes.append(s.mean(axis=1))
    per_group = {"balanced_accuracy": dict(zip(groups, np.mean(acc, axis=0))),
                 "min_slope": dict(zip(groups, np.min(slopes, axis=0)))}
    widths = [phase0.RANGE_B["balanced_accuracy"](v["true"]) for v in summary["class_frequency"].values()]
    bounds = {"balanced_accuracy": fmean(widths), "min_slope": phase0.RANGE_B["slope"]}
    return (dict(identity=identity, scoring_config=scoring, summary=summary, localization=localization_screen(rows),
                 balanced_accuracy=summary["balanced_accuracy"]["primary"]["estimate"],
                 min_slope=min(s["primary"]["estimate"] for s in summary["slopes"].values())),
            per_group, cells, bounds)


def _probes(path, manifest, scoring):
    config = read_json(path / "run.json")["spec"]["config"]
    _diagnostic_identity(config, manifest, scoring, "Probe")
    rows = behavior.load_rows(path)
    counts = read_json(path / "eligibility.json")
    expected = {}
    eligible = Counter()
    for g in behavior._train_groups(manifest):
        for name in behavior.PRIMARY_IMAGES:
            targets = behavior._probe_targets(g["images"][name], manifest["config"])
            for j, (include, answer) in targets.items():
                if include:
                    eligible[j] += 1
                    for order in behavior.ORDERS:
                        expected[g["group_id"], name, j, order] = (answer, g["cell"])
    if counts != {j: dict(eligible=eligible[j], excluded=420-eligible[j]) for j in behavior.PROBES}:
        raise ValueError("Probe eligibility counts differ from manifest geometry")
    for r in rows:
        key = tuple(r[k] for k in ("group_id", "image_name", "judgment", "order"))
        if expected.pop(key, None) != (r["answer"], r["cell"]):
            raise ValueError(f"Unexpected, mislabeled or duplicate probe row: {key}")
        if r["first_listed"] != behavior.OPTIONS[key[2]][behavior.ORDERS.index(key[3])]:
            raise ValueError(f"Incorrect first-listed probe option: {key}")
    if expected:
        raise ValueError(f"Missing {len(expected)} planned probe rows")
    results = {}
    for j, count in counts.items():
        subset = [r for r in rows if r["judgment"] == j]
        strata = phase0.order_effects(subset)
        results[j] = dict(**count, by_truth_and_order=strata,
                          equal_order_accuracy=fmean(fmean(r["correct"] for r in subset if r["order"] == order)
                                                    for order in behavior.ORDERS),
                          first_listed_frequency=fmean(r["prediction"] == r["first_listed"] for r in subset))
    return results, rows


def paired_button_half(s1, s0, n_cells=15):
    cells = {}

    def image_means(rows):
        scores = defaultdict(list)
        for r in rows:
            if r["judgment"] == "probe_button_half":
                cells[r["group_id"]] = r["cell"]
                scores[r["group_id"], r["image_name"]].append(r["correct"])
        return {key: fmean(v) for key, v in scores.items()}

    new, old = image_means(s1), image_means(s0)
    common = new.keys() & old.keys()
    values = _image_groups({k: new[k] - old[k] for k in sorted(common)})
    return dict(phase0.stratified(values, cells, n_cells, B=2), common_images=len(common))


def report(variants, probes, descriptions, paths):
    renderings = {name.split("_")[1] for name in variants}
    if renderings != probes.keys() or renderings != descriptions.keys():
        raise ValueError("Supply probes and descriptions for each admitted rendering")
    scoring = _comparison_config(variants)
    manifests = {r: load_dataset(paths[r], verify_images=False) for r in sorted(renderings)}
    result = dict(variants={}, contrasts={}, probes={}, descriptions={},
                  dataset_ids={r: m["dataset_id"] for r, m in manifests.items()},
                  s1_status="included" if "S1" in renderings else S1_OMITTED)
    values, bounds = {}, {}
    for name, path in variants.items():
        wording, rendering = name.split("_")
        entry, values[name], cells, bounds[name] = _variant(path, wording, manifests[rendering], scoring)
        result["variants"][name] = entry
    for a, b in PAIRS:
        if a in values and b in values:
            result["contrasts"][f"{a} minus {b}"] = {
                k: phase0.stratified({g: x - values[b][k][g] for g, x in by_group.items()},
                                     cells, B=bounds[a][k] + bounds[b][k], planned_groups=phase0.planned_groups("train"))
                for k, by_group in values[a].items()}
    probe_rows = {}
    for r, manifest in manifests.items():
        result["probes"][r], probe_rows[r] = _probes(probes[r], manifest, scoring)
        records = read_json(descriptions[r] / "descriptions.json")
        _diagnostic_identity(records, manifest, scoring, "Description")
        if sorted(item["group_id"] for item in records["descriptions"]) != phase0.planned_groups("train")[:8]:
            raise ValueError("Unexpected description group IDs")
        result["descriptions"][r] = records
    if len(renderings) == 2:
        for r, button_count in (("S0", 378), ("S1", 318)):
            for j, count in (("probe_button_half", button_count), ("probe_vertical", 420), ("probe_base_half", 210)):
                if result["probes"][r][j]["eligible"] != count:
                    raise ValueError(f"Unexpected eligible count for {r} {j}")
        paired = paired_button_half(probe_rows["S1"], probe_rows["S0"])
        if paired["common_images"] != 318:
            raise ValueError("Expected 318 common button-half images")
        result["paired_button_half_S1_minus_S0"] = paired
    result["selection"] = select(result["variants"])
    return result


def _markdown(result):
    selection = result["selection"]
    lines = ["# Phase 0b train pilot", "", f"Selected **{selection['winner']}**.", "", RULE,
             "", f"S1 status: {result['s1_status']}", "",
             "| Rank | Variant | Localization | Passed | Reach balanced accuracy | Minimum slope | Changed factors |",
             "| ---: | --- | ---: | --- | ---: | ---: | ---: |"]
    for i, row in enumerate(selection["ranking"], 1):
        name = row["variant"]
        screen = result["variants"][name]["localization"]["estimate"]
        lines.append(f"| {i} | {name} | {screen:.4f} | {row['passed']} | {row['balanced_accuracy']:.6f} "
                     f"| {row['min_slope']:.6f} | {row['changed_factors']} |")
    lines += ["", "## Paired train contrasts", "", "| Comparison | Measure | Estimate | 95% interval |",
              "| --- | --- | ---: | --- |"]
    for comparison, measures in result["contrasts"].items():
        for measure, stats in measures.items():
            lines.append(f"| {comparison} | {measure} | {stats['estimate']:.6f} | {stats['interval']} |")
    lines += ["", "## Grounding probes", "", "| Rendering | Probe | Eligible | Excluded | Equal-order accuracy |",
              "| --- | --- | ---: | ---: | ---: |"]
    for rendering, probes in result["probes"].items():
        for j, p in probes.items():
            lines.append(f"| {rendering} | {j} | {p['eligible']} | {p['excluded']} | {p['equal_order_accuracy']:.4f} |")
    lines += ["", "The [full report](pilot0b_report.json) includes all phase 0 summaries, order effects, "
              "probe strata, verbatim descriptions and run identities.", ""]
    return "\n".join(lines)


def freeze(report_path, output):
    content = report_path.read_bytes()
    result = json.loads(content)
    winner = result["selection"]["winner"]
    entry = result["variants"][winner]
    record = dict(entry["identity"], winner=winner, rendering=winner.split("_")[1],
                  dataset_ids=result["dataset_ids"], scoring_config=entry["scoring_config"],
                  report_sha256=hashlib.sha256(content).hexdigest())
    with output.open("x", encoding="utf-8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")


def _paths(items, allowed):
    result = {}
    for item in items:
        key, sep, path = item.partition("=")
        if key not in allowed or key in result or not sep or not path:
            raise ValueError(f"Invalid or repeated directory argument: {item}")
        result[key] = Path(path)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("report")
    for name in ("variants", "probes", "descriptions"):
        make.add_argument("--" + name, nargs="+", required=True)
    for r, default in (("s0", "v1"), ("s1", "v2_s1")):
        make.add_argument("--data-" + r, type=Path, default=Path("data/affordance") / default)
    make.add_argument("--output", type=Path, required=True)
    lock = commands.add_parser("freeze")
    lock.add_argument("--report", type=Path, required=True)
    lock.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "freeze":
        freeze(args.report, args.output)
        return
    renderings = ("S0", "S1")
    variants = _paths(args.variants, {f"{p}_{r}" for p in behavior.WORDINGS for r in renderings})
    result = report(variants, _paths(args.probes, renderings), _paths(args.descriptions, renderings),
                    {"S0": args.data_s0, "S1": args.data_s1})
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output / "pilot0b_report.json", result)
    (args.output / "pilot0b_report.md").write_text(_markdown(result), encoding="utf-8")


if __name__ == "__main__":
    main()
