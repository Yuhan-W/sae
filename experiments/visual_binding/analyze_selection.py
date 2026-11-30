"""Q1 phase A summary: selection and content margins per condition, site and layer."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from .common import atomic_json, read_json
from .dataset import SHAPES
from .selection_sweep import CONDITIONS, SITES

OUTCOMES = ("original", "transfer", "content", "donor_left", "other")


def margins(logp: dict) -> tuple[float, float]:
    return float(logp["transfer"] - logp["original"]), float(logp["content"] - logp["transfer"])


def bootstrap_median_ci(values, n_boot=1000, seed=0) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return None, None
    rng = np.random.default_rng(seed)
    samples = values[rng.integers(0, values.size, size=(n_boot, values.size))]
    medians = np.median(samples, axis=1)
    lo, hi = np.percentile(medians, [2.5, 97.5])
    return float(lo), float(hi)


def load_sweep(sweep_dir) -> list[dict]:
    sweep_dir = Path(sweep_dir)
    run_id = read_json(sweep_dir / "run.json")["run_id"]
    paths = sorted((sweep_dir / "groups").glob("*.json"))
    groups = [read_json(path) for path in paths]
    if not groups:
        raise ValueError("Sweep contains no group records.")
    if any(group.get("run_id") != run_id for group in groups):
        raise ValueError("Group file run_id differs from run.json.")
    return sorted(groups, key=lambda group: group["group_id"])


def summarize(groups, split="all", n_boot=1000, seed=0) -> dict:
    groups = list(groups)
    included_groups = []
    excluded = []
    group_rows = defaultdict(lambda: defaultdict(list))
    row_values = defaultdict(list)
    for group in groups:
        if split != "all" and group["split"] != split:
            continue
        gid = group["group_id"]
        candidates = group["candidates"]
        valid_templates = set()
        base_margins = {}
        for template, baseline in group["baselines"].items():
            receiver_wrong = not baseline["receiver"]["correct"]
            donor_wrong = not baseline["donor"]["correct"]
            if receiver_wrong or donor_wrong:
                reason = ("receiver_and_donor_wrong" if receiver_wrong and donor_wrong else
                          "receiver_wrong" if receiver_wrong else "donor_wrong")
                excluded.append({"group_id": gid, "template": int(template), "reason": reason})
                continue
            valid_templates.add(int(template))
            lp = dict(zip(SHAPES, baseline["receiver"]["log_probs"]))
            base_margins[int(template)] = margins({label: lp[shape] for label, shape in candidates.items()})
        if valid_templates:
            included_groups.append(gid)
        for row in group["rows"]:
            template = int(row["template"])
            if template not in valid_templates:
                continue
            m_sel, m_cont = margins(row["logp"])
            b_sel, b_cont = base_margins[template]
            cell = (row["condition"], row["site"], int(row["layer"]))
            group_rows[cell][gid].append((m_sel - b_sel, m_cont - b_cont))
            row_values[cell].append(row)

    cells = []
    condition_order = {name: i for i, name in enumerate(CONDITIONS)}
    site_order = {name: i for i, name in enumerate(SITES)}
    for (condition, site, layer), rows in sorted(row_values.items(),
            key=lambda item: (condition_order.get(item[0][0], len(condition_order)),
                              site_order.get(item[0][1], len(site_order)), item[0][2])):
        per_group = group_rows[(condition, site, layer)]
        sel = [float(np.mean([v[0] for v in values])) for values in per_group.values()]
        cont = [float(np.mean([v[1] for v in values])) for values in per_group.values()]
        outcomes = {outcome: sum(row["outcome"] == outcome for row in rows) for outcome in OUTCOMES}
        cells.append({"condition": condition, "site": site, "layer": layer,
                      "n_groups": len(per_group), "n_rows": len(rows),
                      "median_d_sel": float(np.median(sel)) if sel else None,
                      "ci_d_sel": list(bootstrap_median_ci(sel, n_boot, seed)),
                      "median_d_cont": float(np.median(cont)) if cont else None,
                      "ci_d_cont": list(bootstrap_median_ci(cont, n_boot, seed)),
                      "outcomes": outcomes,
                      "max_identity_change": max(row["max_score_change"] for row in rows)
                      if condition == "identity" else None})
    return {"split": split, "n_boot": n_boot, "seed": seed,
            "sweep_run_id": groups[0]["run_id"] if groups else None,
            "n_groups_total": sum(1 for group in groups if split == "all" or group["split"] == split),
            "n_groups_included": len(set(included_groups)), "excluded": excluded, "cells": cells}


def _fmt(median, ci):
    if median is None or ci[0] is None:
        return "n/a"
    return f"{median:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]"


def layer_profile_markdown(summary) -> str:
    lines = [f"# Q1 layer profile ({summary['split']})", "",
             f"Groups included: {summary['n_groups_included']} / {summary['n_groups_total']}; "
             f"excluded (group, template) pairs: {len(summary['excluded'])}", ""]
    pairs = sorted({(cell["condition"], cell["site"]) for cell in summary["cells"]},
                   key=lambda pair: (CONDITIONS.index(pair[0]), SITES.index(pair[1])))
    header = "| layer | groups | median dM_sel [95% CI] | median dM_cont [95% CI] | " + " | ".join(OUTCOMES) + " |"
    sep = "|---:|---:|---:|---:|" + "---:|" * len(OUTCOMES)
    for condition, site in pairs:
        lines.extend([f"## {condition} @ {site}", "", header, sep])
        for cell in sorted((c for c in summary["cells"] if c["condition"] == condition and c["site"] == site),
                           key=lambda c: c["layer"]):
            lines.append("| {} | {} | {} | {} | {} |".format(
                cell["layer"], cell["n_groups"], _fmt(cell["median_d_sel"], cell["ci_d_sel"]),
                _fmt(cell["median_d_cont"], cell["ci_d_cont"]),
                " | ".join(str(cell["outcomes"][outcome]) for outcome in OUTCOMES)))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def analyze(sweep_dir, output_dir, split="all", n_boot=1000, seed=0) -> dict:
    groups = load_sweep(sweep_dir)
    summary = summarize(groups, split, n_boot, seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    atomic_json(output_dir / "summary.json", summary)
    with open(output_dir / "layer_profile.md", "w", encoding="utf-8", newline="\n") as handle:
        handle.write(layer_profile_markdown(summary))
    return summary


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", choices=("all", "dev", "test"), default="all")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    summary = analyze(args.sweep, args.output, args.split, args.bootstrap, args.seed)
    print(f"Wrote {len(summary['cells'])} cells to {Path(args.output) / 'summary.json'} and "
          f"{Path(args.output) / 'layer_profile.md'}")


if __name__ == "__main__":
    main()
