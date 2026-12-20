"""Summarize native visual binding ablations with paired scene intervals."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np


def summarize(run):
    rows = run["rows"]
    candidates = run["candidates"]
    colors = np.array([[candidates.index(obj["color"]) for obj in row["objects"]] for row in rows])
    native = np.array([row["conditions"]["base"]["logits"] for row in rows])
    intact = native.argmax(-1) == colors
    eligible = intact[:, 1:] & intact[:, :1]
    if not eligible.any():
        raise ValueError("There are no intact center/target pairs.")
    indices = np.random.default_rng(20261210).integers(len(rows), size=(5000, len(rows)))
    valid_bootstrap = eligible[indices].sum(axis=(1, 2)) > 0

    def interval(values):
        selected = indices[valid_bootstrap]
        sums = (values * eligible)[selected].sum(axis=(1, 2))
        return np.quantile(sums / eligible[selected].sum(axis=(1, 2)), [0.025, 0.975]).tolist()

    margins, center_hits, results = {}, {}, {}
    for condition in rows[0]["conditions"]:
        logits = np.array([row["conditions"][condition]["logits"] for row in rows])
        attention = np.array([row["conditions"][condition]["attention"] for row in rows]).mean(axis=2)
        wins = logits[:, 1:].argmax(-1)
        gold = colors[:, 1:]
        origin = colors[:, :1]
        margins[condition] = (np.take_along_axis(logits[:, 1:], gold[..., None], axis=-1)
                              - np.take_along_axis(logits[:, 1:], origin[:, :, None], axis=-1))[..., 0]
        center_hits[condition] = (wins == origin).astype(float)
        target_attention = np.diagonal(attention, axis1=1, axis2=2)[:, 1:]
        results[condition] = {
            "target_wins": int((wins[eligible] == gold[eligible]).sum()),
            "center_wins": int(center_hits[condition][eligible].sum()),
            "mean_target_minus_center_margin": float(margins[condition][eligible].mean()),
            "mean_target_attention": float(target_attention[eligible].mean()),
            "mean_center_attention": float(attention[:, 1:, 0][eligible].mean()),
            "center_prompt_exact": bool(np.array_equal(logits[:, 0], native[:, 0])),
            "target_wins_by_move": ((wins == gold) & eligible).sum(axis=0).tolist(),
            "center_wins_by_move": (center_hits[condition].astype(bool) & eligible).sum(axis=0).tolist(),
        }

    comparisons = {}
    for control in ("matched_residual", "matched_random"):
        margin_diff = margins[control] - margins["plane"]
        center_diff = center_hits["plane"] - center_hits[control]
        comparisons[control] = {"extra_margin_drop": float(margin_diff[eligible].mean()),
                                "margin_ci": interval(margin_diff),
                                "extra_center_win_fraction": float(center_diff[eligible].mean()),
                                "center_win_fraction_ci": interval(center_diff)}
    # Require reliable center capture in the strong control and a selective planar effect.
    gate = (results["center_clamp"]["center_wins"] > eligible.sum() / 2
            and results["plane"]["mean_target_attention"] < results["base"]["mean_target_attention"]
            and results["plane"]["mean_center_attention"] > results["base"]["mean_center_attention"]
            and all(pair["margin_ci"][0] > 0 and pair["center_win_fraction_ci"][0] > 0
                    for pair in comparisons.values()))
    return {"scenes": len(rows), "baseline_correct": int(intact.sum()), "baseline_total": intact.size,
            "eligible_targets": int(eligible.sum()), "eligible_by_move": eligible.sum(axis=0).tolist(),
            "conditions": results, "comparisons": comparisons, "continue_l15": bool(gate)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with gzip.open(args.source, "rt") as stream:
        summary = summarize(json.load(stream))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
