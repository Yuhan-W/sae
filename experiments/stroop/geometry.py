"""Estimate Q2 Stroop ink directions and test activation encoding on CPU."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from itertools import permutations
from pathlib import Path

import numpy as np

from experiments.stroop.dataset import COLOR_WORDS, DEFAULT_SPLITS
from experiments.visual_binding.common import atomic_json, atomic_npz, complete_shard, read_json

SITE_KEYS = ("a", "b_ink_t0", "b_ink_t1", "c_ink_t0", "c_ink_t1", "c_word_t0", "c_word_t1")
PAIR_TYPES = ("letters", "neutral", "cong_to_incong", "incong_to_cong", "incong_to_incong")
TEST_SPLITS = DEFAULT_SPLITS[1:]
PAIRS = tuple(permutations(range(len(COLOR_WORDS)), 2))
FROM_INK, TO_INK = np.asarray(PAIRS).T
METRICS = ("cosine", "relative_error")
REFERENCE = ("test_iid", "neutral")


def load_acts(acts_dir) -> list[dict]:
    acts_dir = Path(acts_dir)
    run_id = read_json(acts_dir / "run.json")["run_id"]
    records = []
    for folder in sorted((acts_dir / "groups").glob("*")):
        if not folder.is_dir() or not complete_shard(folder, run_id):
            continue
        meta = read_json(folder / "meta.json")
        with np.load(folder / "acts.npz", allow_pickle=False) as archive:
            arrays = {key: archive[key].astype(np.float32) for key in archive.files}
        records.append({"meta": meta, "arrays": arrays})
    return records


def leave_one_out_direction(directions_sum, count, own_dh):
    if count < 2:
        raise ValueError("A leave-one-out direction requires at least two groups.")
    return (directions_sum - own_dh) / (count - 1)


def pair_type(word_type, word, ink_from, ink_to) -> str:
    if word_type in ("letters", "neutral"):
        return word_type
    if ink_from == word:
        return "cong_to_incong"
    if ink_to == word:
        return "incong_to_cong"
    return "incong_to_incong"


def _ink_changes(states):
    return states[TO_INK] - states[FROM_INK]


def _directions(groups, key):
    states = np.stack([group["arrays"][key] for group in groups])
    return np.stack([np.mean(states[:, j] - states[:, i], axis=0, dtype=np.float64)
                     for i, j in PAIRS]).astype(np.float32)


def _norms(vectors):
    norms = np.linalg.norm(vectors, axis=1)
    if np.any(norms == 0):
        raise ValueError("Zero-norm ink change or direction.")
    return norms


def _cosines(predicted, observed, predicted_norms, observed_norms):
    dots = np.sum(predicted * observed, axis=1)
    return np.clip(dots / (predicted_norms * observed_norms), -1, 1)


def mean_and_spectrum(changes) -> dict:
    changes = np.asarray(changes, dtype=np.float64)
    mean = changes.mean(axis=0)
    mean_fraction = (mean @ mean) / np.mean(np.sum(changes ** 2, axis=1))
    squared = np.linalg.svd(changes - mean, compute_uv=False) ** 2
    total = squared.sum()
    fractions = squared[:5] / total if total else np.zeros_like(squared[:5])
    return {"n_pairs": len(changes), "mean_fraction": float(mean_fraction),
            "centered_top5_fractions": fractions.tolist()}


def _test_groups(records):
    tests = []
    for record in records:
        meta = record["meta"]
        if meta["split"] in TEST_SPLITS:
            indices = defaultdict(list)
            for index, (i, j) in enumerate(PAIRS):
                kind = pair_type(meta["word_type"], meta["word"], COLOR_WORDS[i], COLOR_WORDS[j])
                indices[meta["split"], kind].append(index)
            tests.append((record["arrays"], indices))
    return tests


def _encode(tests, key, predicted, glyph_site):
    group_scores, glyph_changes = defaultdict(list), defaultdict(list)
    predicted_norms = _norms(predicted)
    for arrays, cell_indices in tests:
        changes = _ink_changes(arrays[key].astype(np.float64))
        norms = _norms(changes)
        cosines = _cosines(predicted, changes, predicted_norms, norms)
        errors = np.linalg.norm(predicted - changes, axis=1) / norms
        scores = np.column_stack((cosines, errors))
        for cell, indices in cell_indices.items():
            group_scores[cell].append(scores[indices].mean(axis=0))
            if glyph_site:
                glyph_changes[cell].append(changes[indices])
    return group_scores, glyph_changes


def _resample(values, n_boot, rng):
    indices = rng.integers(len(values), size=(n_boot, len(values)))
    return values[indices].mean(axis=1)


def _estimate(mean, samples):
    intervals = np.percentile(samples, [2.5, 97.5], axis=0).T
    return {metric: {"mean": float(value), "ci95": interval.tolist()}
            for metric, value, interval in zip(METRICS, mean, intervals)}


def _bootstrap_cells(group_scores, n_boot, rng):
    values = {cell: np.asarray(scores) for cell, scores in group_scores.items()}
    baseline = values[REFERENCE]
    encoding, differences = {}, {}
    for (split, kind), scores in sorted(values.items()):
        cell = f"{split}/{kind}"
        samples = _resample(scores, n_boot, rng)
        encoding[cell] = _estimate(scores.mean(axis=0), samples)
        if (split, kind) != REFERENCE:
            differences[cell] = _estimate(scores.mean(axis=0) - baseline.mean(axis=0),
                                          samples - _resample(baseline, n_boot, rng))
    return encoding, differences


def run_geometry(acts_dir, output, n_boot=1000, seed=20261202) -> dict:
    if n_boot < 1:
        raise ValueError("n_boot must be positive.")
    acts_dir, output = Path(acts_dir), Path(output)
    run = read_json(acts_dir / "run.json")
    config = run["spec"]["config"]
    records = load_acts(acts_dir)
    dev = {kind: [group for group in records if group["meta"]["split"] == "dev"
                  and group["meta"]["word_type"] == kind] for kind in ("neutral", "letters")}
    if not all(dev.values()):
        raise ValueError("Geometry requires completed neutral and letters dev groups.")
    tests = _test_groups(records)
    if not any(REFERENCE in indices for _, indices in tests):
        raise ValueError("Geometry requires completed neutral test_iid groups for the reference.")

    rng = np.random.default_rng(seed)
    word_counts = Counter((group["meta"]["split"], group["meta"]["word_type"])
                          for group in records)
    counts = {split: {kind: word_counts[split, "color" if kind in PAIR_TYPES[2:] else kind]
                      for kind in PAIR_TYPES} for split in DEFAULT_SPLITS}
    directions = {}
    summary = {
        "n_boot": n_boot, "seed": seed, "group_counts": counts,
        "dev_group_counts": {kind: word_counts["dev", kind]
                             for kind in ("color", "neutral", "letters")},
        "encoding": {"method": "Mean across groups after averaging ordered pairs within each "
                     "group and type, with 95% group percentile bootstrap intervals", "results": {}},
        "differences": {"method": "Cell mean minus test_iid neutral mean, with independent "
                        "group resampling for the 95% percentile intervals", "results": {}},
        "mean_vs_centered_spectrum": {"method": "Site a, across ordered pair changes. Squared "
                                      "mean norm over mean squared norm, and normalized squared "
                                      "singular values after centering", "results": {}},
        "letters_vs_neutral": {"method": "Mean cosine over ordered pairs of letters and neutral "
                               "dev directions", "results": {}},
        "site_a_identity": {"method": "Maximum absolute difference from ink t0 across prompts, "
                            "inks, layers and completed groups", "max_abs_diff": max(
                                group["meta"]["site_a_max_abs_diff"] for group in records)},
    }
    for site in SITE_KEYS:
        for layer in config["layers"]:
            key = f"{site}_L{layer}"
            neutral = _directions(dev["neutral"], key)
            letters = _directions(dev["letters"], key)
            for index, (i, j) in enumerate(PAIRS):
                pair_key = f"{key}_{COLOR_WORDS[i]}_{COLOR_WORDS[j]}"
                directions[pair_key] = neutral[index]
                directions[f"letters_{pair_key}"] = letters[index]

            neutral, letters = neutral.astype(np.float64), letters.astype(np.float64)
            cosines = _cosines(neutral, letters, _norms(neutral), _norms(letters))
            summary["letters_vs_neutral"]["results"][key] = float(cosines.mean())
            scores, glyph_changes = _encode(tests, key, neutral, site == "a")
            encoding, differences = _bootstrap_cells(scores, n_boot, rng)
            summary["encoding"]["results"][key] = encoding
            summary["differences"]["results"][key] = differences
            if site == "a":
                summary["mean_vs_centered_spectrum"]["results"][key] = {
                    f"{split}/{kind}": mean_and_spectrum(np.concatenate(changes))
                    for (split, kind), changes in glyph_changes.items()}

    atomic_npz(output / "directions.npz", **directions)
    atomic_json(output / "directions.json", {
        "layers": config["layers"], "site_keys": SITE_KEYS, "inks": COLOR_WORDS,
        "n_neutral_dev_groups": len(dev["neutral"]), "n_letters_dev_groups": len(dev["letters"]),
        "dataset_id": config["dataset_id"], "acts_run_id": run["run_id"],
    })
    atomic_json(output / "geometry_summary.json", summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--acts", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--n-boot", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261202)
    args = parser.parse_args()
    summary = run_geometry(args.acts, args.output, args.n_boot, args.seed)
    for key, cells in summary["encoding"]["results"].items():
        if key.startswith("a_L"):
            for cell, metrics in cells.items():
                split, kind = cell.split("/")
                if (split, kind) == REFERENCE or kind in PAIR_TYPES[2:]:
                    cosine = metrics["cosine"]
                    low, high = cosine["ci95"]
                    print(f"{key} {cell} cosine {cosine['mean']:.4f} (95% CI [{low:.4f}, {high:.4f}])")


if __name__ == "__main__":
    main()
