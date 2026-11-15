"""Group-level behavioral estimates, descriptive alignment, and held-out probes."""
from __future__ import annotations
import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from .common import read_json, atomic_json, complete_shard, provenance
from .dataset import load_dataset


def grouped_interval(values, groups, seed=20261115, repeats=2000):
    """Equal-weight group mean with a cluster percentile bootstrap."""
    buckets = defaultdict(list)
    for value, group in zip(values, groups):
        if value is not None:
            buckets[group].append(float(value))
    means = np.array([np.mean(v) for v in buckets.values()])
    if not len(means):
        return {"mean": None, "ci95": None, "groups": 0, "observations": 0}
    rng = np.random.default_rng(seed)
    boot = means[rng.integers(len(means), size=(repeats, len(means)))].mean(axis=1)
    return {"mean": float(means.mean()), "ci95": np.quantile(boot, [.025, .975]).tolist() if len(means) > 1 else None,
            "groups": len(means), "observations": sum(map(len, buckets.values()))}


def dependency_clusters(pairs):
    """Conservative connected components for reused receiver/donor scenes."""
    parent = {}
    def find(x):
        parent.setdefault(x, x)
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]
    for pair in pairs:
        for other in (pair["donor"], pair["random_donor"]):
            a, b = find(pair["receiver"]), find(other)
            parent[b] = a
    return {group: find(group) for group in parent}


def dependent_interval(values, groups, clusters, seed, repeats):
    """Receiver-weighted mean; resample entire dependence components."""
    by_group = defaultdict(list)
    for value, group in zip(values, groups):
        by_group[group].append(float(value))
    by_cluster = defaultdict(list)
    for group, observations in by_group.items():
        by_cluster[clusters[group]].append(float(np.mean(observations)))
    totals = np.array([sum(v) for v in by_cluster.values()])
    sizes = np.array([len(v) for v in by_cluster.values()])
    if not len(sizes):
        return {"mean": None, "ci95": None, "groups": 0, "dependence_components": 0}
    indices = np.random.default_rng(seed).integers(len(sizes), size=(repeats, len(sizes)))
    boot = totals[indices].sum(1)/sizes[indices].sum(1)
    return {"mean": float(totals.sum()/sizes.sum()),
            "ci95": np.quantile(boot, [.025, .975]).tolist() if len(sizes) > 1 else None,
            "groups": len(by_group), "dependence_components": len(sizes), "observations": len(values)}


def corresponding_query(base_queries, query):
    """Keep the textual referent fixed across a visual change.

    Position questions follow a slot; shape questions follow a shape category.
    """
    label = "target_shape" if query["family"].startswith("shape_") else "target_side"
    matches = [q for q in base_queries if q["family"] == query["family"] and q[label] == query[label]]
    if len(matches) != 1:
        raise ValueError("Query correspondence is ambiguous.")
    return matches[0]


def cosine(a, b):
    denominator = np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.dot(a, b)/denominator) if denominator > 0 else 0.0


def pool(values, coverage):
    if np.any(coverage.sum(1) <= 0):
        raise ValueError("An object has no covered visual tokens.")
    return coverage @ values / coverage.sum(1, keepdims=True)


def fit_probe(x, labels, splits, seed=20261115):
    """Tune regularization on validation; never fit scaling on validation/test."""
    x, labels, splits = np.asarray(x), np.asarray(labels), np.asarray(splits)
    train, validation = splits == "train", splits == "validation"
    if len(set(labels[train])) < 2 or not validation.any():
        return {"status": "insufficient_training_classes_or_validation"}
    best, best_c, best_score = None, None, -1.0
    validation_scores = {}
    for c in (.01, .1, 1.0, 10.0):
        classifier = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000, random_state=seed))
        classifier.fit(x[train], labels[train])
        score = float(accuracy_score(labels[validation], classifier.predict(x[validation])))
        validation_scores[str(c)] = score
        if score > best_score:
            best, best_c, best_score = classifier, c, score
    output = {"status": "ok", "C": best_c, "validation_accuracy_by_C": validation_scores,
              "training_classes": sorted(set(labels[train].tolist())), "splits": {}}
    for split in ("train", "validation", "test_iid", "test_composition"):
        mask = splits == split
        if mask.any():
            predictions = best.predict(x[mask])
            output["splits"][split] = {"n": int(mask.sum()), "accuracy": float(accuracy_score(labels[mask], predictions)),
                "balanced_accuracy": float(recall_score(labels[mask], predictions, labels=np.unique(labels[mask]), average="macro", zero_division=0)),
                "predictions": predictions.tolist(), "labels": labels[mask].tolist()}
    return output


def analyze(data, collection, output, patches=None, allow_partial=False, seed=20261115, bootstrap=2000):
    if bootstrap < 1:
        raise ValueError("bootstrap must be positive.")
    data, collection, output = Path(data), Path(collection), Path(output)
    manifest = load_dataset(data)
    run = read_json(collection / "run.json")
    if run["spec"]["config"]["dataset_id"] != manifest["dataset_id"]:
        raise ValueError("Dataset/collection mismatch.")
    layers = run["spec"]["config"]["layers"]
    included, missing = [], []
    for group in manifest["groups"]:
        path = collection / "groups" / group["group_id"]
        (included if complete_shard(path, run["run_id"]) else missing).append(group)
    if missing and not allow_partial:
        raise ValueError(f"Collection incomplete: {len(missing)} groups missing. Use --allow-partial only for diagnostics.")
    if not included:
        raise ValueError("No completed groups to analyze.")
    behavior = defaultdict(lambda: ([], []))
    changes = defaultdict(lambda: ([], []))
    alignments = defaultdict(lambda: ([], []))
    probe_rows = defaultdict(list)
    for group in included:
        gid, split = group["group_id"], group["split"]
        folder = collection / "groups" / gid
        record = read_json(folder / "behavior.json")
        scenes = {s["variant"]: s for s in record["scenes"]}
        for variant, scene in scenes.items():
            with np.load(folder / f"{variant}.npz", allow_pickle=False) as stored:
                visual_representations = [("vision_premerge", "raw"), ("vision_merged", "merged")]
                visual_representations += [(f"visual_{layer}", "merged") for layer in layers]
                for representation, grid in visual_representations:
                    pooled = pool(stored[representation], stored[f"{grid}_coverage"])
                    for side, obj in enumerate(scene["objects"]):
                        probe_rows[(representation, "object_regions")].append({"x": pooled[side], "split": split,
                            "group": gid, "query": f"region_{side}", "variant": variant,
                            "target_side": side, "target_shape": obj["shape"], "target_color": obj["color"]})
                for i, query in enumerate(scene["queries"]):
                    for metric in ("correct", "correct_margin", "selection_margin"):
                        key = f"{split}/{query['family']}/{variant}/{metric}"
                        behavior[key][0].append(query[metric])
                        behavior[key][1].append(gid)
                    for layer in layers:
                        probe_rows[(f"layer_{layer}", query["family"])].append({"x": stored[f"last_{layer}"][i], "split": split,
                            "group": gid, "query": query["query_id"], "variant": variant,
                            **{name: query[name] for name in ("target_side", "target_shape", "target_color")}})
                    base = corresponding_query(scenes["base"]["queries"], query)
                    if variant != "base":
                        for metric, value in (("prediction_changed", query["prediction"] != base["prediction"]),
                                              ("answer_changed", query["answer"] != base["answer"]),
                                              ("margin_change", query["correct_margin"]-base["correct_margin"])):
                            key = f"{split}/{query['family']}/{variant}/{metric}"
                            changes[key][0].append(value)
                            changes[key][1].append(gid)
            if variant == "repeated_color":
                for repeated, control in zip(scene["queries"], scenes["nonrepeated_recolor"]["queries"]):
                    # Position-shape questions keep the correct shape fixed under both recolorings.
                    if repeated["family"] == "position_shape":
                        role = "unchanged_object" if repeated["target_side"] == group["edited_side"] else "recolored_object"
                        for metric in ("correct", "correct_margin"):
                            key = f"{split}/repeat_minus_nonrepeat/{role}/{metric}"
                            changes[key][0].append(float(repeated[metric])-float(control[metric]))
                            changes[key][1].append(gid)
        with np.load(folder / "base.npz", allow_pickle=False) as base, np.load(folder / "position_swap.npz", allow_pickle=False) as swap:
            representations = [("vision_premerge", "raw"), ("vision_merged", "merged")]
            representations += [(f"visual_{layer}", "merged") for layer in layers]
            for name, grid in representations:
                a, b = base[name], swap[name]
                a, b = pool(a, base[f"{grid}_coverage"]), pool(b, swap[f"{grid}_coverage"])
                slot_similarity = np.mean([cosine(a[i], b[i]) for i in range(2)])
                content_similarity = np.mean([cosine(a[i], b[1-i]) for i in range(2)])
                for metric, value in (("slot_cosine", slot_similarity), ("content_cosine", content_similarity),
                                      ("content_minus_slot", content_similarity-slot_similarity)):
                    key = f"{split}/{name}/{metric}"
                    alignments[key][0].append(value)
                    alignments[key][1].append(gid)
    summarize = lambda table: {key: grouped_interval(v, g, seed, bootstrap) for key, (v, g) in sorted(table.items())}
    probe_results = {}
    for (layer, family), rows in probe_rows.items():
        x, splits = np.stack([r["x"] for r in rows]), [r["split"] for r in rows]
        for label in ("target_side", "target_shape", "target_color"):
            y = [str(r[label]) for r in rows]
            result = fit_probe(x, y, splits, seed)
            # Keep trial IDs and clustered intervals alongside predictions for audit.
            if result["status"] == "ok":
                for split, values in result["splits"].items():
                    ids = [r for r in rows if r["split"] == split]
                    values["trial_ids"] = [f"{r['group']}/{r['variant']}/{r['query']}" for r in ids]
                    values["accuracy_group_interval"] = grouped_interval(
                        np.array(values["predictions"]) == np.array(values["labels"]), [r["group"] for r in ids], seed, bootstrap)
            probe_results[f"{layer}/{family}/{label}"] = result
    patch_summary = {}
    if patches:
        patches = Path(patches)
        patch_run = read_json(patches / "run.json")
        if patch_run["spec"]["config"]["parent_run"] != run["run_id"]:
            raise ValueError("Patch results refer to a different collection.")
        table = defaultdict(lambda: ([], []))
        pairs = patch_run["spec"]["config"]["plan"]["pairs"]
        missing_pairs = []
        for pair in pairs:
            folder = patches / "pairs" / pair["pair_id"]
            if not complete_shard(folder, patch_run["run_id"]):
                missing_pairs.append(pair["pair_id"])
                continue
            for row in read_json(folder / "results.json")["rows"]:
                for population in ("all_pairs", "both_correct"):
                    if population == "both_correct" and not row["both_baselines_correct"]:
                        continue
                    prefix = f"{pair['split']}/{row['control']}/layer_{row['layer']}/{population}"
                    metrics = {"selection_margin_change": row["selection_margin_change"], "max_score_change": row["max_score_change"]}
                    metrics.update({f"outcome_{label}": label in row["outcome_matches"] for label in ("receiver_original", "selection_transfer", "donor_answer", "other")})
                    for metric, value in metrics.items():
                        key = f"{prefix}/{metric}"
                        table[key][0].append(value)
                        table[key][1].append(pair["receiver"])
        if missing_pairs and not allow_partial:
            raise ValueError("Patch results incomplete; use --allow-partial only for diagnostics.")
        clusters = dependency_clusters(pairs)
        patch_summary = {"metrics": {key: dependent_interval(v, g, clusters, seed, bootstrap) for key, (v, g) in sorted(table.items())},
                         "resampling_unit": "connected_receiver_donor_components", "missing_pairs": missing_pairs,
                         "excluded": patch_run["spec"]["config"]["plan"]["excluded"]}
    result = {"collection_run_id": run["run_id"], "dataset_id": manifest["dataset_id"],
              "partial": bool(missing or patch_summary.get("missing_pairs")),
              "included_groups": [g["group_id"] for g in included], "missing_groups": [g["group_id"] for g in missing],
              "analysis_config": {"seed": seed, "bootstrap": bootstrap}, "environment": provenance(),
              "behavior": summarize(behavior), "paired_changes": summarize(changes),
              "descriptive_alignment": summarize(alignments), "probes": probe_results, "patching": patch_summary}
    atomic_json(output / "analysis.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True)
    parser.add_argument("--collection", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--patches")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--seed", type=int, default=20261115)
    parser.add_argument("--bootstrap", type=int, default=2000)
    result = analyze(**vars(parser.parse_args()))
    print(f"Analysis complete: {len(result['included_groups'])} groups; partial={result['partial']}")

if __name__ == "__main__":
    main()
