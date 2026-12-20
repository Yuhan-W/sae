"""CPU analysis of held-out c24 ink writes and latent reuse."""

import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import torch

from experiments.sae_analysis.sae import TopKSAE
from experiments.stroop.dataset import COLOR_WORDS, load_dataset
from experiments.stroop.geometry import PAIRS, TEST_SPLITS
from experiments.stroop.sae_codes import FORWARD_PAIRS, KMAX, SEEDS, _checkpoint
from experiments.stroop.sae_transfer import pca_write, sae_budget_write
from experiments.visual_binding.common import atomic_json, complete_shard, digest, file_hash, read_json

COMPARISONS = ((4, 1), (1, 1), (4, 4))
METRICS = ("cos_pca", "cos_delta", "norm_ratio")
FORWARD = [PAIRS.index(pair) for pair in FORWARD_PAIRS]
REVERSE = [PAIRS.index((j, i)) for i, j in FORWARD_PAIRS]


def _bases(path, saes):
    d = saes[0].d
    arrays = {}
    with np.load(path) as archive:
        def load(key, shape, integer=False):
            a = archive[key]
            if a.shape != shape or (integer and a.dtype.kind not in "iu"):
                raise ValueError(f"Invalid prepared array {key}, expected {shape}")
            return a

        for t in (0, 1):
            key = f"c24_t{t}"
            ranks = load(f"pcarank_{key}", (len(PAIRS),), True)
            if np.any((ranks < 4) | (ranks > d)):
                raise ValueError(f"Invalid PCA ranks for {key}")
            arrays[t] = load(f"pca_{key}", (len(PAIRS), d, KMAX))[:, :, :4].astype(float)
            for s, sae in saes.items():
                rank = load(f"rank_{key}_s{s}", (len(PAIRS), KMAX), True)
                if (sae.d != d or rank.min() < 0 or rank.max() >= sae.width
                        or np.any(np.diff(np.sort(rank, axis=1), axis=1) == 0)):
                    raise ValueError(f"Invalid ranking for {key}_s{s}")
                arrays[t, s] = rank[:, :4].astype(np.int64)
    return arrays


def _captures(codes, run_id, d, reference):
    records, hashes = {}, {}
    max_relative_state_diff = 0.0
    for folder in sorted((codes / "groups").iterdir()):
        if not folder.is_dir():
            continue
        if not complete_shard(folder, run_id):
            raise ValueError(f"Incomplete capture {folder}")
        meta = read_json(folder / "meta.json")
        gid, split, kind = (meta[k] for k in ("group_id", "split", "word_type"))
        if not ((split == "dev" and kind == "neutral") or
                (split in TEST_SPLITS and kind in ("neutral", "letters", "color"))):
            continue
        if gid in records or (reference is not None and gid not in reference):
            raise ValueError(f"Unexpected capture group {gid}")
        hashes[gid] = file_hash(folder / "complete.json")
        records[gid] = {"split": split, "kind": kind}
        ref = reference[gid] if reference is not None else None
        if ref is not None and (ref["split"] != split or ref["kind"] != kind):
            raise ValueError(f"Capture metadata mismatch for {gid}")
        with np.load(folder / "codes.npz") as archive:
            for t in (0, 1):
                key = f"c_h_t{t}_L24"
                h = archive[key]
                if h.shape != (len(COLOR_WORDS), d):
                    raise ValueError(f"Invalid shape for {gid} {key}")
                if not np.isfinite(h).all():
                    raise ValueError(f"Non-finite capture states for {gid} {key}")
                if ref is None:
                    records[gid][t] = h
                    continue
                baseline = ref[t].astype(np.float64)
                norm = np.linalg.norm(baseline, axis=1)
                diff = np.linalg.norm(h - baseline, axis=1)
                relative = np.divide(diff, norm, out=np.where(diff == 0, 0., np.inf), where=norm > 0)
                worst = float(relative.max())
                if worst > 1e-3:
                    raise ValueError(f"Capture mismatch for {gid} {key}: relative state difference {worst:.6g}")
                max_relative_state_diff = max(max_relative_state_diff, worst)
    if reference is not None and reference.keys() != records.keys():
        raise ValueError(f"Missing capture group {min(reference.keys() - records.keys())}")
    for split in ("dev", *TEST_SPLITS):
        if not any(r["split"] == split and r["kind"] == "neutral" for r in records.values()):
            raise ValueError(f"No neutral groups in {split}")
    return records, digest(hashes), max_relative_state_diff


def _behavior(transfer, records):
    retained, hashes = set(), {}
    for path in sorted((transfer / "groups").glob("*/rows.json")):
        hashes[path.parent.name] = file_hash(path)
        for row in read_json(path):
            gid = row["group_id"]
            if gid not in records:
                raise ValueError(f"Transfer group absent from capture: {gid}")
            if (row["question"] == "ink" and row["site"] == "c" and row["layer"] == 24
                    and row["pair_type"] == "neutral" and not row["excluded"]):
                pair = tuple(COLOR_WORDS.index(row[k]) for k in ("ink_from", "ink_to"))
                retained.add((gid, row["template"], PAIRS.index(pair)))
    if not hashes:
        raise ValueError(f"No transfer rows in {transfer}")
    return retained, digest(hashes)


def _load(paths, dataset_id, reference):
    root, prepared, codes, transfer = paths
    meta = read_json(prepared / "prepared.json")
    run = read_json(codes / "run.json")
    if meta["codes_run_id"] != run["run_id"]:
        raise ValueError("Prepared codes_run_id differs from capture")
    if (meta["dataset_id"] != dataset_id or
            run.get("spec", {}).get("config", {}).get("dataset_id", dataset_id) != dataset_id):
        raise ValueError("Dataset ID mismatch")
    saes, hashes = {}, {}
    for s in SEEDS:
        path = _checkpoint(root, "c24", s)
        key = f"c24_s{s}"
        hashes[key] = file_hash(path)
        if meta["sae_sha256"].get(key) != hashes[key]:
            raise ValueError(f"Checkpoint hash mismatch for {key}")
        saes[s] = TopKSAE.from_checkpoint(path, map_location="cpu").float().eval()
    bases = _bases(prepared / "prepared.npz", saes)
    records, capture_hash, max_relative_state_diff = _captures(codes, run["run_id"], saes[0].d, reference)
    retained, transfer_hash = _behavior(transfer, records)
    info = dict(zip(("sae_root", "prepared", "codes", "transfer"), map(str, paths)))
    info.update(codes_run_id=run["run_id"], sae_sha256=hashes, capture_digest=capture_hash,
                transfer_digest=transfer_hash, retained_rows=len(retained),
                max_relative_state_diff=max_relative_state_diff,
                input_sha256={p.name: file_hash(p) for p in
                              (prepared / "prepared.json", prepared / "prepared.npz", codes / "run.json")})
    return (saes, bases, retained), records, info


def _metrics(edit, p, delta):
    e_norm, p_norm, raw_norm = (np.linalg.norm(x, axis=1) for x in (edit, p, delta))
    def cosine(x, norm):
        return np.divide(np.sum(edit * x, axis=1), e_norm * norm,
                         out=np.zeros_like(norm), where=e_norm * norm > 0)
    ratio = np.divide(e_norm, p_norm, out=np.zeros_like(p_norm), where=p_norm > 0)
    return np.column_stack((cosine(p, p_norm), cosine(delta, raw_norm), ratio,
                            e_norm == 0, p_norm == 0))


def _writes(h, z, sae, ranking, pca):
    # Store scalar metrics only, with axes comparison, ordered pair, group, metric.
    rows = np.empty((len(COMPARISONS), len(PAIRS), len(h), 5))
    for a, (i, j) in enumerate(PAIRS):
        delta = np.subtract(h[:, j], h[:, i], dtype=np.float64)
        indices = torch.as_tensor(ranking[a])
        edits = {k: sae_budget_write(z[:, i], z[:, j], sae, indices[:k]).double().numpy()
                 for k in (1, 4)}
        projections = {k: pca_write(delta, pca[a, :, :k]) for k in (1, 4)}
        for b, (k, l) in enumerate(COMPARISONS):
            rows[b, a] = _metrics(edits[k], projections[l], delta)
    return rows


def _values(x):
    return dict(zip(METRICS, x.tolist()))


def _median(x):
    return np.median(x, axis=0) if len(x) else np.full(3, np.nan)


def _aggregate(rows, keep):
    ordered = np.array([_median(row[mask, :3]) for row, mask in zip(rows, keep)])
    unordered = (ordered[FORWARD] + ordered[REVERSE]) / 2
    def summary(x):
        return _values(_median(x[np.isfinite(x[:, 0])]))
    return dict(ordered=summary(ordered), unordered=summary(unordered),
                pair_medians=ordered.tolist(), unordered_medians=unordered.tolist(),
                counts=keep.sum(axis=1).tolist())


def _zeros(rows):
    return dict(rows=len(rows), zero_sae=int(rows[:, 3].sum()), zero_pca=int(rows[:, 4].sum()),
                zero_sae_rate=float(rows[:, 3].mean()) if len(rows) else None,
                zero_pca_rate=float(rows[:, 4].mean()) if len(rows) else None)


def _analysis_a(results, writes, groups, runs, s, t, behavior):
    for b, (k, l) in enumerate(COMPARISONS):
        comparison = f"sae{k}_pca{l}"
        valid = ~np.logical_or.reduce([x[b, :, :, 4] for x in writes.values()])
        matched = valid & ~np.logical_or.reduce([x[b, :, :, 3] for x in writes.values()])
        for name, x in writes.items():
            retained = runs[name][2]
            for (split, kind), (ids, idx) in groups.items():
                if split == "dev":
                    continue
                rows = x[b][:, idx]
                item = dict(split=split, word_type=kind, seed=s, template=t, comparison=comparison,
                            **_zeros(rows.reshape(-1, 5)), excluded_pca=int((~valid[:, idx]).sum()),
                            primary=_aggregate(rows, valid[:, idx]),
                            matched=_aggregate(rows, matched[:, idx]))
                results[name]["A"].append(item)
                if kind == "neutral":
                    pooled = behavior[name, split, comparison, s]
                    for g, gid in enumerate(ids):
                        for a in range(len(PAIRS)):
                            if (gid, t, a) in retained:
                                pooled[gid].append((rows[a, g], valid[a, idx[g]]))


def _pool(groups):
    means, rows = [], []
    for entries in groups.values():
        rows.extend(row for row, _ in entries)
        kept = [row[:3] for row, valid in entries if valid]
        if kept:
            means.append(np.mean(kept, axis=0))
    return dict(**_zeros(np.asarray(rows).reshape(-1, 5)), groups=len(means),
                excluded_pca=sum(not valid for entries in groups.values() for _, valid in entries),
                **_values(_median(means)))

def _capture(columns, target):
    """Project onto the column span, discarding arbitrary QR completion directions."""
    if target.shape[1] == 0:
        return np.nan
    q, r = np.linalg.qr(columns)
    if columns.shape[1] > columns.shape[0] or np.min(abs(np.diag(r))) < 1e-10:
        u, values, _ = np.linalg.svd(r, full_matrices=False)
        q = q @ u[:, values > values[0] * max(columns.shape) * np.finfo(float).eps]
    return float(np.sum((q.T @ target) ** 2) / target.shape[1])


def _null(observed, draws, test=False):
    out = dict(observed=float(observed), null_mean=float(np.mean(draws)),
               null_p95=float(np.percentile(draws, 95)))
    if test:
        out["p"] = (1 + int(np.count_nonzero(draws >= observed))) / (1 + len(draws))
    return out


def _frequency_deciles(frequency, active):
    if not len(active):
        raise ValueError("No active latents for the frequency-matched null")
    cuts = np.quantile(frequency[active], np.arange(1, 10) / 10)
    bins = np.searchsorted(cuts, frequency)
    pools = [active[bins[active] == b] for b in range(10)]
    return bins, pools


def _matched_samples(selected, bins, pools, n, rng, context):
    samples = np.empty((n, len(selected)), dtype=int)
    selected_bins = bins[selected]
    for b in np.unique(selected_bins):
        slots = np.flatnonzero(selected_bins == b)
        if len(pools[b]) < len(slots):
            raise ValueError(f"Insufficient active latents in decile {b} for {context}")
        samples[:, slots] = [rng.choice(pools[b], len(slots), replace=False) for _ in range(n)]
    return samples


def _static(decoder, top, pca, frequency, bins, pools, n, entropy):
    result = []
    for a, selected in enumerate(top):
        rng = np.random.default_rng([*entropy, a])
        samples = _matched_samples(selected, bins, pools, n, rng, f"pair {a}")
        u = pca[a, :, :1]
        draws = [_capture(decoder[:, sample], u) for sample in samples]
        result.append(dict(pair_index=a, inactive=int(sum(frequency[selected] == 0)),
                           reference=4 / len(decoder),
                           **_null(_capture(decoder[:, selected], u), draws)))
    return result


def _overlap(top):
    shared, disjoint = [], []
    for a, b in combinations(range(len(top)), 2):
        x, y = set(top[a]), set(top[b])
        values = shared if set(FORWARD_PAIRS[a]) & set(FORWARD_PAIRS[b]) else disjoint
        values.append(len(x & y) / len(x | y))
    return dict(union_size=len(np.unique(top)), shared=float(np.mean(shared)),
                disjoint=float(np.mean(disjoint)), top4=top.tolist())


def _preferences(profile):
    peak = profile.max(axis=0)
    magnitude = np.abs(profile).max(axis=0)
    unique = ((profile == peak).sum(axis=0) == 1) & (magnitude > 0)
    pref = np.where(unique, profile.argmax(axis=0), -1)
    gap = peak - (profile.sum(axis=0) - peak) / (len(profile) - 1)
    selectivity = np.divide(gap, magnitude, out=np.zeros_like(gap), where=magnitude > 0)
    return pref, selectivity


def _indexed(profile, local):
    pref, selectivity = _preferences(profile)
    i, j = np.asarray(FORWARD_PAIRS).T
    def flags(p):
        return ((p[local] == i[:, None]).any(axis=1) &
                (p[local] == j[:, None]).any(axis=1))
    return np.stack((flags(pref), flags(np.where(selectivity >= .5, pref, -1))))


def _permute(z, rng):
    order = np.stack([rng.permutation(len(COLOR_WORDS)) for _ in z])
    return z[np.arange(len(z))[:, None], order]


def _profiles(z, scopes, local, n, rng):
    # Reuse each joint permutation for the pooled and split-specific estimates.
    draws = {key: np.empty((n, 2)) for key in scopes}
    for a in range(n):
        shuffled = _permute(z, rng)
        for key, idx in scopes.items():
            draws[key][a] = _indexed(shuffled[idx].mean(axis=0), local).mean(axis=1)
    result = {}
    for key, idx in scopes.items():
        profile = z[idx].mean(axis=0)
        pref, selectivity = _preferences(profile)
        flags = _indexed(profile, local)
        result[key] = dict(no_preference=int(sum(pref < 0)), profiles=profile.tolist(),
                           preference=[None if p < 0 else int(p) for p in pref],
                           selectivity=selectivity.tolist(), indexed=flags.tolist(),
                           all=_null(flags[0].mean(), draws[key][:, 0], True),
                           selective=_null(flags[1].mean(), draws[key][:, 1], True))
    return result


def _additive(h, dev, tests):
    mu = h[dev].mean(axis=0, dtype=float)
    u, values, _ = np.linalg.svd((mu - mu.mean(axis=0)).T, full_matrices=False)
    u = u[:, values > 1e-6 * values[0]]
    residual = {}
    for split, idx in tests.items():
        pairs = []
        for i, j in FORWARD_PAIRS:
            delta = np.subtract(h[idx, j], h[idx, i], dtype=float)
            energy = np.sum(delta ** 2, axis=1)
            error = np.sum((delta - (mu[j] - mu[i])) ** 2, axis=1)
            valid = energy > 0
            pairs.append(float(np.median(error[valid] / energy[valid])) if valid.any() else np.nan)
        finite = [v for v in pairs if np.isfinite(v)]
        residual[split] = dict(pairs=pairs, median=float(np.median(finite)) if finite else None)
    return u, residual


def _reuse(z, dev, tests, sae, top, pca, u, n, seed, index, s, t):
    decoder = sae.W_dec.double().numpy()
    frequency = (z[dev] != 0).double().mean(dim=(0, 1)).numpy()
    active = np.flatnonzero(frequency)
    union = np.unique(top[FORWARD])
    bins, pools = _frequency_deciles(frequency, active)
    static = _static(decoder, top, pca, frequency, bins, pools, n, [seed, index, s, t])
    pooled = np.concatenate(list(tests.values()))
    scopes = {key: np.searchsorted(np.sort(pooled), idx) for key, idx in tests.items()}
    scopes["pooled"] = slice(None)
    codes = z.numpy()[np.sort(pooled)][:, :, union].astype(float)
    profiles = _profiles(codes, scopes, np.searchsorted(union, top[FORWARD]), n,
                         np.random.default_rng([seed, 1, index, s, t]))
    rng = np.random.default_rng([seed, 2, index, s, t])
    samples = _matched_samples(union, bins, pools, n, rng, "the union null")
    draws = [_capture(decoder[:, sample], u) for sample in samples]
    return dict(seed=s, template=t, active=len(active), union=union.tolist(), static=static,
                B1=_overlap(top[FORWARD]), B2=profiles,
                B3=dict(inactive=int(np.count_nonzero(frequency[union] == 0)),
                        **_null(_capture(decoder[:, union], u), draws)))


def _range(values):
    finite = [x for x in values if x is not None and np.isfinite(x)]
    return [min(finite), max(finite)] if finite else [None, None]


def _summarize(result):
    ranges = {}
    for row in result["A"]:
        key = "/".join(row[k] for k in ("split", "word_type", "comparison"))
        ranges.setdefault(key, []).append(row)
    result["ranges"] = {}
    for key, rows in ranges.items():
        summary = {m: _range(r[m] for r in rows) for m in ("zero_sae_rate", "zero_pca_rate")}
        for support in ("primary", "matched"):
            summary[support] = {
                order: {m: _range(r[support][order][m] for r in rows) for m in METRICS}
                for order in ("ordered", "unordered")}
        result["ranges"][key] = summary
    result["aligned"] = all(
        r["primary"]["ordered"]["cos_pca"] >= .9
        for r in result["A"] if r["word_type"] == "neutral" and r["comparison"] == "sae4_pca1")


@torch.inference_mode()
def _analyze(records, runs, n, seed):
    ids = sorted(records)
    groups = {}
    for i, gid in enumerate(ids):
        r = records[gid]
        names, indices = groups.setdefault((r["split"], r["kind"]), ([], []))
        names.append(gid)
        indices.append(i)
    dev = groups["dev", "neutral"][1]
    tests = {split: groups[split, "neutral"][1] for split in TEST_SPLITS}
    results = {name: dict(A=[], behavioral=[], dictionaries=[]) for name in runs}
    additive = []
    behavior = defaultdict(lambda: defaultdict(list))
    for t in (0, 1):
        h = np.stack([records[gid][t] for gid in ids]).astype(np.float32)
        u, residual = _additive(h, dev, tests)
        additive.append(dict(template=t, rank=u.shape[1], residual=residual))
        for s in SEEDS:
            writes = {}
            for index, (name, (saes, bases, _)) in enumerate(runs.items()):
                sae = saes[s]
                z = sae.encode_raw(torch.as_tensor(h.reshape(-1, sae.d))).reshape(
                    len(ids), len(COLOR_WORDS), sae.width)
                writes[name] = _writes(h, z, sae, bases[t, s], bases[t])
                results[name]["dictionaries"].append(
                    _reuse(z, dev, tests, sae, bases[t, s], bases[t], u, n, seed, index, s, t))
            _analysis_a(results, writes, groups, runs, s, t, behavior)
    for (name, split, comparison, s), entries in behavior.items():
        results[name]["behavioral"].append(dict(split=split, seed=s, comparison=comparison,
                                                **_pool(entries)))
    for result in results.values():
        _summarize(result)
    return dict(inks=COLOR_WORDS, ordered_pairs=PAIRS, unordered_pairs=FORWARD_PAIRS,
                metric_order=METRICS, additive=additive, runs=results)

def _markdown(report):
    lines = ["# c24 ink geometry", "",
             "Do four selected latents write along the first dev PCA direction on held-out groups?",
             "Ranges cover SAE seeds and templates. Behavioral cosines pool templates within groups.",
             "", "## A. SAE4 versus PCA1", "",
             "Alignment requires the median over ordered pairs of the group-median cosine to reach 0.9 "
             "for every split, template and seed.",
             "Static capture is averaged over ordered pairs before taking ranges.", "",
             "| Run | IID | Font | Matched IID | Matched font | Behavioral IID | Behavioral font "
             "| Static | Static null mean | Aligned |", "|" + "---|" * 10]

    def fmt(bounds):
        lo, hi = bounds
        return "NA" if lo is None else f"{lo:.4g}–{hi:.4g}"

    def row(name, cells):
        lines.append("| " + " | ".join([name, *cells]) + " |")

    for name, result in report["runs"].items():
        cells = [fmt(result["ranges"][f"{split}/neutral/sae4_pca1"][support]["ordered"]["cos_pca"])
                 for support in ("primary", "matched") for split in TEST_SPLITS]
        cells.extend(fmt(_range(r["cos_pca"] for r in result["behavioral"]
                                if r["split"] == split and r["comparison"] == "sae4_pca1"))
                     for split in TEST_SPLITS)
        cells.extend(fmt(_range(np.mean([p[m] for p in d["static"]])
                                for d in result["dictionaries"])) for m in ("observed", "null_mean"))
        row(name, cells + ["yes" if result["aligned"] else "no"])
    lines.extend(["", "## B. Ink reuse and additive structure", "",
                  "Ink indexing uses pooled test profiles. Union capture uses a frequency-matched null.",
                  "", "| Run | Union | Shared Jaccard | Disjoint Jaccard | Indexed | Selective "
                  "| Indexed null mean | Union capture | Union null mean |", "|" + "---|" * 9])
    for name, result in report["runs"].items():
        ds = result["dictionaries"]
        cells = [fmt(_range(d["B1"][m] for d in ds)) for m in ("union_size", "shared", "disjoint")]
        cells.extend(fmt(_range(d["B2"]["pooled"][k][m] for d in ds))
                     for k, m in (("all", "observed"), ("selective", "observed"), ("all", "null_mean")))
        cells.extend(fmt(_range(d["B3"][m] for d in ds)) for m in ("observed", "null_mean"))
        row(name, cells)
    for item in report["additive"]:
        lines.append(f"\nTemplate {item['template']} has dev rank {item['rank']}. Median residual energy "
                     + ", ".join(f"{k} = {v['median']}" for k, v in item["residual"].items()) + ".")
    lines.extend(["", "Geometry alone cannot establish causal mediation. Ink preference may reflect glyph "
                  "area. No size-matched neutral check is available. Rankings select endpoint differences "
                  "on dev, so the permutation test assesses held-out replication.",
                  "", "See geometry.json for matched budgets, zero rates, descriptive letters and color "
                  "groups, per-pair results, profiles and null statistics.", ""])
    return "\n".join(lines)


def _clean(x):
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    return None if isinstance(x, float) and not np.isfinite(x) else x


def run(output, data, specifications, n_null=1000, seed=20261214):
    if n_null < 1 or not specifications:
        raise ValueError("Require positive n_null and at least one run")
    dataset_id = load_dataset(data)["dataset_id"]
    manifest = dict(data=str(data.resolve()), dataset_id=dataset_id, n_null=n_null, seed=seed,
                    runs={}, numpy=np.__version__, torch=torch.__version__)
    runs, reference = {}, None
    for index, spec in enumerate(specifications):
        name, _, paths = spec.partition("=")
        if not name or name in runs or len(paths.split(",")) != 4:
            raise ValueError("Expected unique NAME=SAE_ROOT,PREPARED_DIR,CODES_DIR,TRANSFER_DIR")
        paths = [Path(p).resolve() for p in paths.split(",")]
        runs[name], records, info = _load(paths, dataset_id, reference)
        if reference is None:
            reference = records
        manifest["runs"][name] = dict(index=index, **info)
    manifest["groups"] = {gid: [r["split"], r["kind"]] for gid, r in reference.items()}
    manifest["validated"] = ["capture shards", "run and dataset IDs", "checkpoint hashes",
                             "prepared shapes, rankings and ranks", "group IDs, splits and word types",
                             "c24 states within 1e-3 relative difference of the first run"]
    report = _clean(_analyze(reference, runs, n_null, seed))
    atomic_json(output / "geometry.json", report)
    atomic_json(output / "manifest.json", manifest)
    (output / "geometry.md").write_bytes(_markdown(report).encode("utf-8"))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["run"])
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--run", required=True, action="append")
    parser.add_argument("--n-null", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261214)
    args = parser.parse_args(argv)
    run(args.output, args.data, args.run, args.n_null, args.seed)


if __name__ == "__main__":
    main()
