"""Measure finite-grid geometry and paired recovery of visual-query effects."""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.visual_binding.spectral.native_query_rank import (
    CONDITIONS, RANKS, ROOT, SEED, SOURCE, edges, increments, read_archive,
)

DEST = Path(__file__).parents[1]/"results/2026-12-14-native-query-rank"
BOOT = np.random.default_rng(SEED).integers(16, size=(10000, 16))


def interval(x):
    return [float(x.mean()), *np.quantile(x[BOOT].mean(1), [.025, .975]).tolist()]


def ratio(a, b):
    return [float(a.sum()/b.sum()), *np.quantile(a[BOOT].sum(1)/b[BOOT].sum(1), [.025, .975]).tolist()]


def spectrum(d):
    x = d.reshape(-1, d.shape[-1])
    s = np.sqrt(np.maximum(0., np.linalg.eigvalsh(x @ x.T)[::-1]))
    cumulative = np.cumsum(s**2)/np.sum(s**2)
    return dict(singular_values=s.tolist(), cumulative=cumulative.tolist(),
                thresholds={str(t): int(np.searchsorted(cumulative, t)+1) for t in (.5,.8,.9,.95,.99)})


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def planes(grid):
    """A bilinear interpolant's two coordinate derivatives at each cell center."""
    g = grid.reshape(*grid.shape[:-2], 3, 3, grid.shape[-1])
    dx = np.diff(g, axis=-2)
    dy = np.diff(g, axis=-3)
    x = (dx[..., 1:, :, :]+dx[..., :-1, :, :])/2
    y = (dy[..., 1:, :]+dy[..., :-1, :])/2
    x = x.reshape(*grid.shape[:-2], 4, -1)
    y = y.reshape(x.shape)
    return np.linalg.qr(np.stack((x, y), axis=-1), mode="reduced")[0]


def angles(a, b):
    cosines = np.linalg.svd(a.swapaxes(-1, -2) @ b, compute_uv=False)
    return np.degrees(np.arccos(np.clip(cosines, 0, 1)))


def bending(grid):
    """Turning of consecutive edges and normal acceleration at the grid center."""
    g = grid.reshape(*grid.shape[:-2], 3, 3, grid.shape[-1])
    dx = np.diff(g, axis=-2)
    dy = np.diff(g, axis=-3).swapaxes(-3, -2)
    steps = np.stack((dx, dy), axis=-4)
    a, b = steps[..., 0, :], steps[..., 1, :]
    turn = np.degrees(np.arccos(np.clip((unit(a)*unit(b)).sum(-1), -1, 1)))
    mid_a, mid_b = a[..., 1, :], b[..., 1, :]
    tangent = np.linalg.qr((mid_a+mid_b).swapaxes(-1, -2), mode="reduced")[0]
    second = mid_b-mid_a
    normal = second - (second @ tangent) @ tangent.swapaxes(-1, -2)
    size = np.linalg.norm(mid_a, axis=-1)+np.linalg.norm(mid_b, axis=-1)
    return turn, np.linalg.norm(normal, axis=-1)/size


def geometry(q, meta, folds):
    d = increments(q)
    p = np.asarray(meta["positions"])
    x, y = p.T
    a, b = edges().reshape(-1, 2).T
    result = dict(spectrum=spectrum(d))
    # Fit edge differences in training groups only. Balance the two layouts.
    total = (d*d).sum((0, 2, 3))
    errors = {}
    for name, features in [("linear", p), ("separable", np.c_[x,y,x*x,y*y]),
                            ("quadratic", np.c_[x,y,x*x,y*y,x*y]),
                            ("grid", np.eye(9))]:
        design = features[b]-features[a]
        projection = design @ np.linalg.pinv(design)
        sse = np.zeros(16)
        for f in range(4):
            train_mean = d[:, folds!=f].mean((0,1))
            predicted = projection @ train_mean
            sse[folds==f] = ((d[:, folds==f]-predicted)**2).sum((0,2,3))
        errors[name] = sse
    result["predictable_energy"] = {k: ratio(total-e, total) for k, e in errors.items()}
    result["quadratic_gain"] = ratio(errors["linear"]-errors["quadratic"], total)
    result["grid_gain_over_quadratic"] = ratio(errors["quadratic"]-errors["grid"], total)
    # Adjacent cells share an edge. Compare these rotations with independent group means.
    left, right = [0,2,0,1], [1,3,2,3]
    local = planes(q)
    adjacent = angles(local[:, :, left], local[:, :, right])
    mean = q.mean((0, 1))
    common = planes(mean)
    turn, normal = bending(q)
    mt, mn = bending(mean)
    result["adjacent_angles"] = [interval(adjacent[..., j].mean((0,2))) for j in (0,1)]
    result["mean_grid_angles"] = angles(common[left],common[right]).mean(0).tolist()
    result["turn_degrees"] = [interval(turn[:, :, j].mean((0,2))) for j in (0,1)]
    result["normal_bend"] = [interval(normal[:, :, j].mean(0)) for j in (0,1)]
    result["mean_grid_turn"] = mt.mean(-1).tolist()
    result["mean_grid_bend"] = mn.tolist()
    first, second = planes(q[:, :8].mean((0,1))), planes(q[:, 8:].mean((0,1)))
    result["split_same_cell"] = angles(first,second).mean(0).tolist()
    result["split_adjacent"] = angles(first[left+right],second[right+left]).mean(0).tolist()
    result["per_layout"] = {}
    for i, layout in enumerate(meta["scenes"]):
        result["per_layout"][layout] = dict(turn=turn[i].mean((0,2)).tolist(),
                    adjacent=adjacent[i].mean((0,1)).tolist(), normal=normal[i].mean(0).tolist())
    return result


def analyze_geometry():
    cfg = json.loads((ROOT/"jobs.json").read_text())
    meta, values, hashes = read_archive()
    assert hashes == cfg["hashes"]
    folds = np.asarray(cfg["folds"])
    results = dict(source_hashes=hashes, ranks=RANKS, seed=SEED, folds=folds.tolist(),
                   revision=meta["revision"], source_seed=meta["seed"])
    for j, label in enumerate(meta["question_order"]):
        results[label] = geometry(values[:, :, :, j], meta, folds)
        print(label, {k:v for k,v in results[label].items() if k not in ("spectrum","per_layout")})
        print("Spectrum", results[label]["spectrum"]["thresholds"])
    results["difference"] = geometry(values[:, :, :, 0]-values[:, :, :, 1], meta, folds)
    results["stationary_to_mover_rms"] = float(np.linalg.norm(increments(values[:, :, :, 1])) /
                                               np.linalg.norm(increments(values[:, :, :, 0])))
    orth = np.linalg.qr(np.load(SOURCE/"axes.npy").astype(float))[0]
    delta = increments(values[:, :, :, 0])
    results["frozen_energy"] = ratio(((delta @ orth)**2).sum((0,2,3)), (delta**2).sum((0,2,3)))
    with np.load(ROOT/"energy.npz") as e:
        for name in ("projected", "random"):
            results[name] = [ratio(e[name][..., j].sum((0,2)), e["total"].sum((0,2))) for j in range(len(RANKS))]
    return results


def behavior(results, filename="replay.json.gz"):
    data = json.loads(gzip.decompress((ROOT/filename).read_bytes()))
    assert data["jobs_sha256"] == hashlib.sha256((ROOT/"jobs.json").read_bytes()).hexdigest()
    labels = data["conditions"]
    primary = filename == "replay.json.gz"
    if primary:
        assert labels == CONDITIONS
    results["run"] = {k:v for k,v in data.items() if k != "rows"}
    rows = data["rows"]
    assert len(rows) == 64
    original = json.loads((SOURCE/"transfer.json").read_text())
    for row, old in zip(rows, original["rows"], strict=True):
        for key in ("scene", "layout", "direction", "positions", "objects", "background"):
            assert row[key] == old[key]
    margin = np.array([r["margin"] for r in rows])
    dest = np.array([r["correct_destination"] for r in rows])
    origin = np.array([r["correct_origin"] for r in rows])
    attention = np.array([r["attention_tv_from_native_end"] for r in rows])
    logits = np.array([r["logits"] for r in rows])
    old = np.array([r["logits"] for r in original["rows"]])
    assert np.isfinite(logits).all() and np.isfinite(attention).all()
    np.testing.assert_array_equal(logits[:, 2], logits[:, -1])
    results["archive_max_logit_difference"] = float(np.max(abs(logits[:, :3]-old[:, :3])))
    jobs = json.loads((ROOT/"jobs.json").read_text())["jobs"]
    norms = np.array([j["norm"] for j in jobs])
    if primary:
        results["max_relative_norm_mismatch"] = float(abs(norms[:,4:15]/norms[:,15:26]-1).max())
    groups = np.array([r["scene"] for r in rows])
    assert np.all(np.bincount(groups)==4)

    def by_group(vector):
        return np.bincount(groups, weights=vector)/4

    switches = origin[:, 1] & dest[:, 2]
    gain = by_group(margin[:, 2]-margin[:, 1])
    results["switch_count"] = int(switches.sum())
    results["mean_native_gain"] = interval(gain)
    stats = {}
    for i, name in enumerate(labels):
        err = by_group(abs(margin[:, i]-margin[:, 2]))
        tv = by_group(attention[:, i])
        stats[name] = dict(margin=interval(by_group(margin[:, i])),
            recovered_gain=ratio(by_group(margin[:, i]-margin[:, 1]), gain),
            mae=interval(err), tv=interval(tv),
            error_reduction=ratio(by_group(abs(margin[:,1]-margin[:,2]))-err, by_group(abs(margin[:,1]-margin[:,2]))),
            switches=int(dest[switches, i].sum()), extra=int(dest[~switches, i].sum()),
            agreement=int((logits[:, i].argmax(1)==logits[:, 2].argmax(1)).sum()),
            ties=int(((logits[:, i]==logits[:, i].max(1,keepdims=True)).sum(1)>1).sum()))
        print(name, stats[name]["switches"], stats[name]["extra"], stats[name]["agreement"],
              np.round([stats[name][k][0] for k in ("recovered_gain","mae","tv","error_reduction")], 4))
    results["conditions"] = stats
    results["mae_differences"] = {}
    comparisons = [("svd_2","frozen_plane"), ("svd_2","svd_4"), ("svd_4","svd_8"),
                 ("svd_8","svd_32"), ("svd_32","svd_192"), ("svd_192","random_192")] if primary else [
                     ("linear","separable"), ("separable","quadratic"), ("linear","equal_separable"),
                     ("linear","grid"), ("quadratic","grid")]
    for x, y in comparisons:
        diff = abs(margin[:, labels.index(x)]-margin[:,2])-abs(margin[:, labels.index(y)]-margin[:,2])
        results["mae_differences"][x+" minus "+y] = interval(by_group(diff))
    return results


def plot(result):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, (spec, geom, beh) = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
    blue, gold, gray = "#125b73", "#b3461d", "#647687"
    for name, label, color in (("moving_object", "Mover queried", blue),
                               ("stationary_object", "Stationary queried", gray)):
        vals = np.array(result[name]["spectrum"]["singular_values"][:256])
        spec.loglog(np.arange(1, 257), vals, color=color, lw=2, label=label)
    spec.set(xlabel="Component", ylabel="Singular value")
    spec.set_title("A   Native Q increments", loc="left", weight="bold")
    spec.legend(frameon=False)
    for ax in (geom, beh):
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16, 32, 64, 128, 192], ["1","2","4","8","16","32","64","128","192"])
        ax.set_xlabel("Retained rank")
        ax.tick_params(axis="x", labelsize=8)
    def line(ax, values, color, label):
        mean, lo, hi = np.array(values).T
        ax.fill_between(RANKS, lo, hi, color=color, alpha=.14)
        ax.plot(RANKS, mean, "o-", color=color, ms=4, lw=1.8, label=label)
    line(geom, result["projected"], blue, "Q energy retained")
    line(geom, [result["conditions"][f"svd_{k}"]["error_reduction"] for k in RANKS], gold, "Margin error reduction")
    geom.yaxis.set_major_formatter(PercentFormatter(1))
    geom.set_ylim(0, 1.02)
    geom.set_title("B   Held-out recovery", loc="left", weight="bold")
    geom.legend(frameon=False, loc="lower right")
    for prefix, name, color in (("svd","Projected change",blue), ("random","Matched random",gray)):
        line(beh, [result["conditions"][f"{prefix}_{k}"]["mae"] for k in RANKS], color, name)
    beh.axhline(result["conditions"]["frozen_plane"]["mae"][0], color=gold, ls="--", label="Frozen spatial plane")
    beh.set_title("C   Error vs. full native Q", loc="left", weight="bold")
    beh.set_ylabel("Mean absolute error (logits)")
    beh.set_ylim(bottom=0)
    beh.legend(frameon=False, loc="center right", fontsize=9)
    for ax in (spec, geom, beh):
        ax.grid(axis="y", color="#e1e7ef")
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(DEST/"rank.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    results = behavior(analyze_geometry())
    results["coordinate_run"] = behavior({}, "coordinates.json.gz")
    DEST.mkdir(exist_ok=True, parents=True)
    (DEST/"metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False)+"\n")
    plot(results)
