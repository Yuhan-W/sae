"""Paired scene analysis and an additive decomposition of the frozen Q readout."""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path("output/binding_circuit")
DEST = Path(__file__).parents[1] / "results/2026-12-14-spatial-id-bridge"


def summarize(data, raw):
    rows = data["rows"]
    steps = np.array([r["slots"][1:] for r in rows])
    assert steps.shape == (24, 3, 2)
    colors = np.array([[data["candidates"].index(o["color"]) for o in r["objects"]] for r in rows])
    targets = colors[:, 1:]
    groups = np.random.default_rng(data["seed"]).integers(len(rows), size=(10000, len(rows)))

    def paired(values):
        means = values.mean(axis=1)
        return [float(means.mean()), *np.quantile(means[groups].mean(1), [.025, .975]).tolist()]

    table, margins = {}, {}
    for name in rows[0]["conditions"]:
        logits = np.array([r["conditions"][name]["logits"] for r in rows])
        attn = np.array([r["conditions"][name]["attention"] for r in rows]).mean(2)
        assert np.isfinite(logits).all() and np.isfinite(attn).all()
        hits = logits.argmax(-1) == targets
        margins[name] = (np.take_along_axis(logits, targets[..., None], -1) -
                         np.take_along_axis(logits, colors[:, None, :1], -1))[..., 0]
        table[name] = dict(hits=hits.sum(0).tolist(), margin=margins[name].mean(0).tolist(),
                           overall_margin=paired(margins[name]),
                           target_attention=np.diagonal(attn[:, :, 1:], axis1=1, axis2=2).mean(0).tolist())
    pairs = [("id", "baseline"), ("id", "random_write"), ("id", "reverse"),
             ("id", "remove"), ("remove_matched", "remove"), ("remove_random", "remove"),
             ("restore", "block"), ("restore", "restore_matched"), ("id", "block"), ("id", "restore")]
    differences = {f"{a} minus {b}": paired(margins[a]-margins[b]) for a, b in pairs}
    # Each head contributes additively to the two stacked least-squares coefficients.
    # This attribution is geometric, not an intervention on that head.
    axes = raw["axes"].astype(float).reshape(*data["shape"], 2)[1:]
    delta = raw["changes"][:, :, 1:].astype(float)
    inverse = np.linalg.pinv(axes.reshape(-1, 2)).T.reshape(axes.shape)
    parts = np.einsum("gnlhd,lhdc->gnlhc", delta, inverse)
    coordinates = parts.sum((2, 3))
    np.testing.assert_allclose(coordinates, [r["coordinates"] for r in rows], atol=1e-6)
    proj = np.einsum("gnc,lhdc->gnlhd", coordinates, axes)
    energy = np.sum(proj**2)/np.sum(delta**2)
    aligned = (coordinates*steps > 0) | (steps == 0)
    gain = (parts * steps[:, :, None, None]).sum(-1)/(steps**2).sum(-1)[:, :, None, None]
    layer_coords = np.stack([delta[:, :, j].reshape(24, 3, -1) @ np.linalg.pinv(a.reshape(-1, 2)).T
                             for j, a in enumerate(axes)], axis=2)
    per_layer = (layer_coords*steps[:, :, None]).sum(-1)/(steps**2).sum(-1)[:, :, None]
    restored = (margins["restore"] - margins["block"]).mean(1)
    blocked = (margins["id"] - margins["block"]).mean(1)
    ratio = restored[groups].mean(1) / blocked[groups].mean(1)
    return dict(restoration_fraction=[float(restored.mean()/blocked.mean()), *np.quantile(ratio, [.025, .975])],
                metadata={k: v for k, v in data.items() if k not in ("rows", "validation", "manifest")},
                conditions=table, paired_margin=differences, correct_signs=aligned.all(-1).sum(0).tolist(),
                plane_energy=float(energy), aligned_gain=paired(gain.sum((2, 3))),
                layer_gain={l: paired(per_layer[:, :, j]) for j, l in enumerate(data["layers"][1:])},
                head_contributions=gain.mean((0, 1)).tolist(),
                scenes=[dict(scene=r["scene"], steps=r["slots"][1:], coordinates=r["coordinates"],
                             margins={k: v[i].tolist() for k, v in margins.items()}) for i, r in enumerate(rows)])


def plot(result):
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.3), layout="constrained",
                                      gridspec_kw={"width_ratios": [1, 1.25]})
    blue, orange, gray = "#135e73", "#b64823", "#697988"
    x = np.arange(17, 28)
    mean, lo, hi = np.array(list(result["layer_gain"].values())).T
    left.fill_between(x, lo, hi, color=blue, alpha=.16)
    left.plot(x, mean, "o-", color=blue, ms=5)
    left.set(xticks=x, xlabel="Decoder layer", ylabel="Aligned gain (grid steps per step)", ylim=(0, .7))
    left.set_title("A   Query response to the L15 write", loc="left", weight="bold", pad=16)
    names = ["id", "remove", "remove_matched", "block", "restore", "restore_matched"]
    labels = ["ID write", "Remove plane", "Remove control", "Block visual Q", "Restore plane", "Restore control"]
    y = np.array([6, 5, 4, 2.5, 1.5, .5])
    for i, name in enumerate(names):
        value, low, high = result["conditions"][name]["overall_margin"]
        right.plot([low, high], [y[i]]*2, lw=2, color=gray)
        right.scatter(value, y[i], color=[blue, orange, gray, blue, orange, gray][i], s=55, zorder=3)
    right.set(yticks=y, yticklabels=labels, xlabel="Target minus center logit margin", xlim=(-8, 0), ylim=(0, 6.5))
    right.set_title("B   Removing and restoring the plane", loc="left", weight="bold", pad=16)
    for ax, axis in [(left, "y"), (right, "x")]:
        ax.set_axisbelow(True)
        ax.grid(axis=axis, color="#e2e7ea")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0, pad=6)
    fig.savefig(DEST/"bridge.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    paths = [ROOT/f"spatial-id-bridge.{ext}" for ext in ("json.gz", "npz")]
    with gzip.open(paths[0], "rt") as stream, np.load(paths[1]) as raw:
        result = summarize(json.load(stream), raw)
    result["sha256"] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    DEST.mkdir(exist_ok=True, parents=True)
    (DEST/"metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    plot(result)
    for name, values in result["conditions"].items():
        print(name, values["hits"], np.round(values["overall_margin"], 3),
              np.round(values["target_attention"], 3))
    for name, values in result["paired_margin"].items():
        print(name, np.round(values, 3))
    print(result["correct_signs"], result["plane_energy"], result["aligned_gain"])
    print(result["layer_gain"])
