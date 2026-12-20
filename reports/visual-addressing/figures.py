"""Rebuild vector figures from the archived experiments, without model inference."""
import json
from pathlib import Path
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap

HERE = Path(__file__).resolve().parent

DATA = HERE.parents[1] / "experiments/visual_binding/results"
INPUTS = HERE / "figures/inputs.npz"
ink = "#29302D"
blue, rose = "#547495", "#AB656E"
plt.rcParams.update({
    "font.size": 8, "pdf.fonttype": 42, "text.color": ink,
    "font.sans-serif": ["Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
    "axes.titleweight": "bold", "axes.titlecolor": ink, "savefig.dpi": 480,
})


def extract():
    """Refresh the small paper inputs from local caches with --extract."""
    sys.path.insert(0, str(HERE.parents[1]))
    from experiments.visual_binding.duality.dual_write import five
    from experiments.visual_binding.geometry.analyze_address_alignment import P

    row = selected_scene()
    image, prompts, meta = five(row["i"], True)
    assert meta["objects"] == row["objects"] and meta["labels"] == row["labels"]
    assert prompts[0].startswith("What color is the circle?")
    with np.load(DATA / "address-alignment/maps.npz") as maps:
        positions = {key: maps[key + "_natural"].mean(0)
                     for key in ("init0", "init1", "init2", "trained")}
    with np.load(DATA / "smooth-keys/trained.npz") as fields:
        np.savez_compressed(INPUTS, sites=P, scene=row["i"], image=np.asarray(image),
                            smooth=fields["smooth4"][:, :4], **positions)


def panels(n, height):
    fig, axes = plt.subplots(1, n, figsize=(5.45, height))
    fig.subplots_adjust(.01, .02, .99, .84, wspace=.08)
    for ax in axes:
        ax.set_axis_off()
    return fig, axes


def save(fig, name):
    fig.savefig(HERE / f"figures/{name}.pdf", bbox_inches="tight", pad_inches=.025)
    plt.close(fig)


def selected_scene():
    rows = json.loads((DATA / "radial-control/confirm_grid.json").read_text())["rows"]
    assert sum((np.argmax(r["jac"], axis=1) == r["labels"][1:]).sum() for r in rows) == 184
    return next(r for r in rows if np.array_equal(np.argmax(r["jac"], axis=1), r["labels"][1:]))


def example(inputs):
    row = selected_scene()
    assert row["i"] == inputs["scene"]
    image = inputs["image"]
    fig, axes = panels(5, 1.42)
    for i, ax in enumerate(axes):
        ax.imshow(image)
        logits = np.array(row["jac"][i-1] if i else row["base"])
        j = row["labels"].index(logits.argmax())
        assert j == i
        x, y = row["pos"][j]
        ax.add_patch(plt.Circle((224 + 149*x, 224 + 149*y), 64, fill=False, lw=1.3, color=ink))
        label = ("No edit", "−x − y", "+x − y", "−x + y", "+x + y")[i]
        ax.set_title(label, fontsize=8, pad=3)
        ax.text(.5, -.15, row["objects"][j]["color"], transform=ax.transAxes,
                ha="center", weight="bold", fontsize=8)
    save(fig, "control")


def lattice(inputs):
    fig, axes = panels(5, 1.26)
    P = inputs["sites"]
    diff = abs(P[:, None] - P[None, :])
    edges = np.array(np.where(np.triu((diff.sum(2) == 2) & (diff.min(2) == 0), 1))).T
    for ax, key, label in zip(axes, [None, "init0", "init1", "init2", "trained"],
                              ["Physical sites", "Init. 1", "Init. 2", "Init. 3", "Trained"]):
        b = P if key is None else inputs[key]
        b = b / np.sqrt(np.mean(b**2))
        ax.add_collection(LineCollection(b[edges], colors=ink, alpha=.45, linewidths=.45))
        ax.scatter(*b.T, c=np.where(P[:,0] < 0, blue, rose), s=5, linewidths=0)
        lim = abs(b).max()*1.08
        ax.set(xlim=(-lim,lim), ylim=(lim,-lim), aspect="equal")
        ax.set_title(label, fontsize=8, pad=3)
    save(fig, "addresses")


def modes(inputs):
    fig, axes = panels(4, 1.45)
    fields = inputs["smooth"]
    cmap = LinearSegmentedColormap.from_list("signed", [blue, "white", rose])
    for j, ax in enumerate(axes):
        a = fields[:,j].reshape(16,16)
        ax.imshow(a / abs(a).max(), cmap=cmap, vmin=-1, vmax=1, interpolation="nearest")
        ax.set_title(f"Mode {j+1}", fontsize=8, pad=3)
    save(fig, "smooth")


if __name__ == "__main__":
    if "--extract" in sys.argv:
        extract()
    with np.load(INPUTS) as inputs:
        example(inputs)
        lattice(inputs)
        modes(inputs)
