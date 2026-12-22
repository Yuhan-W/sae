"""Plot measured LLaVA trajectories and held-out tests."""

import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .common import OUT, P, decode, load, phi

teal = "#00786c"
blue = "#335eac"
rust = "#bc532d"
ink = "#1f3447"
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "text.color": ink,
        "axes.labelcolor": ink,
        "axes.edgecolor": "#a6b5c3",
        "ytick.color": ink,
        "xtick.color": ink,
        "axes.titleweight": "bold",
    }
)


def save(fig, name):
    fig.savefig(OUT / (name + ".png"), dpi=155, bbox_inches="tight")
    plt.close(fig)


def trajectories():
    fig, axes = plt.subplots(2, 2, figsize=(9, 6), layout="constrained")
    for i, field in enumerate(["q", "obj"]):

        def arr(j):
            a = load(f"A{j:02d}")[field]
            a = (decode(a) if i == 0 else a).reshape(81, -1)
            return a - a.mean(0)

        mean = sum(arr(j).astype(float) for j in range(24)) / 24
        for j in range(2):
            ax = axes[i, j]
            pool = (np.arange(-4, 5)[:, None] == P[:, j]) / 9
            avg = pool @ mean
            w, u = np.linalg.eigh(avg @ avg.T)
            pcs = avg.T @ u[:, -1:-3:-1] / np.sqrt(w[-1:-3:-1])
            scores = avg @ pcs
            pcs *= np.sign(np.diag(scores.T @ pool @ phi[:, [j, j + 2]]))
            for l in range(24):
                z = pool @ arr(l) @ pcs
                ax.plot(*z.T, color="#bbc7d2", alpha=0.48, lw=0.9)
            z = avg @ pcs
            ax.plot(*z.T, color=ink, lw=2)
            pts = ax.scatter(
                *z.T,
                c=np.arange(-4, 5),
                cmap="coolwarm",
                s=55,
                edgecolor="white",
                zorder=3,
            )
            ax.set_title(
                ["Query", "Object key"][i] + " · " + ["horizontal", "vertical"][j],
                loc="left",
            )
            ax.set_xlabel("PC 1")
            ax.set_ylabel("PC 2")
    fig.colorbar(pts, ax=axes, label="Position in original lattice steps", shrink=0.8)
    fig.suptitle(
        "LLaVA-1.5-7B    /    Mean axial trajectories and 24 individual contexts",
        fontsize=14,
    )
    save(fig, "trajectories")


def summary():
    a, b, c = [
        json.loads((OUT / (n + ".json")).read_text())
        for n in ["motion", "switch", "operator"]
    ]
    fig, axes = plt.subplots(2, 3, figsize=(12.8, 6.9), layout="constrained")

    def title(ax, t):
        ax.set_title(t, loc="left", fontsize=12, pad=10)

    ax = axes[0, 0]
    title(ax, "A    Variation explained")
    for j, n in enumerate(["q", "k"]):
        ax.bar(
            np.arange(3) + (j - 0.5) * 0.36,
            a[n]["mean"][-3:],
            0.35,
            color=[teal, blue][j],
            label=["Query", "Object key"][j],
        )
    ax.set_xticks(range(3), ["Linear", "Four terms", "Additive"])
    ax.legend(frameon=True, framealpha=1, loc="lower right", edgecolor="none")
    ax.set_ylim(0, 1)
    ax = axes[0, 1]
    title(ax, "B    Crossed interaction energy")
    v = 100 * np.array(a["crossed"]["energy"])
    ax.imshow(v, cmap="Blues", aspect="auto", vmin=0)
    for i, j in np.ndindex(4, 4):
        ax.text(
            j,
            i,
            f"{v[i, j]:.1f}%",
            va="center",
            ha="center",
            color="white" if v[i, j] > 0.55 * v.max() else ink,
        )
    labels = ["x", "y", "x²", "y²"]
    ax.set_xticks(range(4), labels)
    ax.set_yticks(range(4), labels)
    ax.set_xlabel("Object key")
    ax.set_ylabel("Query")
    ax = axes[0, 2]
    title(ax, "C    Local positive pairing")
    ax.plot(
        range(6),
        [d["positive"] for d in a["local"]["bins"].values()],
        color=blue,
        marker="o",
    )
    ax.set_xticks(range(6), ["0", "≤2", "≤4", "≤6", "≤8", ">8"])
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Anchor distance bin (lattice steps)")
    ax = axes[1, 0]
    title(ax, "D    Referent spectral energy")
    for n, label, color in zip(
        ["raw", "score", "fisher"], ["Raw Q", "Score", "Fisher"], [ink, teal, rust]
    ):
        ax.plot(
            np.arange(1, 129),
            c["spectrum"]["referent"][n],
            label=label,
            color=color,
            lw=2,
        )
    ax.set_xscale("log", base=2)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Within-head rank")
    ax.legend(frameon=False, loc="lower right")
    for j, (panel, names, labels) in enumerate(
        [
            (
                "prediction",
                ["swap", "frozen", "gain", "refit"],
                ["Swap", "Frozen", "Gain", "Refit"],
            ),
            (
                "reconstruction",
                ["where", "where_noun", "where_noun_color", "pc12"],
                ["Position", "+ noun", "+ color", "PCA 12"],
            ),
        ]
    ):
        ax = axes[1, 1 + j]
        title(ax, ["E    Attention prediction", "F    Attention reconstruction"][j])
        v = [b[panel][n]["mean"][2] for n in names]
        ax.bar(range(4), v, color=[teal, blue][j], width=0.65)
        ax.axhline(0, c=ink, lw=0.6)
        ax.set_xticks(range(4), labels)
        ax.set_ylim(min(-0.06, min(v) - 0.1), max(v) + 0.15)
        for i, h in enumerate(v):
            ax.text(i, h + (0.02 if h >= 0 else -0.065), f"{h:.3f}", ha="center")
    fig.suptitle(
        "LLaVA-1.5-7B    /    Moving objects and switching referents", fontsize=16
    )
    save(fig, "summary")


def fields():
    from .common import motion

    mean = (load("moments1")["mean"] + load("moments2")["mean"]) * 0.5
    natural = (mean @ motion().T.reshape(384, 128, 4)).sum(0)
    smooth = np.load(OUT / "modes.npz")["smooth"]
    fig, axes = plt.subplots(2, 4, figsize=(10.4, 5.5), layout="constrained")
    for row, maps in enumerate([smooth, natural]):
        for i, ax in enumerate(axes[row]):
            z = maps[:, i].reshape(24, 24)
            ax.imshow(z, cmap="RdBu_r", vmin=-abs(z).max(), vmax=abs(z).max())
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(
                f"Smooth mode {i + 1}"
                if row == 0
                else "Motion · " + ["x", "y", "x²", "y²"][i],
                loc="left",
            )
    fig.suptitle(
        "Mean visual scores on held-out scenes    /    Each panel scaled to its own peak",
        fontsize=13,
    )
    save(fig, "fields")


if __name__ == "__main__":
    trajectories()
    summary()
    fields()
