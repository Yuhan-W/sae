"""Plot ensemble comparisons from local summary files only."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

OUT = Path("experiments/visual_binding/results/joint-ensemble")
models = {"qwen": "Qwen2-VL", "llava": "LLaVA-1.5"}
ink = "#152d44"
muted = "#516779"
blue = "#215d94"
orange = "#b34d20"
colors = [blue, orange]
cm = LinearSegmentedColormap.from_list(
    "div", ["#194e86", "#73a9d2", "#faf9f6", "#e49571", "#a22e1c"]
)
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "text.color": ink,
        "axes.titlecolor": ink,
        "xtick.color": muted,
        "ytick.color": muted,
        "pdf.fonttype": 42,
    }
)
data = {k: json.loads((OUT / f"{k}.json").read_text()) for k in models}


def save(fig, name):
    for ext in ["png", "pdf"]:
        fig.savefig(OUT / f"{name}.{ext}", dpi=155)
    plt.close(fig)


def maps(target):
    fig = plt.figure(figsize=(12.2, 6.6))
    fig.text(
        0.025,
        0.946,
        "Joint QK modes under a change of key ensemble",
        weight="bold",
        size=17,
    )
    family = "COCO photographs" if target == "photo" else "held-out synthetic images"
    fig.text(
        0.025,
        0.898,
        f"Fixed motion queries   /   First five modes in spectral order   /   Fields evaluated on the same {family}",
        size=10.7,
        color=muted,
    )
    for j, key in enumerate(models):
        x = 0.154 + j * 0.43
        d = data[key]
        z = np.load(OUT / f"{key}.npz")
        fig.text(x, 0.829, models[key], size=13, weight="bold")
        for k in range(5):
            cx = x + 0.081 * k
            fig.text(
                cx + 0.037, 0.785, f"Mode {k + 1}", ha="center", size=10, weight="bold"
            )
            for row, tag in enumerate(["query", "query", target, target]):
                fit = ["synthetic", "photo"][row % 2]
                y = [0.617, 0.422, 0.231, 0.082][row]
                ax = fig.add_axes([cx, y, 0.074, 0.137])
                a = z[fit + "_" + tag][k]
                ax.imshow(
                    a / np.max(abs(a)),
                    vmin=-1,
                    vmax=1,
                    cmap=cm,
                    interpolation="nearest",
                )
                ax.set_axis_off()
                if row < 2:
                    ax.text(
                        0.5,
                        -0.13,
                        f"{100 * d[fit]['energy'][k]:.1f}%",
                        transform=ax.transAxes,
                        ha="center",
                        va="center",
                        size=9.5,
                        color=colors[row],
                        weight="bold",
                    )
    for y, txt in [(0.768, "Motion coefficients"), (0.384, "Mean score field")]:
        fig.text(0.018, y, txt, size=10, weight="bold")
    for r, y in enumerate([0.68, 0.485, 0.293, 0.144]):
        fig.text(
            0.018,
            y,
            ["Synthetic fit", "Photo fit"][r % 2],
            color=colors[r % 2],
            size=11,
            weight="bold",
        )
    fig.text(
        0.018,
        0.025,
        "Blue = negative, red = positive. Each tile uses its own peak magnitude. Percentages show joint energy in the fit ensemble.",
        size=9.6,
        color=muted,
    )
    save(fig, "modes" if target == "photo" else "synthetic-fields")


def heat(ax, a, labels):
    ax.imshow(a, cmap=cm, vmin=-1, vmax=1)
    for (i, j), v in np.ndenumerate(a):
        ax.text(
            j,
            i,
            f"{v:.2f}".replace("-0.00", "0.00"),
            ha="center",
            va="center",
            color="white" if abs(v) > 0.69 else ink,
            size=9,
        )
    ax.set_xticks(range(len(labels)), labels)
    ax.xaxis.tick_top()
    ax.set_yticks(range(5), range(1, 6))
    ax.tick_params(length=0, pad=4)
    for s in ax.spines.values():
        s.set_visible(False)


def summary():
    fig = plt.figure(figsize=(13, 6.6))
    fig.text(
        0.017,
        0.945,
        "Which spatial functions survive the change of ensemble?",
        size=17,
        weight="bold",
    )
    for x, txt in zip(
        [0.155, 0.338, 0.543, 0.819],
        [
            "Synthetic fit",
            "Photo fit",
            "Mode overlap",
            "Alignment with the four motion axes",
        ],
    ):
        fig.text(x, 0.865, txt, ha="center", weight="bold", size=11)
    for j, key in enumerate(models):
        y = 0.49 - j * 0.4
        fig.text(
            0.024,
            y + 0.143,
            models[key],
            size=12,
            rotation=90,
            ha="center",
            va="center",
            weight="bold",
        )
        d = data[key]
        for i, fit in enumerate(["synthetic", "photo"]):
            ax = fig.add_axes([0.093 + i * 0.183, y, 0.124, 0.305])
            heat(ax, np.array(d[fit]["corr"])[:5], [r"$x$", r"$y$", r"$x^2$", r"$y^2$"])
        ax = fig.add_axes([0.465, y, 0.156, 0.305])
        heat(ax, np.array(d["compare_photo"]["cos"])[:5, :5], list("12345"))
        ax = fig.add_axes([0.68, y, 0.29, 0.305])
        for i, fit in enumerate(["synthetic", "photo"]):
            a = d[fit]["test_photo"]
            vals = np.array([a["canonical"][-1], a["top5"][-1], *a["coverage"]])
            loc = np.arange(6) + (i - 0.5) * 0.39
            ax.bar(loc, vals, width=0.36, color=colors[i])
            for x, v in zip(loc, vals):
                ax.text(
                    x,
                    v + 0.02 + i * 0.059,
                    f"{v:.2f}".lstrip("0"),
                    ha="center",
                    size=7.5,
                    color=colors[i],
                )
        ax.axvline(1.5, color="#a9b7c4", lw=0.7)
        ax.set(
            ylim=(0, 1.16),
            yticks=[0, 0.5, 1],
            xticks=np.arange(6),
            xticklabels=["Top 4", "Top 5", r"$x$", r"$y$", r"$x^2$", r"$y^2$"],
        )
        ax.tick_params(length=0)
        ax.set_axisbelow(True)
        ax.grid(axis="y", lw=0.6, color="#dbe4ee")
        for s in ax.spines.values():
            s.set_visible(False)
    fig.text(
        0.02,
        0.039,
        "Left  ·  Held-out coefficient correlations.     Center  ·  Score cosines on photos, synthetic rows × photo columns.",
        size=9,
        color=muted,
    )
    fig.text(
        0.02,
        0.012,
        "Right  ·  Smallest canonical cosine (top 4 or 5), then energy of each axis covered by the first four modes. All evaluated in the photo metric.",
        size=9,
        color=muted,
    )
    fig.text(0.82, 0.039, "Synthetic fit", weight="bold", size=9, color=blue)
    fig.text(0.91, 0.039, "Photo fit", weight="bold", size=9, color=orange)
    save(fig, "alignment")


def stability():
    fig, axs = plt.subplots(2, 2, figsize=(10.3, 6.6))
    fig.subplots_adjust(
        left=0.155, right=0.964, bottom=0.17, top=0.804, wspace=0.24, hspace=0.30
    )
    fig.text(
        0.022, 0.936, "Stability of the leading joint subspaces", weight="bold", size=17
    )
    fig.text(
        0.022,
        0.879,
        "Fixed motion covariance   /   First k modes in eigenvalue order   /   No rotations or mode matching",
        color=muted,
        size=10.5,
    )
    for j, key in enumerate(models):
        a, b = axs[j]
        fig.text(0.024, 0.643 - j * 0.356, models[key], weight="bold", size=11)
        d = data[key]
        for ax in [a, b]:
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#dde5ef")
            ax.set(xticks=range(1, 9), xlim=(0.7, 8.3))
            ax.tick_params(length=0, labelsize=9)
            for spine in ax.spines.values():
                spine.set_visible(False)
        a.set(ylim=(-0.03, 1.07), yticks=[0, 0.25, 0.5, 0.75, 1])
        b.set(ylim=(0.27, 1.01), yticks=[0.3, 0.5, 0.7, 0.9])
        for i, name in enumerate(["synthetic", "photo"]):
            ca = d["compare_" + name]["canonical"]
            a.plot(
                range(1, 9),
                [ca[str(k)][-1] for k in range(1, 9)],
                color=colors[i],
                ls=["-", "--"][i],
                lw=1.7,
                marker=["o", "s"][i],
                mfc="white",
                ms=[7, 4][i],
                label=["Synthetic metric", "Photo metric"][i],
            )
            held = np.mean(
                [
                    d[h][["baseline", "test_photo"][i]]["held"]
                    for h in ["halfA", "halfB"]
                ],
                axis=0,
            )
            b.plot(
                range(1, 9),
                held,
                color=colors[i],
                ls=["-", "--"][i],
                marker=["o", "s"][i],
                mfc="white",
                ms=[7, 4][i],
                label=["Synthetic fit", "Photo fit"][i],
            )
        for k in [4, 5]:
            y = d["compare_photo"]["canonical"][str(k)][-1]
            a.text(
                k + (0.33 if j == 0 and k == 5 else -0.24 if j == 1 and k == 4 else 0),
                y - 0.14,
                f"{y:.3f}",
                ha="center",
                size=9,
                color=orange,
                weight="bold",
            )
        if j == 0:
            a.set_title(
                "Smallest canonical cosine across fits", weight="bold", size=11, pad=10
            )
            b.set_title(
                "Held-out score energy retained on photos",
                weight="bold",
                size=11,
                pad=10,
            )
        else:
            for ax in [a, b]:
                ax.set_xlabel("Number of modes", fontsize=10, labelpad=3)
                ax.legend(
                    loc="upper center",
                    bbox_to_anchor=(0.5, -0.24),
                    ncol=2,
                    frameon=False,
                    fontsize=9,
                )
    save(fig, "stability")


if __name__ == "__main__":
    stability()
    maps("photo")
    maps("syn")
    summary()
