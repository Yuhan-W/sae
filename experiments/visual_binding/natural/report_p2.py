"""Paired effects, sensitivity checks and prediction decomposition."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

out = Path("experiments/visual_binding/results/natural-p2")
rows = list(json.loads((out / "panels.json").read_text())["rows"].values())
labels = np.array(["|".join(r["names"]) for r in rows])
cats = np.unique(labels)
n = len(cats)
weights = np.random.default_rng(20261231).multinomial(n, np.ones(n) / n, size=5000) @ (
    cats[:, None] == labels
)
w = weights / weights.sum(1, keepdims=True)


def estimate(a):
    return {"mean": a.mean(0), "ci": np.percentile(w @ a, [2.5, 97.5], axis=0)}


def read(model):
    trials = json.loads((out / f"{model}-trials.json").read_text())
    attr = json.loads((out / f"{model}-attribution.json").read_text())
    vals = np.array([r["values"] for r in attr["rows"]])
    oracle = np.array([r["oracle"] for r in attr["rows"]])
    assert np.all(oracle >= vals[:, 3, 0] - 1e-5)
    x = np.array([r["results"]["four"]["explained"] for r in trials["rows"]])
    y = np.array([r["results"]["same_nouns"]["explained"] for r in trials["rows"]])
    np.testing.assert_allclose(x[:, 1:3], vals[:, 3], atol=3e-5)
    axes = np.array([r["axis"] for r in rows])
    assert np.all(labels[::2] == labels[1::2]) and len({r["id"] for r in rows}) == len(
        rows
    )
    for i in range(0, len(rows), 2):
        a, b = [np.diff(np.array(r["points"]), axis=0)[0] for r in rows[i : i + 2]]
        assert (
            a @ b / np.linalg.norm(a) / np.linalg.norm(b) <= -0.6
            and axes[i] == axes[i + 1]
        )
    result = {
        tag: estimate(a)
        for tag, a in {
            "true": x,
            "other": y,
            "contrast": x - y,
            "shared": vals[:, 1],
            "varying": vals[:, 2],
            "interaction": vals[:, 3] - vals[:, 1] - vals[:, 2],
            "oracle": oracle,
            "calibration_gap": oracle - x[:, 1],
            "outside": 1 - oracle,
        }.items()
    }
    for j in range(2):
        mask = axes == j
        result["xy"[j]] = {
            "n": sum(mask),
            "true": x[mask].mean(0),
            "other": y[mask].mean(0),
            "wins": ((x - y)[mask].reshape(-1, 2, 4).mean(1) > 0).sum(0),
        }
    pilot = json.loads((out.parent / "natural-pilot/panels.json").read_text())["rows"]
    old = {tuple(r["names"]) for r in pilot.values()}
    new = np.array([tuple(r["names"]) not in old for r in rows])
    result["new_combinations"] = {
        "n": int(new.sum()),
        "frozen": x[new].mean(0),
        "other": y[new].mean(0),
        "wins": ((x - y)[new].reshape(-1, 2, 4).mean(1) > 0).sum(0),
    }
    result["pair_values"] = np.stack([v.reshape(-1, 2, 4).mean(1) for v in (x, y)])
    result["shared_fraction"] = attr["shared_fraction"]
    return result


if __name__ == "__main__":
    data = {key: read(key) for key in ("qwen", "llava")}
    (out / "effects.json").write_text(
        json.dumps(data, default=lambda a: a.tolist(), indent=2, allow_nan=False) + "\n"
    )
    with (out / "pairs.csv").open("w", newline="") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(
            [
                "pair",
                "category_a",
                "category_b",
                "axis",
                "image_1",
                "image_2",
                *[
                    f"{model}_{metric}"
                    for model in data
                    for metric in ("actual", "borrowed", "difference")
                ],
            ]
        )
        for j, row in enumerate(rows[::2]):
            values = []
            for model, r in data.items():
                actual, other = r["pair_values"][:, j, 2]
                values.extend([actual, other, actual - other])
            writer.writerow(
                [
                    j,
                    *row["names"],
                    "xy"[row["axis"]],
                    row["id"],
                    rows[2 * j + 1]["id"],
                    *values,
                ]
            )
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
        }
    )
    fig, axs = plt.subplots(2, 3, figsize=(13, 6.2), layout="constrained")
    colors = ["#215f99", "#de813f", "#879ca9"]
    for i, (key, r) in enumerate(data.items()):
        a, b, c = axs[i]
        pair = r["pair_values"][:, :, 2] * 100
        for j, lbl in enumerate(["Horizontal", "Vertical"]):
            u, v = pair[:, np.array([row["axis"] for row in rows[::2]]) == j]
            a.scatter(v, u, label=lbl, color=colors[j], s=23, alpha=0.84)
        lo, hi = pair.min() - 3, pair.max() + 3
        a.plot([lo, hi], [lo, hi], "--", lw=1, color="#7f8991")
        a.set(xlabel="Borrowed displacement (%)", ylabel="Actual displacement (%)")
        a.legend(fontsize=8, frameon=False)
        a.set_title(
            ["Qwen2-VL", "LLaVA-1.5"][i] + "  ·  paired attention", weight="bold"
        )
        for k, name in enumerate(["shared", "varying", "interaction", "true"]):
            idx = 2 if k == 3 else 1
            h = r[name]["mean"][idx] * 100
            b.bar(k, h, color=(colors + ["#20384b"])[k], width=0.68)
            low, high = r[name]["ci"][:, idx] * 100
            b.plot([k, k], [low, high], color="#1a2938", lw=1)
            b.text(
                k,
                high + 0.4,
                f"{h:.2f}" if abs(h) < 0.1 else f"{h:.1f}",
                ha="center",
                fontsize=9,
            )
        b.margins(y=0.19)
        b.set(
            xticks=range(4),
            xticklabels=["Shared", "Varying", "Interaction", "Total"],
            ylabel="Percentage points",
        )
        b.tick_params(axis="x", labelsize=8)
        b.set_title("Conditional attention explained", weight="bold")
        values = [
            r["true"]["mean"][1],
            r["calibration_gap"]["mean"],
            r["outside"]["mean"],
        ]
        for k, h in enumerate(values):
            c.bar(k, h * 100, color=colors[k], width=0.66)
            c.text(k, h * 100 + 1, f"{h * 100:.1f}", ha="center")
        c.set(
            xticks=range(3),
            xticklabels=["Frozen", "Coefficient\ngap", "Outside\nspan"],
            ylim=(0, 65),
            ylabel="Score energy (%)",
        )
        c.set_title("Four-direction score reconstruction", weight="bold")
    for ext in ["png", "pdf"]:
        fig.savefig(out / f"confirmation.{ext}", dpi=160)

    # Keep identical pair order for the two checkpoints.
    fig, axs = plt.subplots(1, 2, figsize=(10, 9), layout="constrained", sharey=True)
    ids = np.arange(len(rows) // 2)
    for i, (model, r) in enumerate(data.items()):
        ax = axs[i]
        true, borrowed = r["pair_values"][:, :, 2] * 100
        ax.axvline(0, color="#697b8a", lw=0.8)
        ax.axhspan(-0.5, 24.5, color="#f1f6fa", zorder=-3)
        ax.hlines(ids, true, borrowed, color="#98a9b2", lw=1.2)
        for v, label, col in [
            (borrowed, "Borrowed", colors[1]),
            (true, "Actual", colors[0]),
        ]:
            ax.scatter(v, ids, s=17, c=col, label=label, zorder=3)
        ax.set_yticks(
            ids,
            [
                f"{j:02}  {'V' if rows[2 * j]['axis'] else 'H'}   {' / '.join(rows[2 * j]['names'])}"
                for j in ids
            ],
            fontsize=8,
        )
        ax.tick_params(length=0)
        ax.set_ylim(len(ids) - 0.5, -0.5)
        ax.set_xlabel("Conditional attention explained (%)")
        ax.set_title(["Qwen2-VL", "LLaVA-1.5"][i], weight="bold")
        ax.legend(
            loc="upper center", bbox_to_anchor=(0.5, -0.055), ncol=2, frameon=False
        )
    fig.suptitle(
        "Same nouns, reversed displacement   /   50 disjoint image pairs",
        weight="bold",
        fontsize=14,
    )
    for ext in ["png", "pdf"]:
        fig.savefig(out / f"pairs.{ext}", dpi=150)
