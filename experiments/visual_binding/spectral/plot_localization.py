"""Compare prompt-dependent spatial contrasts and conditional attention."""

import json

import numpy as np

from .localization import CUT, MODELS, OUT, PARTS


def measure(model):
    z = np.load(OUT / f"{model}.npz")
    np.testing.assert_array_equal(z["cutoffs"], CUT)
    p = z["points"].astype(int)
    fields = z["maps"].astype(float)
    n = fields.shape[-1]
    side = int(n**0.5)
    # Divide each patch into equal-area subcells on a common 48 by 48 grid.
    idx = np.repeat(
        np.repeat(np.arange(n).reshape(side, side), 48 // side, 0), 48 // side, 1
    )

    def crop(d):
        y, x = np.mgrid[-d:d, -d:d] + 24
        pos = idx[y + 3 * p[:, :, 1, None, None], x + 3 * p[:, :, 0, None, None]]
        return np.eye(n)[pos].mean((2, 3))

    target = crop(3)
    surround = (4 * crop(6) - target) / 3
    delta = fields - fields.mean(-2, keepdims=True)

    def avg(v, m):
        return np.einsum("ikcpn,ipn->ikcp", v, m)

    score = delta[:, :, :, 0]
    prob = fields[:, :, :, 1]
    contrast = delta[:, :, :, 1]
    metrics = {}
    fixed = z["fixed"].astype(float)
    metrics["fixed_mass"] = (
        100 * avg(fixed - fixed.mean(-2, keepdims=True), target) * n / 64
    )
    metrics["fixed_raw"] = 100 * avg(fixed, target) * n / 64
    for key, v in [("score", score), ("attention", contrast * n), ("raw", prob * n)]:
        metrics[key + "_gap"] = avg(v, target - surround)
        metrics[key + "_target"] = avg(v, target)
        peak = v.argmax(-1)
        inside = np.take_along_axis(target[:, None, None], peak[..., None], axis=-1)[
            ..., 0
        ]
        metrics[key + "_peak"] = inside * n / 64
        obj = np.einsum("ikcpn,ion->ikcpo", v, target)
        metrics[key + "_object"] = (obj.argmax(-1) == np.arange(4)).astype(float)
        metrics[key + "_separation"] = (avg(v, target) - obj.mean(-1)) * 4 / 3
    # Conditional probability in the target window, in percent.
    metrics["mass"] = metrics["raw_target"] * 100 / 64
    metrics["excess_mass"] = metrics["attention_target"] * 100 / 64
    maps = np.zeros((len(CUT), 3, 2, 24, 24))
    for i, row in enumerate(p):
        for j, (x, y) in enumerate(row):
            sub = idx[12 + y * 3 : 36 + y * 3, 12 + x * 3 : 36 + x * 3]
            maps += delta[i, :, :, :, j][:, :, :, sub] / 384
    maps[:, :, 1] *= n
    np.testing.assert_allclose(
        maps[:, :, :, 9:15, 9:15].mean((-1, -2)),
        np.stack(
            [metrics[k + "_target"].mean((0, 3)) for k in ("score", "attention")], -1
        ),
        atol=1e-7,
    )
    layouts = {
        k: v.reshape(24, 4, len(CUT), 3, 4).mean((1, 4)) for k, v in metrics.items()
    }
    boot = np.random.default_rng(20261229).integers(24, size=(5000, 24))

    def summarize(v):
        return {
            "mean": v.mean(0),
            "ci": np.percentile(v[boot].mean(1), [2.5, 97.5], axis=0),
        }

    result = {k: summarize(v) for k, v in layouts.items()}
    gap = layouts["score_gap"]
    target_signal = layouts["score_target"]

    def ratio(x, y):
        return {
            "mean": x.mean(0) / y.mean(0),
            "ci": np.percentile(x[boot].mean(1) / y[boot].mean(1), [2.5, 97.5], axis=0),
        }

    result["falloff"] = ratio(gap, target_signal)
    result["scene_share"] = ratio(gap[:, :, 1], gap[:, :, 2])
    result["score_surround"] = summarize(target_signal - gap)
    result["peak_gain_over_scene"] = summarize(
        layouts["score_peak"][:, :, 2] - layouts["score_peak"][:, :, 1]
    )
    result["max_score_error"] = float(z["max_error"])
    result["max_mass_error"] = float(z["mass_error"])
    for k in [
        "score_gap",
        "score_peak",
        "excess_mass",
        "mass",
        "attention_peak",
        "score_object",
        "raw_peak",
        "score_separation",
    ]:
        v = layouts[k]
        result[k + "_change"] = summarize(v - v[:, 3:4])
        print(model, k, v.mean(0).T.round(3))
    np.savez(OUT / f"{model}-layouts.npz", **layouts, aligned=maps)
    return result, maps


def draw(results):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from matplotlib_backend import apply_theme

    apply_theme()
    ink = "#142f43"
    colors = ["#2466a1", "#ba5424", "#147569"]

    def save(fig, name):
        for ext in ["pdf", "png"]:
            fig.savefig(OUT / f"{name}.{ext}", dpi=310, facecolor="white")
        plt.close(fig)

    for h, name in enumerate(["scores", "attention"]):
        fig = plt.figure(figsize=(15, 10))
        fig.text(
            0.026,
            0.948,
            [
                "Where the score contrast builds up",
                "Where visual attention shifts with the question",
            ][h],
            size=21,
            color=ink,
            weight="bold",
        )
        fig.text(
            0.026,
            0.906,
            "Target prompt minus the four-prompt mean   ·   384 target-aligned crops per model   ·   Dashed box marks the 56 × 56 px target window",
            size=12,
            color=ink,
        )
        for m, model in enumerate(MODELS):
            a = results[model][1][:, :, h]
            lim = abs(a).max()
            y = 0.844 - m * 0.408
            fig.text(0.026, y, model, weight="bold", color=ink, size=14)
            for j, k in enumerate(CUT):
                x = 0.16 + j * 0.086
                fig.text(
                    x + 0.037,
                    y,
                    f"≤ {k}" if k < 128 else "All 128",
                    ha="center",
                    size=12,
                    color=ink,
                )
                for l, part in enumerate(PARTS):
                    bottom = y - 0.125 - 0.119 * l
                    if j == 0:
                        fig.text(
                            0.142,
                            bottom + 0.056,
                            part,
                            va="center",
                            ha="right",
                            color=ink,
                            size=12,
                        )
                    ax = fig.add_axes([x, bottom, 0.074, 0.111])
                    im = ax.imshow(
                        a[j, l],
                        vmin=-lim,
                        vmax=lim,
                        cmap="RdBu_r",
                        interpolation="nearest",
                    )
                    ax.grid(False)
                    ax.set_axis_off()
                    ax.add_patch(
                        Rectangle(
                            (8.5, 8.5),
                            6,
                            6,
                            fill=False,
                            edgecolor="#3d4552",
                            lw=0.7,
                            ls="--",
                        )
                    )
            bar = fig.colorbar(
                im,
                cax=fig.add_axes([0.943, y - 0.339, 0.009, 0.298]),
                ticks=[-lim, 0, lim],
                format="%.2f",
            )
            bar.ax.tick_params(labelsize=9)
        fig.text(
            0.026,
            0.018,
            [
                "Mean logit change across heads. Shared + scene-specific = combined. Each model uses its own linear scale.",
                "Change in density relative to uniform visual attention. Softmax applied separately per head and field. Each model has its own scale.",
            ][h],
            size=11,
            color=ink,
        )
        save(fig, name)
    for tag, title, keys in [
        (
            "localization",
            "Selecting an object and localizing the peak",
            [
                ("score_object", "Best of four objects (%)", 100),
                ("score_peak", "Peak in target window (%)", 100),
                ("score_gap", "Target minus surround (logits)", 1),
            ],
        ),
        (
            "shape",
            "Peak strength and relative falloff",
            [
                ("score_target", "Target response (logits)", 1),
                ("score_surround", "Surround response (logits)", 1),
                ("falloff", "Relative falloff", 1),
            ],
        ),
        (
            "probability",
            "Target attention with and without a fixed prompt baseline",
            [
                ("mass", "Target mass (%)", 1),
                ("excess_mass", "Prompt effect (pp)", 1),
                ("fixed_mass", "Fixed baseline effect (pp)", 1),
            ],
        ),
    ]:
        fig, axs = plt.subplots(2, 3, figsize=(14, 7.9))
        fig.subplots_adjust(
            left=0.09, right=0.975, top=0.798, bottom=0.148, hspace=0.43, wspace=0.24
        )
        fig.text(0.04, 0.93, title, weight="bold", color=ink, size=20)
        for m, model in enumerate(MODELS):
            d = results[model][0]
            for j, (key, label, factor) in enumerate(keys):
                ax = axs[m, j]
                ax.set_title(label, size=12, pad=9, weight="bold")
                if j == 0:
                    ax.set_ylabel(model, size=13, weight="bold", labelpad=11)
                ax.set_xscale("log", base=2)
                ax.set_xticks(CUT, [str(i) for i in CUT])
                ax.tick_params(labelsize=10)
                ax.grid(False)
                ax.grid(axis="y", color="#dae2e6", lw=0.7)
                for l, part in enumerate(PARTS):
                    lo, hi = np.array(d[key]["ci"])[:, :, l] * factor
                    ax.fill_between(CUT, lo, hi, color=colors[l], alpha=0.1, lw=0)
                    ax.plot(
                        CUT,
                        d[key]["mean"][:, l] * factor,
                        color=colors[l],
                        marker="os^"[l],
                        label=part,
                        lw=2,
                        ms=5,
                    )
                if factor == 100:
                    ax.set_ylim(0, 104)
                else:
                    ax.set_ylim(bottom=min(0, ax.get_ylim()[0]))
        fig.legend(
            *axs[0, 0].get_legend_handles_labels(),
            loc="upper right",
            bbox_to_anchor=(0.98, 0.974),
            ncol=3,
            frameon=False,
            fontsize=11,
        )
        fig.text(
            0.04,
            0.072,
            "Within-group Laplace cutoff    ·    96 images × 4 questions    ·    Shading shows 95% layout bootstrap intervals conditional on estimated fields.",
            color=ink,
            size=11,
        )
        fig.text(
            0.04,
            0.032,
            (
                "Scores subtract the four-prompt mean. Peak credit is the fraction of the winning patch inside the target window."
                if tag == "localization"
                else "Relative falloff = 1 − mean surround / mean target. The 112 px square excludes the 56 px target. Ratios are sensitive to weak target responses."
                if tag == "shape"
                else "Conditional visual softmax per head. Prompt effect subtracts the four-prompt mean. Fixed baseline retains full mean logits in all three arms."
            ),
            color=ink,
            size=10,
        )
        save(fig, tag)


if __name__ == "__main__":
    results = {m: measure(m) for m in MODELS}
    (OUT / "summary.json").write_text(
        json.dumps(
            {
                "cutoffs": CUT,
                "components": PARTS,
                "models": {m: r[0] for m, r in results.items()},
            },
            default=lambda x: x.tolist(),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    draw(results)
