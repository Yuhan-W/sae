"""Render diagnostic plates for the matched initialization analysis."""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap

out = Path("experiments/visual_binding/results/init-kernels")
ink, gray, teal, orange = "#142e44", "#435e70", "#08766f", "#aa4719"
cmap = LinearSegmentedColormap.from_list(
    "scores", ["#164d87", "#91bad5", "#fcfcfa", "#f5b67a", "#ad3826"], 1025
)
cmap.set_bad("#bdcad5")
plt.rcParams.update(
    {"font.family": "DejaVu Sans", "text.color": ink, "pdf.fonttype": 42}
)
runs = ["init0", "init1", "init2", "trained"]
rows = [
    json.loads((out / f"{m}-{s}.json").read_text())
    for m in ("qwen", "llava")
    for s in runs
]
labels = ["x", "y", "x²", "y²"]


def array(a):
    return np.asarray(a)


def metrics(r, kind):
    e = r[kind]
    return [e["top4"], e["frozen4"], e["axial4"], e["x_axis"], e["y_axis"], e["mixed"]]


with (out / "summary.csv").open("w") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(
        [
            "model",
            "run",
            "seed",
            "receiver",
            "top4",
            "frozen4",
            "axial4",
            "horizontal",
            "vertical",
            "interaction",
            "effective_rank",
            "axis_ratio",
            "x",
            "y",
            "x2",
            "y2",
            "xy",
            "higher_additive",
            "higher_mixed",
            "matched_diag",
            "matched_head_rms",
            "signed_mean_rms",
            "axis_corr_x",
            "axis_corr_y",
            "key_axial4",
            "query_axial4",
        ]
    )
    for r in rows:
        for kind in ("object", "grid"):
            if kind in r:
                e = r[kind]
                extra = (
                    [r["diagonal"], r["head_rms"], r["mean_rms"], *r["axis_corr"]]
                    if kind == "object"
                    else [""] * 5
                )
                extra.extend(
                    [
                        r["key"]["axial4"] if kind == "object" else "",
                        r["query"]["axial4"],
                    ]
                )
                w.writerow(
                    [
                        r["model"],
                        r["run"],
                        r["seed"],
                        kind,
                        *metrics(r, kind),
                        e["effective_rank"],
                        e["balance"],
                        *e["parts"],
                        *extra,
                    ]
                )


def plate(title, subtitle):
    f = plt.figure(figsize=(9, 7.45))
    f.text(0.035, 0.944, title, fontsize=16, weight="bold")
    f.text(0.035, 0.901, subtitle, color=gray, fontsize=9.6)
    return f


def save(f, tag, foot):
    f.text(0.035, 0.028, foot, color=gray, fontsize=8.6)
    pdf.savefig(f, dpi=380)
    f.savefig(out / (tag + ".png"), dpi=480)
    plt.close(f)


def heat(f, x, y, width, values, lim=None):
    ax = f.add_axes([x - width / 2, y - width * 9 / 7.45 / 2, width, width * 9 / 7.45])
    bound = lim or np.nanmax(abs(values))
    ax.imshow(values, cmap=cmap, vmin=-bound, vmax=bound, interpolation="nearest")
    ax.axis("off")
    return ax


def label(f, x, y, t, n=9, c=ink, bold=False):
    f.text(
        x,
        y,
        t,
        ha="center",
        va="center",
        fontsize=n,
        color=c,
        weight="bold" if bold else "normal",
    )


def name(r):
    return "Trained" if not r["seed"] else f"Seed {r['seed'] % 10}"


def modes(kind):
    isgrid = kind == "grid"
    f = plate(
        "Qwen2-VL   /   Full patch grid"
        if isgrid
        else "Position modes of the object response",
        "Modes are fitted without coordinates. Percentages under each mode give its share of held-out score energy.",
    )
    for j, t in enumerate(
        [
            "Mode 1",
            "Mode 2",
            "Mode 3",
            "Mode 4",
            "Best 4",
            "Frozen 4",
            "Axial 4",
            "Mixed",
        ]
    ):
        label(f, 0.242 + 0.097 * j, 0.849, t, 9, gray, True)
    for i, r in enumerate(rows[:4] if isgrid else rows):
        y = 0.773 - 0.091 * i - (0.014 if i >= 4 else 0)
        e = r[kind]
        label(f, 0.08, y + 0.01, r["model"], 9, ink, True)
        label(
            f,
            0.08,
            y - 0.018,
            name(r),
            9,
            teal if not r["seed"] else gray,
            not r["seed"],
        )
        for j in range(4):
            x = 0.242 + 0.097 * j
            heat(f, x, y + 0.01, 0.052, array(e["modes"][j]).reshape(9, 9))
            label(f, x, y - 0.033, f"{e['eig'][j]:.1%}", 7.6)
        for j, v in enumerate([e["top4"], e["frozen4"], e["axial4"], e["mixed"]]):
            label(
                f,
                0.63 + 0.097 * j,
                y,
                f"{v:.1%}",
                10,
                teal if not r["seed"] else ink,
                not r["seed"],
            )
    if isgrid:
        label(
            f,
            0.5,
            0.408,
            "Averaged raw patch responses   /   three target positions along the middle row",
            10,
            gray,
            True,
        )
        for i, r in enumerate(rows[:4]):
            x = 0.155 + 0.23 * i
            s = array(r["field"]).reshape(81, 16, 16)
            label(f, x, 0.364, name(r), 10)
            lim = abs(s).max()
            for j, index in enumerate([36, 40, 44]):
                heat(f, x + 0.071 * (j - 1), 0.285, 0.067, s[index], lim)
            label(f, x, 0.21, f"±{lim:.2g}", 9)
        label(
            f,
            0.5,
            0.139,
            "Each triplet shares a symmetric scale. Position modes above use full field second moments.",
            9,
            gray,
        )
    save(
        f,
        kind + "-modes",
        "Frozen 4 transfers four donor modes. Axial 4 uses x, y, x², y². Mixed includes all target interactions. Mode signs are arbitrary.",
    )


def compare():
    f = plate(
        "Position information and functional alignment",
        "Axial coverage on the moving object   /   share of energy captured by x, y, x² and y² on the 9 × 9 grid",
    )
    for j, t in enumerate(["Key only", "Query only", "QK response", "Matched pairs"]):
        label(f, 0.311 + j * 0.174, 0.837, t, 10, gray, True)
    for i, r in enumerate(rows):
        y = 0.765 - 0.075 * i - (0.046 if i >= 4 else 0)
        k = r["key"]["axial4"]
        values = [k, r["query"]["axial4"], r["object"]["axial4"], r["diagonal"]]
        label(f, 0.095, y + 0.012, r["model"], 9, ink, True)
        label(f, 0.095, y - 0.012, name(r), 9, gray)
        for j, v in enumerate(values):
            x = 0.311 + j * 0.174
            color = teal if not r["seed"] else "#4b6d92"
            for w, c in [(1, "#e8eff2"), (v, color)]:
                f.add_artist(
                    plt.Rectangle(
                        (x - 0.067, y - 0.021),
                        0.134 * w,
                        0.011,
                        color=c,
                        transform=f.transFigure,
                        lw=0,
                    )
                )
            label(f, x, y + 0.01, f"{v:.1%}", 10, color, True)
    f.text(
        0.035,
        0.105,
        "QK response crosses 16 query trajectories with 16 receiver trajectories, retaining individual heads.",
        fontsize=9,
        color=gray,
    )
    save(
        f,
        "overview",
        "Matched pairs measures the four diagonal terms on the same assignment, with both target and object positions varying.",
    )


def coupling():
    f = plate(
        "Which coordinates pair across queries and keys?",
        "Rows are object functions and columns are target functions. Each map shows a signed mean over 16 trajectories and all heads.",
    )
    for i, r in enumerate(rows):
        j = i % 4
        x = 0.173 + 0.222 * j
        y = 0.678 - 0.379 * (i // 4)
        a = array(r["signed"])
        label(f, x, y + 0.154, r["model"] + "  ·  " + name(r), 9, ink, True)
        heat(f, x, y, 0.165, a)
        for k, l in enumerate(labels):
            label(f, x - 0.098, y + (0.75 - k * 0.5) * 0.0997, l, 9)
            label(f, x + (k - 1.5) * 0.04125, y + 0.116, l, 9)
        label(f, x, y - 0.123, f"Scale  ±{abs(a).max():.2g}", 8, gray)
        label(f, x, y - 0.15, f"Diagonal energy  {r['diagonal']:.1%}", 9, teal, True)
    save(
        f,
        "coupling",
        "Blue is negative, orange positive. Diagonal energy is computed before averaging heads and scenes, relative to the full kernel.",
    )


def mosaic(s, n):
    m = int(np.sqrt(s.shape[1]))
    a = s.reshape(n, n, m, m)
    z = np.pad(a, ((0, 0), (0, 0), (0, 1), (0, 1)), constant_values=np.nan)
    return z.transpose(0, 2, 1, 3).reshape(n * (m + 1), -1)[:-1, :-1]


def maps(data, key, tag):
    grid = key == "field"
    title = {
        "field": "Mean patch field",
        "donor": "Donor queries × receiver objects",
        "within": "Within-trajectory object scores",
    }[key]
    f = plate(
        data[0]["model"] + "   /   " + title,
        "Top row fixes the target in each tile. Bottom row fixes the receiver. Both views show the same centered scores.",
    )
    for i, r in enumerate(data):
        x = 0.144 + 0.237 * i
        s = array(r[key])
        lim = np.quantile(abs(s), 0.995)
        label(f, x, 0.835, name(r), 11, teal if i == 3 else ink, True)
        heat(f, x, 0.671, 0.224, mosaic(s, 9), lim)
        heat(f, x, 0.351, 0.224, mosaic(s.T, 16 if grid else 9), lim)
        label(f, x, 0.178, f"Scale  ±{lim:.2g}", 9, gray)
        label(f, x, 0.133, f"RMS  {np.sqrt(np.mean(s * s)):.2g}", 10, ink, True)
    save(
        f,
        tag,
        "Signed head mean. Each column clips at its own 99.5th percentile. Blue is negative, orange positive. Compare RMS for strength.",
    )


with PdfPages(out / "initialization.pdf") as pdf:
    compare()
    modes("object")
    coupling()
    for key in ["within", "donor"]:
        for data, tag in [(rows[:4], "qwen"), (rows[4:], "llava")]:
            maps(data, key, tag + "-" + key)
    modes("grid")
    maps(rows[:4], "field", "qwen-field")
