"""Matched spectral transfers and spatial localization of the Q cross term."""

from experiments.visual_binding.spectral.spectral_filter import (
    CACHE,
    OUT,
    SEED,
    decode,
    FIT,
    TEST,
    IDS,
    f,
    np,
    json,
    app,
)
from experiments.visual_binding.geometry.matched_qk import phi

xy = np.indices((16, 16))[::-1].reshape(2, -1).T - 7.5
design = np.column_stack([xy, xy**2])
T = np.linalg.qr(design - design.mean(0))[0]


def moments():
    z = np.load(CACHE / "spectrum-trained.npz")
    g = z["gram"].astype(float)
    v = np.linalg.eigh(g)[1][:, :, ::-1].copy()
    return z["mean"].astype(float), g, v


@app.function(**{**f.opts, "gpu": "H100"})
def modes(ids, V, T):
    import torch

    V, T = [torch.tensor(a, device="cuda") for a in (V, T)]
    power = 0
    for j, i in enumerate(ids):
        x = (
            torch.load(
                f"/runs/functional-geometry/trained-{i}.pt",
                weights_only=True,
                map_location="cuda",
            )["k"].double()
            / 128**0.5
        )
        x -= x.mean(-2, keepdim=True)
        power += ((T.T @ x @ V) ** 2).mean(0) / len(ids)
        if not j:
            example = x[0].cpu().numpy()
        print(i, flush=True)
    return power.cpu().numpy(), example


@app.local_entrypoint()
def collect_modes():
    power, example = modes.remote([IDS[j] for j in TEST], moments()[2], T)
    np.savez(CACHE / "physical-modes.npz", power=power, example=example)


bands = [slice(0, 4), slice(4, 12), slice(12, None)]


def analyze():
    from experiments.visual_binding.duality.native_duality import basis, rc
    from experiments.visual_binding.spectral.orthogonal_gain import project

    mean, g, V = moments()
    sw = np.load(CACHE / "switch.npz")
    p = sw["points"][:96].astype(int)
    x = phi[(p + 4) @ [1, 9]]
    x -= x.mean(1, keepdims=True)
    q = decode(sw["q"][:96]).reshape(96, 4, -1)
    q -= q.mean(1, keepdims=True)

    def fit(sel):
        return np.linalg.pinv(x[sel].reshape(-1, 4)) @ q[sel].reshape(-1, 43008)

    mov = (
        phi.T
        @ decode(np.load(CACHE / "paired-trained.npz")["q"][FIT])
        .mean(0)
        .reshape(81, -1)
        / 81
    )
    dual = rc.rot(basis()[0].reshape(3, 48, 7, 128)).reshape(3, -1)
    b = np.vstack([mov, fit(slice(None)), dual]).reshape(-1, 48, 7, 128)
    coeff = b @ V
    lam = (V * (g @ V)).sum(1)
    energy = (coeff**2 * lam[:, None, :]).sum((1, 2))
    fields = np.stack(
        [
            np.einsum(
                "gnr,aghr->an", (mean @ V)[:, :, sl], coeff[:, :, :, sl], optimize=True
            )
            / 336
            for sl in bands
        ],
        1,
    )
    np.testing.assert_allclose(
        fields.sum(1), np.einsum("gnd,aghd->an", mean, b) / 336, atol=1e-10
    )
    result = dict(
        score_bands=np.stack([energy[:, sl].sum(1) / energy.sum(1) for sl in bands], 1),
        raw_bands=np.stack(
            [
                (coeff[:, :, :, sl] ** 2).sum((1, 2, 3)) / (b * b).sum((1, 2, 3))
                for sl in bands
            ],
            1,
        ),
    )
    ks = sw["k"][:96]
    masks = sw["masks"][:96]
    assert masks.sum(1).max() == 1
    halo = []
    rows = []
    maps = []
    terms = []
    a, c = np.where(~np.eye(4, dtype=bool))
    for j in range(24):
        r = fit(np.arange(96) // 4 != j)
        for i in range(j * 4, j * 4 + 4):
            k = decode(ks[i]) / 128**0.5
            k -= k.mean(1, keepdims=True)
            u = project(q[i], r)
            s = np.einsum(
                "aghd,gnd->aghn",
                np.vstack([u, q[i] - u]).reshape(8, 48, 7, 128),
                k,
                optimize=True,
            ).reshape(8, 336, 256)
            h, e = np.split(
                (s.reshape(2, 4, 336, 256)[:, c] - s.reshape(2, 4, 336, 256)[:, a]), 2
            )
            h, e = h[0], e[0]
            z = np.stack([h * h, e * e, 2 * h * e, (h + e) ** 2]).sum(2)
            region = np.stack(
                [
                    masks[i, c],
                    masks[i, a],
                    masks[i].any(0) & ~(masks[i, c] | masks[i, a]),
                    np.broadcast_to(~masks[i].any(0), (12, 256)),
                ]
            )
            dist = np.max(abs(xy[None] - p[i, :, None]), axis=-1)
            near = np.minimum(dist[a], dist[c])
            buckets = np.stack(
                [
                    region[3] & (near == 1.5),
                    region[3] & (near == 2.5),
                    region[3] & (near > 2.5),
                ]
            )
            np.testing.assert_array_equal(buckets.sum(0), region[3])
            halo.append(np.stack([buckets.sum((1, 2)), (buckets * z[2]).sum((1, 2))]))
            rows.append(np.einsum("apn,bpn->ab", z, region))
            terms.append(np.stack([h * h, e * e, 2 * h * e, (h + e) ** 2]).sum((1, 3)))
            # The center is at the boundary of four patches.
            maps.append(
                np.stack(
                    [
                        np.stack(
                            [
                                h[t].mean(0),
                                e[t].mean(0),
                                (h[t] + e[t]).mean(0),
                                z[2, t] / 336,
                            ]
                        ).reshape(4, 16, 16)[:, 4 + y : 12 + y, 4 + x0 : 12 + x0]
                        for t, (x0, y) in enumerate(p[i, c])
                    ]
                ).mean(0)
            )
    rows = np.array(rows)

    def ratio(z):
        return z / z[3].sum()

    out = ratio(rows.sum(0))
    result["background_count_cross"] = np.sum(halo, 0) / np.array(
        [[96 * 12], [rows[:, 3].sum()]]
    )
    boot = np.random.default_rng(SEED).integers(24, size=(3000, 24))
    clusters = rows.reshape(24, 4, 4, 4).sum(1)
    result.update(
        regions=out,
        ci=np.percentile(
            [ratio(a) for a in clusters[boot].sum(1)], [2.5, 97.5], axis=0
        ),
        per_layout=clusters,
    )
    np.testing.assert_allclose(out[:3].sum(0), out[3])
    np.testing.assert_allclose(
        out[2].sum(), json.load(open(OUT / "orthogonal.json"))["ref"]["values"][4][1]
    )
    heads = np.sum(terms, 0)
    result.update(
        heads=heads,
        positive_heads=int((heads[2] > 0).sum()),
        no27=heads[2, :-28].sum() / heads[3, :-28].sum(),
    )
    z = np.load(CACHE / "physical-modes.npz")
    sample = z["example"] @ V
    shared = mean @ V
    for label, energy0 in [
        ("full", lam),
        ("shared", (shared**2).sum(1)),
        ("varying", lam - (shared**2).sum(1)),
    ]:
        power = z["power"] if label == "full" else (T.T @ shared) ** 2
        if label == "varying":
            power = z["power"] - power
        result[label] = [
            [
                energy0[:, sl].sum() / energy0.sum(),
                power[:, :2, sl].sum() / energy0[:, sl].sum(),
                power[:, :, sl].sum() / energy0[:, sl].sum(),
            ]
            for sl in bands
        ]
    np.savez_compressed(
        OUT / "maps.npz",
        fields=fields,
        aligned=np.mean(maps, 0),
        shared=shared,
        sample=sample,
        coeff=coeff,
        eigenvalues=lam,
    )
    (OUT / "maps.json").write_text(
        json.dumps(result, indent=2, default=lambda v: v.tolist())
    )
    for k in [
        "full",
        "shared",
        "varying",
        "score_bands",
        "regions",
        "positive_heads",
        "no27",
    ]:
        print(k, np.round(result[k], 4))


if __name__ == "__main__":
    analyze()


def plot(first12=False):
    from experiments.visual_binding.addressing.plot_address import plt, style, add_notes, export_figure, colors

    z = np.load(OUT / "maps.npz")
    d = json.loads((OUT / "maps.json").read_text())

    def finish(fig, name, title, sub, cap):
        add_notes(
            fig,
            title=title,
            subtitle=sub,
            caption=cap,
            source="Qwen2-VL-7B   /   L16–27",
            x=0.038,
            subtitle_y=0.925 if name != "rebuild" else 0.95,
            footer_y=0.015,
            reserve_layout=False,
            style=style,
        )
        export_figure(fig, OUT / name, formats=["png"], dpi=480, style=style)
        plt.close(fig)

    def heat(a, v, lim):
        a.imshow(
            v.reshape((int(np.sqrt(v.size)), -1)),
            cmap="RdBu",
            vmin=-lim,
            vmax=lim,
            interpolation="nearest",
        )
        a.set(xticks=[], yticks=[])
        a.grid(False)

    ranks = range(12) if first12 else [0, 3, 4, 7, 11, 12, 31]
    fig, axes = plt.subplots(3, len(ranks), figsize=(17, 6.6) if first12 else (13, 7.5))
    fig.subplots_adjust(
        top=0.79, bottom=0.115, left=0.104, right=0.975, wspace=0.1, hspace=0.13
    )
    for j, k in enumerate(ranks):
        h = z["shared"][24, :, k]
        v = z["sample"][24, :, k]
        sign = np.sign(h[np.argmax(abs(h))])
        m = max(abs(np.array([h, v, v - h])).ravel())
        for i, fld in enumerate([h, v, v - h]):
            heat(axes[i, j], fld * sign, m)
            if not j:
                axes[i, j].set_ylabel(
                    (
                        ["Shared", "One image", "Varying"]
                        if first12
                        else ["Mean", "One image", "Difference"]
                    )[i]
                )
        axes[0, j].set_title(f"Rank {k+1}")
    finish(
        fig,
        "responses12" if first12 else "responses",
        "What a single query direction writes across the image",
        "L22, first KV group. Each column applies the same right eigenvector to the mean field and to one held-out image.",
        "Blue is positive. Each column shares a symmetric scale. Example uses the first held-out assignment at (−4, −4).",
    )
    if first12:
        return
    fig, axes = plt.subplots(
        11, 5, figsize=(10, 15), gridspec_kw={"width_ratios": [1.55, 1, 1, 1, 1]}
    )
    fig.subplots_adjust(
        top=0.865, bottom=0.065, left=0.153, right=0.984, wspace=0.16, hspace=0.11
    )
    for i, label in enumerate(
        [
            "Motion x",
            "Motion y",
            "Motion x²",
            "Motion y²",
            "Ref. x",
            "Ref. y",
            "Ref. x²",
            "Ref. y²",
            "Dual x",
            "Dual y",
            "Dual radial",
        ]
    ):
        v = z["fields"][i]
        arr = np.vstack([v, v.sum(0)])
        for j, fld in enumerate(arr):
            heat(axes[i, j + 1], fld, abs(arr).max())
        a = axes[i, 0]
        a.set(ylim=(-0.5, 2.5), xlim=(0, 110), yticks=[], xticks=[])
        a.set_ylabel(label, rotation=0, ha="right", va="center", labelpad=7)
        a.grid(False)
        a.spines[:].set_visible(False)
        for j, fraction in enumerate(d["score_bands"][i]):
            a.barh(2 - j, 100 * fraction, color=colors[j], height=0.61)
            a.text(
                100 * fraction + 2, 2 - j, f"{fraction:.0%}", va="center", fontsize=9
            )
        if i in [3, 7]:
            y = a.get_position().y0 - 0.0035
            fig.add_artist(
                plt.Line2D(
                    [0.03, 0.97],
                    [y, y],
                    transform=fig.transFigure,
                    color="#aab8c0",
                    lw=0.65,
                )
            )
    for a, label in zip(axes[0], ["Score energy", "1–4", "5–12", "13–128", "Sum"]):
        a.set_title(label, pad=10)
    finish(
        fig,
        "rebuild",
        "Reconstructing spatial responses by spectral band",
        "Bars follow the same rank order as the three maps. Images average signed responses over all heads and inputs.",
        "Bars pool squared per-head responses before averaging. Each row uses a common scale. Blue is positive.",
    )
    fig = plt.figure(figsize=(12, 8))
    gs = fig.add_gridspec(
        2, 4, left=0.09, right=0.97, bottom=0.16, top=0.804, hspace=0.56, wspace=0.45
    )
    maps = z["aligned"]
    for i, v in enumerate(maps):
        a = fig.add_subplot(gs[0, i])
        heat(a, v, abs(maps[:3]).max() if i < 3 else abs(v).max())
        a.set_title(
            ["Four directions", "Complement", "Total", "Cross term"][i], fontsize=12
        )
        a.add_patch(plt.Rectangle((2.5, 2.5), 2, 2, fill=False, color="#282828", lw=1))
    region = np.array(d["regions"])[2] * 100
    for j, value in enumerate([region, region / [4, 4, 8, 240]]):
        a = fig.add_subplot(gs[1, j * 2 : j * 2 + 2])
        a.bar(
            range(4),
            value,
            color=[colors[0] if x >= 0 else "#b94d35" for x in value],
            width=0.65,
        )
        a.set_xticks(range(4), ["Target", "Source", "Other objects", "Background"])
        a.axhline(0, color="#777", lw=0.7)
        a.set_ylim(-0.25 * value.max(), 1.24 * value.max())
        for k, h in enumerate(value):
            a.text(
                k,
                h + (0.055 if h >= 0 else -0.09) * value.max(),
                f"{h:.2f}",
                ha="center",
                va="center",
            )
        a.set_title(
            ["Contribution by region (pp)", "Contribution per patch (pp)"][j],
            fontsize=12,
        )
    finish(
        fig,
        "interaction",
        "Where the two components reinforce each other",
        "Target-aligned 8 × 8 crops over 1,152 switches. Blue shows a logit increase or positive interaction. The box marks the target.",
        "The cross term averages products within heads on its own scale. Bars use the full field and percentage points of total change energy.",
    )


def individual():
    """Resolve the original three bands into individual local ranks."""
    import base64
    from pathlib import Path
    from experiments.visual_binding.addressing.plot_address import plt, style, add_notes, export_figure

    z = np.load(OUT / "maps.npz")
    c = z["coeff"]
    energy = (c**2 * z["eigenvalues"][:, None, :]).sum((1, 2))
    energy /= energy.sum(1, keepdims=True)
    maps = np.einsum("agn,grn->anr", c.mean(2), z["shared"]) / 48
    np.testing.assert_allclose(
        np.stack([maps[:, s].sum(1) for s in bands], 1), z["fields"], atol=1e-10
    )
    labels = [
        a + " " + b for a in ["Motion", "Ref."] for b in ["x", "y", "x²", "y²"]
    ] + ["Dual x", "Dual y", "Dual radial"]
    fig, axes = plt.subplots(11, 16, figsize=(19, 15))
    fig.subplots_adjust(
        left=0.087, right=0.98, top=0.874, bottom=0.079, hspace=0.45, wspace=0.10
    )
    for i, row in enumerate(axes):
        lim = abs(maps[i]).max()
        for j, ax in enumerate(row):
            ax.imshow(
                maps[i, j].reshape(16, 16),
                cmap="RdBu",
                vmin=-lim,
                vmax=lim,
                interpolation="nearest",
            )
            ax.set(xticks=[], yticks=[])
            ax.grid(False)
            ax.set_xlabel(
                f"{energy[i,j]:.1%}",
                fontsize=10,
                labelpad=3,
                fontweight="bold" if j == energy[i].argmax() else "normal",
            )
            if j == 0:
                ax.set_ylabel(
                    labels[i],
                    rotation=0,
                    ha="right",
                    va="center",
                    labelpad=10,
                    fontsize=12,
                )
            if not i:
                ax.set_title(str(j + 1), fontsize=12)
    for j in [4, 12]:
        x = (axes[0, j - 1].get_position().x1 + axes[0, j].get_position().x0) / 2
        fig.add_artist(
            plt.Line2D(
                [x, x],
                [0.06, 0.89],
                transform=fig.transFigure,
                color="#93a4b1",
                lw=0.75,
            )
        )
    add_notes(
        fig,
        title="Spatial responses at individual spectral ranks",
        subtitle="Signed mean field per direction and rank. Blue increases the score, red decreases it. Each row uses one scale across all 128 ranks.",
        caption="Labels give the fraction of full score energy before pooling. The strongest rank in each row is bold. Ranks are local to each KV group.",
        source="Qwen2-VL-7B   /   L16–27   /   336 heads",
        x=0.044,
        subtitle_y=0.943,
        footer_y=0.017,
        reserve_layout=False,
        style=style,
    )
    export_figure(fig, OUT / "ranks", formats=["png"], dpi=480, style=style)
    plt.close(fig)
    payload = {
        k: base64.b64encode(z[k].astype("<f4").tobytes()).decode()
        for k in ["shared", "sample", "coeff", "eigenvalues"]
    }
    template = Path(__file__).with_name("rank_view.html").read_text()
    (OUT / "ranks.html").write_text(
        template.replace("/*DATA*/", json.dumps(payload)).replace(
            "/*LABELS*/", json.dumps(labels)
        )
    )
