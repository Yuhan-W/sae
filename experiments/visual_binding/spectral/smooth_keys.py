"""Label-free spatial smoothness of visual key operators."""

from experiments.visual_binding.spectral.spectral_filter import (
    CACHE,
    OUT as BASE,
    SEED,
    FIT,
    TEST,
    IDS,
    P,
    NAMES,
    decode,
    np,
    json,
    f,
    modal,
)

OUT = BASE.parent / "smooth-keys"
app = modal.App("binding-key-smoothness")


@app.function(**{**f.opts, "gpu": "H100", "memory": 16384, "max_containers": 6})
def gather(name, ids):
    import torch

    sums = []
    for i in ids:
        data = torch.load(
            f"/runs/functional-geometry/{name}-{i}.pt",
            map_location="cuda",
            weights_only=True,
        )
        k = data["k"].double() / 128**0.5
        k -= k.mean(-2, keepdim=True)
        a = k.reshape(81, 48, 16, 16, 128)
        d = (
            torch.cat([a.diff(dim=j).reshape(81, 48, 240, 128) for j in (2, 3)], 2)
            * (256 / 480) ** 0.5
        )
        g = (k.mT @ k).mean(0)
        r = (d.mT @ d).mean(0)
        # Save sufficient statistics only. Scores below are for the matched-image diagnostic.
        q = data["q"].double()
        q -= q.mean(0)
        p = torch.tensor(
            [(x, y, x * x, y * y) for x, y in P], device="cuda", dtype=torch.double
        )
        p -= p.mean(0)
        fit = (p @ torch.linalg.pinv(p) @ q.flatten(1)).reshape_as(q)

        def energy(z):
            direct = [(z @ a.mT).square().mean(0).sum(-1) for a in (k, d)]
            unpaired = [((z @ a) * z).sum(-1).mean(0) for a in (g, r)]
            return torch.stack(direct + unpaired)

        stats = torch.stack([energy(z) for z in (q, fit, q - fit)])
        sums.append([x.cpu().numpy() for x in (k.mean(0), g, r, stats)])
        del data, a, k, d
        print(name, i, flush=True)
    return [np.mean(z, 0) if j < 3 else np.stack(z) for j, z in enumerate(zip(*sums))]


@app.local_entrypoint()
def collect():
    jobs = [
        (name, key, gather.spawn(name, [IDS[j] for j in idx]))
        for name in NAMES
        for key, idx in [("fit", FIT), ("test", TEST)]
        if not (CACHE / f"smooth-{name}-{key}.npz").exists()
    ]
    for name, key, job in jobs:
        np.savez(
            CACHE / f"smooth-{name}-{key}.npz",
            **dict(zip(["mean", "G", "R", "matched"], job.get())),
        )
        print(name, key, "saved")


def quadratic(x, G, y=None):
    return np.einsum("gki,gki->k", x @ G, x if y is None else y)


def rough(x):
    a = x.reshape(*x.shape[:-2], 16, 16, 128)
    d = np.concatenate([np.diff(a, axis=j).reshape(-1, 240, 128) for j in (-3, -2)], 1)
    return d.transpose(0, 2, 1) @ d * (256 / 480)


def frames(z):
    # Each column has unit fit score energy. No evaluation labels enter here.
    g, r = z["G"], z["R"]
    w, v = np.linalg.eigh(g)
    assert w.min() > 0
    h = v / np.sqrt(w[:, None, :])
    lam, u = np.linalg.eigh(h.transpose(0, 2, 1) @ r @ h)
    smooth = h @ u
    np.testing.assert_allclose(
        smooth.transpose(0, 2, 1) @ g @ smooth,
        np.broadcast_to(np.eye(128), g.shape),
        atol=1e-7,
    )
    return dict(
        smooth=smooth,
        gain=h[:, :, ::-1],
        control=h @ np.linalg.qr(np.random.default_rng(SEED).normal(size=g.shape))[0],
    )


def pool(z, b, n):
    # Compress n unit-energy fields from each group via SVD on the mean image.
    m = (z["mean"] @ b[:, :, :n]).transpose(1, 0, 2).reshape(256, -1)
    w, u = np.linalg.eigh(m @ m.T)
    v = m.T @ u[:, -1:-13:-1] / np.sqrt(w[-1:-13:-1])
    return b[:, :, :n] @ v.reshape(48, n, 12)


def geom(a):
    a = a - a.mean(0)
    return np.linalg.qr(a)[0]


def coverage(y, targets):
    u = geom(y)
    return np.sum((u.T @ targets) ** 2, 0) / np.sum(targets**2, 0)


def read(z, b):
    return np.einsum("spgd,gdk->spk", z, b, optimize=True)


def evaluate(name):
    from experiments.visual_binding.geometry.matched_qk import phi
    from experiments.visual_binding.duality.native_duality import basis, rc

    z, t = [dict(np.load(CACHE / f"smooth-{name}-{k}.npz")) for k in ("fit", "test")]
    np.testing.assert_allclose(
        t["G"], np.load(CACHE / f"spectrum-{name}.npz")["gram"], rtol=1e-5, atol=1e-6
    )
    methods = frames(z)
    data = np.load(CACHE / f"paired-{name}.npz")
    k = data["object_k"].reshape(24, 81, 48, 128).astype(float)
    k -= k.mean(1, keepdims=True)
    mov = phi.T @ decode(data["q"][FIT]).mean(0).reshape(81, -1) / 81
    dirs = {"mov": mov}
    if name == "trained":
        sw = np.load(CACHE / "switch.npz")
        p = sw["points"][:96].astype(int)
        xx = phi[(p + 4) @ [1, 9]]
        yy = decode(sw["q"][:96]).reshape(96, 4, -1)
        dirs["ref"] = np.linalg.pinv(
            (xx - xx.mean(1, keepdims=True)).reshape(-1, 4)
        ) @ (yy - yy.mean(1, keepdims=True)).reshape(-1, 43008)
        dirs["dual"] = rc.rot(basis()[0].reshape(3, 48, 7, 128)).reshape(3, -1)
    xy = np.indices((16, 16))[::-1].reshape(2, -1).T - 7.5
    targets = np.c_[xy, xy**2]
    targets = (targets - targets.mean(0)) / np.linalg.norm(
        targets - targets.mean(0), axis=0
    )
    ev = np.linalg.eigh(z["G"])[1][:, :, ::-1]
    measures = {}
    out = {}
    for label, b in dirs.items():
        u = b.reshape(len(b), 48, 7, 128).transpose(1, 0, 2, 3).reshape(48, -1, 128)
        c = u @ ev

        def calc(G, R):
            def run(a):
                val = lambda g: quadratic(a, g).reshape(-1, 7).sum(1)
                null = (
                    lambda g: (
                        (a @ ev) ** 2
                        * np.diagonal(ev.transpose(0, 2, 1) @ g @ ev, axis1=1, axis2=2)[
                            :, None
                        ]
                    )
                    .sum((0, 2))
                    .reshape(-1, 7)
                    .sum(1)
                )
                return np.stack([val(G), val(R), null(G), null(R)])

            a = run(u)
            d = a[1] / a[0]
            base = a[3] / a[2]
            bands = [slice(0, 4), slice(4, 12), slice(12, None)]
            pieces = [c[:, :, s] @ ev[:, :, s].transpose(0, 2, 1) for s in bands]
            inter = np.array(
                [[quadratic(x, R, y).sum() for y in pieces] for x in pieces]
            )
            np.testing.assert_allclose(inter.sum(), a[1].sum())
            q = a.sum(1)
            return dict(
                actual=d,
                null=base,
                ratio=d / base,
                pooled=q[1] / q[0],
                pooled_null=q[3] / q[2],
                band_roughness=[run(x)[1].sum() / run(x)[0].sum() for x in pieces],
                interaction=inter / q[3],
            )

        s = t["mean"].transpose(0, 2, 1) @ t["mean"]
        r = rough(t["mean"])
        measures[label] = dict(
            full=calc(t["G"], t["R"]),
            shared=calc(s, r),
            varying=calc(t["G"] - s, t["R"] - r),
        )
    out["sign"] = measures
    if name == "trained":
        mats = []
        for item in sw["k"][:96]:
            x = decode(item) / 128**0.5
            x -= x.mean(1, keepdims=True)
            mats.append([x.transpose(0, 2, 1) @ x, rough(x)])
        mats = np.array(mats)
        # Exact same set, leave out the four images of the source layout.
        other = (
            mats.sum(0) - np.repeat(mats.reshape(24, 4, *mats.shape[1:]).sum(1), 4, 0)
        ) / 92
        matched = []
        for i in range(96):
            sel = np.arange(96) // 4 != i // 4
            pred = (
                xx[i]
                @ np.linalg.pinv(xx[sel].reshape(-1, 4))
                @ yy[sel].reshape(-1, 43008)
            )
            v = np.stack([yy[i], pred, yy[i] - pred]).reshape(3, 4, 48, 7, 128)
            c = np.einsum("spghd,spghk->sgdk", v, v)
            matched.append(
                np.einsum("sgdk,atgdk->sat", c, np.stack([mats[i], other[i]]))
            )
        a = np.sum(matched, 0)
        out["ref_matched"] = a[:, :, 1] / a[:, :, 0]

    # Within a group there is no summation across heads.
    flat = k[TEST].reshape(-1, 48, 128).transpose(1, 0, 2)
    out["groups"] = {}
    for label, u in methods.items():
        y = flat @ u[:, :, :4]
        tar = np.tile(phi, (len(TEST), 1))
        detail = np.stack([coverage(a, tar) for a in y])
        out["groups"][label] = detail
    display = {}
    for key, b in methods.items():
        for n in [4, 12] if key == "smooth" else [4]:
            v = pool(z, b, n)
            # Fix arbitrary sign from fit data alone.
            train = (z["mean"] @ v).sum(0)
            fields = (t["mean"] @ v).sum(0)
            flip = np.sign(train[abs(train).argmax(0), np.arange(12)])
            v *= flip
            fields *= flip
            train *= flip
            display[key + str(n) + "_basis"] = v
            display[key + str(n)] = fields
            y = read(k, v)
            recap = {}
            for m in [2, 4, 12]:
                X = y[FIT, :, :m].reshape(-1, m)
                beta = np.linalg.lstsq(X, np.tile(phi, (len(FIT), 1)), rcond=None)[0]
                score = 1 - ((y[TEST, :, :m] @ beta - phi) ** 2).mean((0, 1))
                q = y[TEST, :, :m].reshape(-1, m)
                metrics = dict(
                    physical=coverage(fields[:, :m], targets),
                    object=coverage(q, np.tile(phi, (len(TEST), 1))),
                    transfer=score,
                    correlations=np.corrcoef(np.c_[q, np.tile(phi, (len(TEST), 1))].T)[
                        :m, m:
                    ],
                    pixel_readout=np.diag(
                        np.corrcoef(
                            np.c_[
                                q
                                @ np.linalg.lstsq(train[:, :m], targets, rcond=None)[0],
                                np.tile(phi, (len(TEST), 1)),
                            ].T
                        )[:4, 4:]
                    ),
                )
                for lab, d in dirs.items():
                    a = d.reshape(-1, 48, 7, 128).mean(2).transpose(1, 2, 0)
                    metrics[lab] = coverage(q, read(k[TEST], a).reshape(-1, len(d)))
                    x = np.repeat(v[:, :, :m][:, None], 7, 1).reshape(-1, m)
                    metrics[lab + "_raw"] = ((np.linalg.qr(x)[0].T @ d.T) ** 2).sum(
                        0
                    ) / (d * d).sum(1)

                    def metric_inner(u, w):
                        return np.einsum("gdj,gdk->jk", u, t["G"] @ w)

                    u = v[:, :, :m]
                    L = metric_inner(u, a)
                    denom = (
                        np.einsum(
                            "ghdi,ghdi->i",
                            d.reshape(len(d), 48, 7, 128).transpose(1, 2, 3, 0),
                            t["G"][:, None]
                            @ d.reshape(len(d), 48, 7, 128).transpose(1, 2, 3, 0),
                        )
                        / 7
                    )
                    metrics[lab + "_field"] = (
                        L * np.linalg.solve(metric_inner(u, u), L)
                    ).sum(0) / denom
                recap[m] = metrics
            out[key + str(n)] = dict(
                ranks=recap,
                rough=quadratic(v.transpose(0, 2, 1), t["R"])
                / quadratic(v.transpose(0, 2, 1), t["G"]),
            )
    np.savez_compressed(
        OUT / f"{name}.npz", **display, local=t["mean"] @ methods["smooth"][:, :, :12]
    )
    stat = t["matched"].sum((3, 4))
    a, r, u, w = stat.transpose(2, 0, 1)

    def match(ids):
        m = r[ids].sum(0) / a[ids].sum(0)
        sh = (81 * w[ids] - r[ids]).sum(0) / (81 * u[ids] - a[ids]).sum(0)
        return np.array([m, sh, m / sh - 1])

    boot = np.random.default_rng(SEED).integers(len(TEST), size=(3000, len(TEST)))
    out["match"] = match(np.arange(len(TEST)))
    out["ci"] = np.percentile([match(i)[2] for i in boot], [2.5, 97.5], axis=0)
    return out


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    d = {}
    for n in NAMES:
        d[n] = evaluate(n)
        print(n, flush=True)
        (OUT / "smooth.json").write_text(
            json.dumps(d, default=lambda x: x.tolist(), indent=2)
        )


if __name__ == "__main__":
    main()


def plot():
    from experiments.visual_binding.addressing.plot_address import plt, style, add_notes, export_figure, colors

    d = json.load(open(OUT / "smooth.json"))
    z = np.load(OUT / "trained.npz")

    def save(fig, name, title, sub, cap):
        add_notes(
            fig,
            title=title,
            subtitle=sub,
            caption=cap,
            source="Qwen2-VL-7B   /   L16–27",
            x=0.035,
            subtitle_y=0.92,
            footer_y=0.018,
            reserve_layout=False,
            style=style,
        )
        export_figure(fig, OUT / name, formats=["png"], dpi=480, style=style)
        plt.close(fig)

    def heat(a, x, n):
        a.imshow(
            x.reshape(n, n),
            vmin=-abs(x).max(),
            vmax=abs(x).max(),
            interpolation="nearest",
            cmap="RdBu",
        )
        a.set(xticks=[], yticks=[])
        a.grid(False)

    obj = np.load(CACHE / "paired-trained.npz")["object_k"][TEST]
    obj = obj - obj.mean(1, keepdims=True)
    maps = read(obj, z["smooth4_basis"]).mean(0)
    fig, axes = plt.subplots(5, 6, figsize=(13, 11))
    fig.subplots_adjust(
        left=0.123, right=0.98, top=0.827, bottom=0.092, wspace=0.12, hspace=0.22
    )
    for j in range(6):
        for i, x in enumerate(
            [z["smooth4"], maps, np.load(OUT / "init0.npz")["smooth4"], z["gain4"]]
        ):
            heat(axes[i, j], x[:, j], 9 if i == 1 else 16)
        axes[0, j].set_title(f"Mode {j+1}")
        heat(axes[4, j], z["smooth4"][:, j + 6], 16)
        axes[4, j].set_xlabel(f"Mode {j+7}")
    for i, s in enumerate(
        [
            "Trained\nMean K",
            "Trained\nObject K",
            "Random 0\nMean K",
            "Gain control\nMean K",
            "Trained\nMean K",
        ]
    ):
        axes[i, 0].set_ylabel(s, rotation=0, ha="right", va="center", labelpad=12)
    save(
        fig,
        "modes",
        "Spatial modes learned without object labels",
        "The first two rows use identical directions on unseen images. Only the first four modes enter the four-dimensional test.",
        "Each tile has its own symmetric scale. Rows 3 and 4 have independent order and sign. Blue is positive.",
    )
    fig, axes = plt.subplots(2, 6, figsize=(13, 6))
    fig.subplots_adjust(left=0.05, right=0.975, top=0.754, bottom=0.16, hspace=0.3)
    for j, a in enumerate(axes.flat):
        heat(a, z["local"][24, :, j], 16)
        a.set_title(str(j + 1))
    save(
        fig,
        "local",
        "The twelve smoothest directions within one KV group",
        "L22, first group. Rank orders increasing roughness on the fit images. Maps use the mean field on the test images.",
        "The sign of each eigenvector is arbitrary. Colors are scaled separately.",
    )
    fig, axs = plt.subplots(1, 3, figsize=(13, 6.6))
    fig.subplots_adjust(top=0.73, bottom=0.19, left=0.065, right=0.985, wspace=0.26)
    for a, n in zip(axs, ["mov", "ref", "dual"]):
        r = d["trained"]["sign"][n]["full"]
        m = np.array(r["interaction"])
        a.imshow(m, cmap="RdBu", vmin=-0.46, vmax=0.46)
        for (i, j), v in np.ndenumerate(m):
            a.text(
                j,
                i,
                f"{v*100:.1f}",
                color="white" if v > 0.25 else "#162c40",
                ha="center",
                va="center",
            )
        a.grid(False)
        a.set(
            xticks=range(3),
            yticks=range(3),
            xticklabels=["1–4", "5–12", "13+"],
            yticklabels=["1–4", "5–12", "13+"],
        )
        a.set_title({"mov": "Motion", "ref": "Referent", "dual": "Derivative dual"}[n])
    save(
        fig,
        "interference",
        "Neighbor differences cancel across spectral bands",
        "Each cell is a signed contribution to gradient energy as a percentage of the random-sign baseline. Sum both triangles.",
        "Diagonal entries include interference within each band. Negative entries reduce roughness. Ranks follow key gain.",
    )
