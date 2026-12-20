"""Marginal position curves from matched, scene-centered sample Gram matrices."""

from experiments.visual_binding.geometry.analyze_functional_geometry import np, json, OUT, CACHE, P, FIT, TEST
from experiments.visual_binding.geometry.plot_functional_geometry import plt, save, colors

t = np.arange(-4, 5)
basis = np.linalg.qr(np.vander(t.astype(float), 9, increasing=True))[0][:, 1:]
for i in range(8):
    basis[:, i] *= np.sign(basis[:, i] @ (t ** (i + 1)))
A = np.vstack([(t[:, None] == p) / 9 - 1 / 81 for p in P.T])


def stats(G):
    w = []
    for j in [0, 9]:
        h = G[j : j + 9, j : j + 9]
        poly = basis.T @ h @ basis
        vals, vec = np.linalg.eigh(h)
        w.append(
            dict(
                energy=np.trace(h),
                degrees=np.diag(poly) / np.trace(h),
                pc=vals[::-1] / np.trace(h),
                axes=vec[:, ::-1][:, :2] / np.sqrt(vals[::-1][:2]),
                shape=poly / np.trace(h),
            )
        )
    overlap = w[0]["axes"].T @ G[:9, 9:] @ w[1]["axes"]
    m = basis.T @ G[:9, 9:] @ basis
    cos = m / np.sqrt(
        np.outer(
            np.diag(basis.T @ G[:9, :9] @ basis), np.diag(basis.T @ G[9:, 9:] @ basis)
        )
    )
    return dict(
        x=w[0],
        y=w[1],
        cos=cos[:3, :3],
        principal=np.linalg.svd(overlap, compute_uv=False),
    )


def main():
    z = np.load(CACHE / "grams.npz")
    fig, axs = plt.subplots(2, 3, figsize=(12, 8))
    fig.subplots_adjust(
        left=0.095, right=0.97, top=0.78, bottom=0.16, hspace=0.41, wspace=0.27
    )
    results = {}
    for col, (k, name) in enumerate(
        zip(["word", "q", "fixed"], ["L15 referent", "Natural Q", "Fixed K scores"])
    ):
        s = z[k].reshape(24, 81, 24, 81).astype(float)
        G = A @ s.mean((0, 2)) @ A.T
        r = stats(G)
        results[k] = dict(
            shared=r, per_scene=[stats(A @ s[i, :, i, :] @ A.T) for i in range(24)]
        )
        donor = s[FIT].mean(0)[:, FIT].mean(1)
        for degree in [1, 2, 8]:
            x = np.hstack([basis[p + 4, :degree] for p in P.T]) / 3
            proj = x @ x.T
            np.testing.assert_allclose(proj @ proj, proj, atol=1e-12)
            pred = [
                (2 * np.sum(proj * s[i][:, FIT].mean(1)) - np.sum(proj * donor))
                / np.trace(s[i, :, i, :])
                for i in TEST
            ]
            results[k][f"transfer_{degree}"] = pred
            print(k, degree, np.mean(pred))
        print(k, r["principal"], r["cos"].diagonal())
        for j, axis in enumerate("xy"):
            h = G[9 * j : 9 * j + 9, 9 * j : 9 * j + 9]
            d = r[axis]
            pts = h @ d["axes"]
            pts *= np.sign((pts * basis[:, :2]).sum(0))
            pts /= np.sqrt(np.trace(h) / 9)
            d["points"] = pts
            a = axs[j, col]
            a.axhline(0, color="#c7ccd2", lw=0.7)
            a.plot(*pts.T, color=colors[j], lw=1.4)
            a.scatter(*pts.T, c=t, cmap="viridis", s=58, zorder=4)
            for u in [0, 4, 8]:
                a.annotate(
                    str(t[u]),
                    pts[u],
                    xytext=(0, 9 if u != 4 else -15),
                    textcoords="offset points",
                    ha="center",
                    fontsize=9,
                )
            a.set(
                xlim=(-1.85, 1.85),
                ylim=(-1.1, 1.47),
                aspect="equal",
                xticks=[-1, 0, 1],
                yticks=[-0.5, 0, 0.5],
            )
            if not col:
                a.set_ylabel(
                    ("Horizontal f(x)" if not j else "Vertical g(y)") + "\nPC 2"
                )
            a.set_title(f"{name}   ·   {sum(d['pc'][:2]):.1%}", fontsize=12)
            a.grid(alpha=0.2)
            print(
                axis,
                np.round(d["degrees"][:4], 3),
                np.round(d["pc"][:3], 3),
                np.round(pts.T, 2),
            )
    save(
        fig,
        "curves",
        "Shared horizontal and vertical position curves",
        "Nine positions per axis, averaged over the other axis and 24 scenes. Titles give variance retained by the first two PCs.",
        "Each panel has its own PCA frame, scaled by RMS radius. PC 1 runs left to right. Segments connect measured points.",
    )
    (OUT / "curves.json").write_text(json.dumps(results, default=lambda x: x.tolist()))


if __name__ == "__main__":
    main()
