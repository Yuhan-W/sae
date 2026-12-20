"""Compare pooled field increments in absolute and target-relative frames."""

from experiments.visual_binding.geometry.analyze_functional_geometry import np, json, OUT, TEST, P, edge, interval


def compare(z, axis):
    a, b = edge(axis, 1)
    # Identical start pairs in all conditions. No wraparound or padding.
    i, j = np.triu_indices(len(a), 1)
    keep = P[a[i], axis] != P[a[j], axis]
    i, j = i[keep], j[keep]
    dz = z[b] - z[a]

    def cosine(x, y):
        denom = np.linalg.norm(x, axis=1) * np.linalg.norm(y, axis=1)
        # Empty overlaps contribute zero similarity in sparse synthetic checks.
        return np.divide(
            np.sum(x * y, 1), denom, out=np.zeros_like(denom), where=denom > 0
        ).mean()

    # Intersect valid pixel coordinates after translating by the start offset.
    grid = np.arange(256).reshape(16, 16)
    sums = np.zeros(3)
    for delta in np.unique(P[a[j]] - P[a[i]], axis=0):
        m = ((P[a[j]] - P[a[i]]) == delta).all(1)
        dx, dy = delta
        u = grid[max(0, -dy) : 16 - max(0, dy), max(0, -dx) : 16 - max(0, dx)].ravel()
        v = u + dx + 16 * dy
        l, r = dz[i[m]], dz[j[m]]
        sums += m.sum() * np.array(
            [
                cosine(l[:, u], r[:, u]) + cosine(l[:, v], r[:, v]),
                2 * cosine(l[:, u], r[:, v]),
                2 * cosine(l[:, v], r[:, u]),
            ]
        )
    return sums / (2 * len(i))


def main():
    raw = np.load(OUT / "pooled.npz")
    result = {}
    for k in ["pooled_fixed", "pooled_actual", "pooled_attention"]:
        z = raw[k + "_raw"].reshape(24, 81, 256).astype(float)
        vals = np.array(
            [[compare(z[j], axis) for axis in range(2)] for j in TEST]
        ).mean(1)
        result[k] = {
            n: interval(v)
            for n, v in zip(
                ["absolute", "aligned", "reversed", "paired_gain"],
                [*vals.T, vals[:, 1] - vals[:, 0]],
            )
        }
    print(result)
    (OUT / "aligned.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
