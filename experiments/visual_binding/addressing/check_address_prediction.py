"""Check a movement-derived address on actual within-image score changes."""

from experiments.visual_binding.geometry.analyze_address_alignment import (
    CACHE,
    OUT,
    nd,
    np,
    json,
    unpack,
    sec,
    CARD,
    FIT,
    SLOTS,
)
from experiments.visual_binding.key_fields.grid_key_fields import CACHE as GRID


def check():
    z = np.load(CACHE / "trained.npz")
    q, g, _ = unpack(nd.rc.rot(z["q"].reshape(-1, 48, 128)).reshape(-1, 6144))
    u = sec(q[FIT][:, CARD]).mean(0)
    actual = []
    pred = []
    masks = []
    # Previous per-head captures use the same images with single-image batches.
    ref = np.stack(
        [np.load(nd.CACHE / f"move{nd.assignments()[i]}.npz")["q"][CARD] for i in FIT]
    )
    per_u = nd.rc.rot(sec(ref).mean(0).reshape(2, 48, 7, 128))
    moments = []
    pooled = []

    for i in range(48):
        k = np.load(GRID / f"k{i}.npz")["k"].astype(float).reshape(
            48, 256, 128
        ).transpose(0, 2, 1).reshape(-1, 256) / np.sqrt(128)
        k -= k.mean(1, keepdims=True)
        actual.append((g[i, 1:] - g[i, :1]) @ k / 48)
        pred.append(SLOTS[i, 1:] * (448 / 3 / 28) @ (u @ k / 48))
        live = nd.rc.rot(np.load(nd.CACHE / f"grid{i}.npz")["q"].reshape(4, 48, 7, 128))
        ca = (live[1:] - live[:1]) @ k.reshape(48, 128, 256)
        cb = np.einsum(
            "ia,aghd->ighd", SLOTS[i, 1:] * (448 / 3 / 28), per_u
        ) @ k.reshape(48, 128, 256)
        moments.append([(ca * ca).sum(), (cb * cb).sum(), (ca * cb).sum()])
        pooled.append(
            [
                (ca.mean((1, 2)) ** 2).sum(),
                (cb.mean((1, 2)) ** 2).sum(),
                (ca.mean((1, 2)) * cb.mean((1, 2))).sum(),
            ]
        )
        mask = nd.grid(i)[2]
        masks.append(mask / mask.sum(1, keepdims=True))
    a, b, m = map(np.stack, [actual, pred, masks])

    def stats(x, y):
        def vals(z):
            obj = z @ m.transpose(0, 2, 1)
            target = obj[:, :, 1:].diagonal(axis1=1, axis2=2)
            return dict(
                target_above_center=int((target > obj[:, :, 0]).sum()),
                rank_first=int((obj.argmax(2) == np.arange(1, 4)).sum()),
                gap=(target - obj[:, :, 0]).mean(),
                peak=int(
                    (
                        np.take_along_axis(m[:, 1:], z.argmax(-1)[..., None], axis=2)
                        > 0
                    ).sum()
                ),
            )

        return dict(
            relative_fit=1 - ((x - y) ** 2).sum() / (x * x).sum(),
            median_cosine=np.median(
                (x * y).sum(-1) / np.linalg.norm(x, axis=2) / np.linalg.norm(y, axis=2)
            ),
            actual=vals(x),
            predicted=vals(y),
        )

    # Calibrate only one gain on the first 12 grids. Oracle fits each observed field separately.
    gain = (a[:12] * b[:12]).sum() / (b[:12] ** 2).sum()
    axes = b[:, :2]
    oracle = a @ np.linalg.pinv(axes) @ axes
    results = dict(all=stats(a, b), gain=gain, oracle=stats(a, oracle))
    m = m[12:]
    results["held_out"] = stats(a[12:], gain * b[12:])
    for name, values in [("unpooled", moments), ("pooled_check", pooled)]:
        _, yy, xy = np.sum(values[:12], 0)
        c = xy / yy
        xx, yy, xy = np.sum(values[12:], 0)
        results[name] = dict(gain=c, relative_fit=(2 * c * xy - c * c * yy) / xx)
    (OUT / "prediction.json").write_text(
        json.dumps(results, indent=2, default=lambda x: x.tolist())
    )
    print(results)


if __name__ == "__main__":
    check()
