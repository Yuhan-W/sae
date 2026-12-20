"""Fixed-image energy gains for the Euclidean projection of natural query differences."""

import torch
from experiments.visual_binding.spectral.spectral_filter import np, json, CACHE, OUT, SEED, decode, FIT
from experiments.visual_binding.geometry.matched_qk import phi


def project(y, b):
    u = np.linalg.qr(b.T, mode="reduced")[0]
    assert np.linalg.matrix_rank(b) == 4
    p = (y @ u) @ u.T
    np.testing.assert_allclose((y - p) @ u, 0, atol=1e-9)
    return p


def summarize(z):
    p, e, y = z
    assert abs((y - p - e)[0]) < 1e-9 * y[0]
    return np.stack(
        [p / p[0], e / e[0], p / e * e[0] / p[0], 1 - e / y, (y - p - e) / y]
    )


def main():
    torch.set_num_threads(4)
    sw = np.load(CACHE / "switch.npz")
    q = decode(sw["q"][:96]).reshape(96, 4, -1)
    v = q - q.mean(1, keepdims=True)
    x = phi[(sw["points"][:96].astype(int) + 4) @ [1, 9]]
    x -= x.mean(1, keepdims=True)
    k = sw["k"][:96]
    b = (
        phi.T
        @ decode(np.load(CACHE / "paired-trained.npz")["q"][FIT])
        .mean(0)
        .reshape(81, -1)
        / 81
    )
    rows = {n: [] for n in ["ref", "mov", "ref_no27"]}
    a, c = torch.where(~torch.eye(4, dtype=torch.bool))
    for j in range(24):
        test = np.arange(96) // 4 == j
        r = np.linalg.pinv(x[~test].reshape(-1, 4)) @ v[~test].reshape(-1, 43008)
        for i in np.where(test)[0]:
            K = torch.from_numpy(decode(k[i])) / 128**0.5

            def apply(w):
                return torch.einsum(
                    "pghd,gnd->pghn",
                    torch.from_numpy(w.reshape(4, -1, 7, 128)),
                    K[: w.shape[-1] // 896],
                ).reshape(4, -1, 256)

            pi = apply(q[i]).softmax(-1)[a]

            def energy(w):
                s = apply(w)
                d = s[c] - s[a]
                prob = pi[:, : d.size(1)]
                df = d - (prob * d).sum(-1, keepdims=True)
                return np.array(
                    [
                        np.square(w[c.numpy()] - w[a.numpy()]).sum(),
                        (d - d.mean(-1, keepdims=True)).square().sum().item(),
                        (df.square() * prob).sum().item(),
                        (df * prob).square().sum().item(),
                    ]
                )

            for n, B in [("ref", r), ("mov", b), ("ref_no27", r[:, :-3584])]:
                y = v[i, :, : B.shape[1]]
                p = project(y, B)
                rows[n].append([energy(t) for t in [p, y - p, y]])
    out = dict(
        columns=["Q", "score", "Fisher", "conditional_attention_Jacobian"],
        rows=[
            "parallel_gain",
            "orthogonal_gain",
            "ratio",
            "one_minus_residual_fraction",
            "cross_fraction",
        ],
    )
    boot = np.random.default_rng(SEED).integers(24, size=(3000, 24))
    for n, z in rows.items():
        z = np.array(z).reshape(24, 4, 3, 4).sum(1)
        val = summarize(z.sum(0))
        ci = np.percentile([summarize(g) for g in z[boot].sum(1)], [2.5, 97.5], axis=0)
        out[n] = dict(values=val, interval=ci, layout_energy=z)
        print(n, val.round(5), ci[:, 2, :].round(3))
    (OUT / "orthogonal.json").write_text(
        json.dumps(out, default=lambda x: x.tolist(), indent=2)
    )


if __name__ == "__main__":
    main()
