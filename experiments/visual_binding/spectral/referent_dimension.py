"""Descriptive and cross-fitted dimensions for the fixed-image switch panel."""

from experiments.visual_binding.spectral.spectral_filter import np, json, CACHE, OUT, decode, FIT
from experiments.visual_binding.geometry.matched_qk import phi
from experiments.visual_binding.duality.native_duality import rc, basis
import torch


def spectrum(x):
    x = x.reshape(-1, 4, np.prod(x.shape[2:]))
    x = (x - x.mean(1, keepdims=True)).reshape(len(x) * 4, -1)
    e = np.linalg.eigvalsh(x @ x.T)[::-1].clip(0)
    e = e / e.sum()
    v = dict(
        pr=1 / (e @ e),
        ranks=np.searchsorted(e.cumsum(), [0.5, 0.8, 0.9, 0.95]) + 1,
        energy=e,
    )
    print(round(v["pr"], 2), v["ranks"], e[:10].round(3), e[:4].sum())
    return v


def main():
    torch.set_num_threads(4)
    z = np.load(CACHE / "switch.npz")
    Q = decode(z["q"][:96])
    k = torch.tensor(decode(z["k"][:96]) / 128**0.5)

    def field(u, K):
        return (torch.as_tensor(u.reshape(-1, 4, 48, 7, 128)) @ K[:, None].mT).reshape(
            -1, 4, 336, 256
        )

    S = field(Q, k)
    S -= S.mean(-1, keepdim=True)
    A = S.softmax(-1)
    W = A * torch.tensor(z["mass"][:96].reshape(96, 4, 336, 1))
    out = {}
    for n, a in zip(
        ["Q", "score", "conditional", "visual"], [Q, S.numpy(), A.numpy(), W.numpy()]
    ):
        print(n)
        out[n] = spectrum(a)
    q = Q.reshape(96, 4, -1)
    q = q - q.mean(1, keepdims=True)
    out["layout_mean"] = spectrum(q.reshape(24, 4, 4, -1).mean(1))
    p = z["points"][:96].astype(int)
    x = phi[(p + 4) @ [1, 9]]
    x -= x.mean(1, keepdims=True)
    shape = np.eye(4)[
        np.unique(z["tokens"][:96, :, -12], return_inverse=True)[1].reshape(96, 4)
    ]
    color = np.eye(6)[z["labels"][:96]]
    color -= color.mean(1, keepdims=True)
    shape -= shape.mean(1, keepdims=True)
    mov = (
        phi.T
        @ decode(np.load(CACHE / "paired-trained.npz")["q"][FIT])
        .mean(0)
        .reshape(81, -1)
        / 81
    )
    smooth = (
        np.repeat(
            np.load(OUT.parent / "smooth-keys/trained.npz")["smooth4_basis"][:, :, :4][
                :, None
            ],
            7,
            1,
        )
        .reshape(-1, 4)
        .T
    )
    dual = rc.rot(basis()[0].reshape(3, 48, 7, 128)).reshape(3, -1)
    rows = {}
    a, c = torch.where(~torch.eye(4, dtype=torch.bool))
    for j in range(6):
        sel = np.arange(96) // 16 == j
        y = q[~sel].reshape(-1, 43008)
        e, u = np.linalg.eigh(y @ y.T)
        pc = (u[:, -128:][:, ::-1].T @ y) / np.sqrt(e[-128:][::-1, None])

        def fit(v):
            return np.linalg.pinv(v[~sel].reshape(len(y), -1), rcond=1e-9) @ y

        ref = fit(x)
        axis = fit(shape)
        joint = np.vstack([ref, axis[:3]])
        methods = {
            "ref": ref,
            "ref2": ref[:2],
            "mov": mov,
            "smooth": smooth,
            "dual": dual,
            "noun": axis[:3],
            "ref+noun": joint,
            "ref+noun+color": np.vstack([joint, fit(color)[:5]]),
        }
        for r in [2, 3, 4, 6, 7, 8, 12, 16, 32, 64, 128]:
            methods["pc" + str(r)] = pc[:r]
        truth = q[sel].reshape(-1, 43008)
        t = S[sel]
        at = A[sel]
        for n, b in methods.items():
            B = np.linalg.qr(b.T)[0]
            pred = (truth @ B) @ B.T
            ds = field(pred, k[sel])
            ds -= ds.mean(-1, keepdim=True)

            def dif(w):
                return w[:, c] - w[:, a]

            def err(w, v):
                return float((w - v).square().sum() / v.square().sum())

            metrics = [
                1 - ((pred - truth) ** 2).sum() / (truth**2).sum(),
                1 - err(dif(ds), dif(t)),
                1 - err((t[:, a] + dif(ds)).softmax(-1) - at[:, a], dif(at)),
            ]
            rows.setdefault(n, []).append(metrics)
        print(j, flush=True)
    out["folds"] = rows
    out["predict_Q_from_labels"] = factors()
    for n, y in rows.items():
        print(n, np.mean(y, 0).round(4))
    (OUT / "dimension.json").write_text(
        json.dumps(out, default=lambda x: x.tolist(), indent=2)
    )


def factors():
    z = np.load(CACHE / "switch.npz")
    q = decode(z["q"][:96]).reshape(96, 4, -1)
    q -= q.mean(1, keepdims=True)
    x = phi[(z["points"][:96].astype(int) + 4) @ [1, 9]]
    shape = np.eye(4)[
        np.unique(z["tokens"][:96, :, -12], return_inverse=True)[1].reshape(96, 4)
    ]
    color = np.eye(6)[z["labels"][:96]]
    results = {}
    for name, F in dict(
        position=x,
        noun=shape,
        color=color,
        position_noun=np.concatenate([x, shape], 2),
        all=np.concatenate([x, shape, color], 2),
    ).items():
        F = F - F.mean(1, keepdims=True)
        a = []
        for j in range(6):
            s = np.arange(96) // 16 == j
            D = F[~s].reshape(320, -1)
            b = np.linalg.pinv(D, rcond=1e-8) @ q[~s].reshape(320, -1)
            a.append(1 - ((F[s] @ b - q[s]) ** 2).sum() / (q[s] ** 2).sum())
        results[name] = a
    return results


if __name__ == "__main__":
    main()
