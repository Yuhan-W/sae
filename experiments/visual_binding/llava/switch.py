"""Fixed-image prediction, transmission and reconstruction on local CPU."""

import numpy as np
import torch

from .common import center, decode, fit, interval, load, motion, switches, write

src, dst = torch.where(~torch.eye(4, dtype=torch.bool))


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32)


def diff(x):
    return x[dst] - x[src]


def project(x, b):
    assert np.linalg.matrix_rank(b) == len(b)
    u = np.linalg.qr(b.T)[0]
    return (x @ u) @ u.T


def nested(data, x, y, mask):
    train = y[mask].reshape(-1, y.shape[-1])
    eig, u = np.linalg.eigh(train @ train.T)
    pc = u[:, -12:][:, ::-1].T @ train / np.sqrt(eig[-12:][::-1, None])
    ref = fit(x[mask], y[mask])
    noun = fit(center(data["noun"])[mask], y[mask])[:3]
    color = fit(center(data["color"])[mask], y[mask])[:5]
    return {
        "where": ref,
        "where_noun": np.vstack([ref, noun]),
        "where_noun_color": np.vstack([ref, noun, color]),
        **{f"pc{n}": pc[:n] for n in [4, 7, 12]},
    }


def evaluate(k, q, t, mass, commands):
    def field(a):
        a = tensor(a).reshape(4, -1, 128).transpose(0, 1)
        return (a @ k.transpose(1, 2)).transpose(0, 1)

    def energy(x):
        return x.square().sum().item()

    def centered(x):
        return x - x.mean(-1, keepdim=True)

    s = field(q)
    a = s.softmax(-1)
    torch.testing.assert_close(
        (s.logsumexp(-1) - t).sigmoid(), mass, atol=6e-6, rtol=2e-5
    )
    w = a * mass[..., None]
    dq = diff(tensor(q))
    ds = diff(s)
    denom = np.array(
        [energy(dq), energy(centered(ds)), energy(diff(a)), energy(diff(w))]
    )
    basis = field(commands.pop("basis"))
    design = centered(basis).permute(1, 2, 0).double()
    target = centered(s - s.mean(0)).permute(1, 2, 0).double()
    coefs = torch.linalg.pinv(design.mT @ design) @ (design.mT @ target)
    oracle = torch.einsum("hij,ihr->jhr", coefs.float(), basis)

    def energies(u, v):
        delta = diff(v)
        pi = a[src]
        centered_delta = delta - (delta * pi).sum(-1, keepdim=True)
        return [
            energy(diff(tensor(u))),
            energy(centered(delta)),
            (centered_delta.square() * pi).sum().item(),
        ]

    p = commands["ref_projection"]
    ps = field(p)
    transmission = [energies(p, ps), energies(q - p, s - ps), energies(q, s)]
    err = {}
    for n, z in list(commands.items()) + [("oracle_heads", None)]:
        inc = diff(oracle if z is None else field(z))
        new = s[src] + inc
        att = new.softmax(-1)
        visual = att * (new.logsumexp(-1) - t[src]).sigmoid()[..., None]
        qerr = energy(diff(tensor(z)) - dq) if z is not None else np.nan
        err[n] = [
            qerr,
            energy(centered(inc - ds)),
            energy(att - a[dst]),
            energy(visual - w[dst]),
        ]
    return denom, err, transmission


def summarize(energies):
    pooled = energies.reshape(24, 4, 3, 3).sum(1)

    def metric(z):
        p, r, total = z.sum(0)
        return [
            p[0] / total[0],
            *((p[1:] / p[0]) / (r[1:] / r[0])),
            (total[1] - p[1] - r[1]) / total[1],
        ]

    boot = np.random.default_rng(2026122501).integers(24, size=(3000, 24))
    return dict(
        columns=["raw_fraction", "score_ratio", "fisher_ratio", "score_cross"],
        pooled=metric(pooled),
        ci=np.percentile([metric(pooled[i]) for i in boot], [2.5, 97.5], axis=0),
        by_layout=pooled,
    )


def main():
    torch.set_num_threads(4)
    data = switches()
    b = motion()
    x = center(data["x"])
    y = center(data["q"].astype(float))
    out = dict(
        baseline=data["baseline"], columns=["Q", "score", "conditional", "visual"]
    )
    denom, errors, energy, scales = [], {}, [], []
    for j in range(24):
        if j % 4 == 0:
            frames = nested(data, x, y, np.arange(96) // 16 != j // 4)
        train = np.arange(96) // 4 != j
        ref = fit(x[train], y[train])
        u = x[train] @ b
        gain = np.sum(u * y[train]) / np.sum(u * u)
        scales.append(gain)
        keys = load(f"K{j:02d}")["k"]
        for l in range(4):
            i = 4 * j + l
            k = tensor(decode(keys[l])) / 128**0.5
            commands = dict(
                basis=b,
                xy=x[i, :, :2] @ b[:2],
                x_only=x[i, :, ::2] @ b[::2],
                y_only=x[i, :, 1::2] @ b[1::2],
                frozen=x[i] @ b,
                swap=x[i][:, [1, 0, 3, 2]] @ b,
                gain=gain * (x[i] @ b),
                refit=x[i] @ ref,
                ref_projection=project(y[i], ref),
                **{n: project(y[i], v) for n, v in frames.items()},
            )
            d, e, en = evaluate(
                k,
                data["q"][i],
                tensor(data["text"][i]),
                tensor(data["mass"][i]),
                commands,
            )
            denom.append(d)
            energy.append(en)
            for n, v in e.items():
                errors.setdefault(n, []).append(v)
        print("layout", j, flush=True)
    out["transmission"] = summarize(np.array(energy))
    out["gains"] = scales
    out["prediction"] = {}
    out["reconstruction"] = {}
    correct = data["baseline"]["group_accuracy"] == 1
    for n, e in errors.items():
        cut = int(n == "oracle_heads")
        a = np.array(e)[:, cut:]
        d = np.array(denom)[:, cut:]
        scores = 1 - a / d
        folds = 1 - a.reshape(6, 16, -1).sum(1) / d.reshape(6, 16, -1).sum(1)
        if n in frames:
            out["reconstruction"][n] = dict(
                mean=folds.mean(0),
                folds=folds,
                all_correct=1 - a[correct].sum(0) / d[correct].sum(0),
            )
        else:
            out["prediction"][n] = dict(
                mean=scores.mean(0),
                columns=out["columns"][cut:],
                all_correct=scores[correct].mean(0),
                by_image=scores,
                intervals=[
                    interval(col) for col in scores.reshape(24, 4, -1).mean(1).T
                ],
            )
    write("switch.json", out)


if __name__ == "__main__":
    main()
