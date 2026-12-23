"""Re-estimate smoothness modes on photos, without using queries or labels in the eigensolver."""

import json
from pathlib import Path

import numpy as np
import torch

from ..spectral.spatial_modes import decompose

ROOT = Path("tmp/natural")
OUT = Path("experiments/visual_binding/results/natural-pilot")


def decode(z):
    return torch.from_numpy(z).view(torch.bfloat16).float()


def gram(model):
    n = 16 if model == "qwen" else 24
    rows = list(json.loads((OUT / "panels.json").read_text())["rows"].values())
    cats = np.array(["|".join(t["names"]) for t in rows])
    counts = {c: int((cats == c).sum()) for c in np.unique(cats)}
    a, b = [], []
    for c in sorted(counts, key=counts.get, reverse=True):
        (a if len(a) <= len(b) else b).extend(np.flatnonzero(cats == c).tolist())
    assert len(a) == len(b) == 24
    g = [0, 0]
    r = [0, 0]
    for i in range(48):
        k = decode(np.load(ROOT / model / f"{i}.npz")["k"]) / (128**0.5)
        k -= k.mean(-2, keepdim=True)
        grid = k.view(-1, n, n, 128)
        d = torch.cat([grid.diff(dim=j).flatten(1, 2) for j in [1, 2]], 1)
        j = int(i in b)
        g[j] = g[j] + torch.bmm(k.mT, k).double()
        r[j] = r[j] + torch.bmm(d.mT, d).double()
    return (
        torch.stack(g).numpy() / 24,
        torch.stack(r).numpy() * (n / (2 * (n - 1) * 24)),
        [a, b],
    )


def analyze(model):
    gs, rs, folds = gram(model)
    g, r = gs.mean(0), rs.mean(0)
    b = np.load(f"tmp/direct/{model}.npz")["motion/smooth/128"].astype(float)
    q = b.T.reshape(len(g), -1, 128, 4)
    _, v, _ = decompose(g, r)
    w = (v.transpose(0, 2, 1) @ g)[:, None] @ q
    np.testing.assert_allclose(v[:, None] @ w, q, atol=1e-6)
    e = (w**2).sum((0, 1))
    raw = (q**2).sum((1, 2, 3))

    def gain(h):
        return (q * (h[:, None] @ q)).sum() / (
            raw * np.diagonal(h, axis1=-2, axis2=-1).mean(1)
        ).sum()

    wrong = [
        gain(np.roll(g.reshape(12, -1, 128, 128), i, axis=1).reshape(g.shape))
        for i in range(1, 4)
    ]
    share = e / e.sum(0)
    src = "qwen2-laplace" if model == "qwen" else "llava-ab"
    syn = np.array(
        json.loads((OUT.parent / src / "laplace.json").read_text())["motion"]["share"]
    )
    stats = dict(gain=gain(g), wrong=wrong)
    for name, a in [("synthetic", syn), ("natural", share)]:
        stats[name] = dict(
            share=a,
            peak=a.argmax(0) + 1,
            half=(a.cumsum(0) < 0.5).sum(0) + 1,
            first8=a[:8].sum(0),
            next8=a[8:16].sum(0),
        )
        print(
            model,
            name,
            stats[name]["peak"],
            stats[name]["half"],
            stats[name]["first8"],
            stats[name]["next8"],
        )
    stats["crossfit"] = []
    for j in [0, 1]:
        _, m, _ = decompose(gs[j], rs[j])
        coeff = (m.transpose(0, 2, 1) @ gs[j])[:, None] @ q

        def inner(x, y):
            return (x * (gs[1 - j][:, None] @ y)).sum((0, 1, 2))

        all_e = inner(q, q)
        cf = dict(
            fit=folds[j], test=folds[1 - j], peak=(coeff**2).sum((0, 1)).argmax(0) + 1
        )
        for cut in [4, 8, 16, 32, 64, 128]:
            pred = m[:, None, :, :cut] @ coeff[:, :, :cut]
            synq = (
                np.load(f"tmp/direct/{model}.npz")[f"motion/smooth/{cut}"]
                .astype(float)
                .T.reshape(q.shape)
            )
            for tag, u in [("photo", pred), ("synthetic", synq)]:
                cf.setdefault(tag, []).append(
                    dict(
                        cut=cut,
                        cos=inner(u, q) / np.sqrt(inner(u, u) * all_e),
                        retained=1 - inner(q - u, q - u) / all_e,
                    )
                )
        print("split", j, cf["peak"], cf["photo"][1]["cos"], cf["photo"][1]["retained"])
        stats["crossfit"].append(cf)
    print(stats["gain"], wrong)
    (OUT / f"{model}-spectrum.json").write_text(
        json.dumps(stats, default=lambda x: x.tolist(), indent=2) + "\n"
    )


if __name__ == "__main__":
    import sys

    torch.set_num_threads(4)
    for model in sys.argv[1:] or ["qwen", "llava"]:
        analyze(model)
