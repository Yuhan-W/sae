"""Frozen synthetic directions on COCO. All measurements use cached activations."""

import hashlib
import json
import os
import zipfile

import numpy as np
import torch

from .spectrum import OUT, ROOT, decode

if os.getenv("NATURAL_PANEL") == "p2":
    ROOT = ROOT.parent / "p2"
    OUT = OUT.parent / "natural-p2"

meta = json.loads((OUT / "panels.json").read_text())
rows = list(meta["rows"].values())
cutoffs = [4, 8, 16, 32, 64, 128]
seed = 20261231
groups = np.array(
    [r["pair"] if r["pair"] is not None else 100 + i for i, r in enumerate(rows)]
)
pos = np.array([r["points"] for r in rows])
scale = np.column_stack([np.arange(-4, 5), np.arange(-4, 5) ** 2]).std(0)


def displacement(x):
    return np.diff(np.concatenate((pos, x), axis=-1), axis=1)[:, 0] / np.repeat(
        scale, 2
    )


delta = displacement(pos**2)
mom = displacement(np.array([r["moments"] for r in rows]))
shuffled = np.random.default_rng(seed).permutation(len(rows))
while np.any(shuffled == np.arange(len(rows))):
    shuffled = np.roll(shuffled, 1)


def center(x):
    return x - x.mean(-1, keepdim=True)


def norm(x):
    return x.square().sum().item()


def cosine(a, b):
    return float(
        (a * b).sum(dtype=torch.float64)
        / ((a * a).sum(dtype=torch.float64) * (b * b).sum(dtype=torch.float64)).sqrt()
    )


def fit(model):
    raw = np.load(f"tmp/direct/{model}.npz")
    cuts = torch.tensor(np.stack([raw[f"motion/smooth/{k}"][:2] for k in cutoffs]))
    b = torch.tensor(raw["motion/smooth/128"])
    basis = torch.linalg.qr(b.T).Q
    n = 16 if model == "qwen" else 24
    masks = torch.from_numpy(np.load(OUT / "masks.npz")[str(n)]).float()
    qr = []
    for i in range(len(rows)):
        z = np.load(ROOT / model / f"{i}.npz")
        qr.append(decode(z["q"]).flatten(1))
    qr = torch.stack(qr)
    dq = qr[:, 1] - qr[:, 0]
    diff = torch.tensor(delta, dtype=torch.float32)
    frozen = diff @ b
    paired = []
    for t in np.unique(groups):
        ids = np.where(groups == t)[0]
        if len(ids) == 2:
            i, j = ids
            a = dq[i] - dq[j]
            u = frozen[i] - frozen[j]
            paired.append(
                dict(
                    pair=int(t),
                    cosine=cosine(a, u),
                    explained=1 - norm(a - u) / norm(a),
                )
            )
    per = []
    sha = hashlib.sha256((ROOT / "pilot.zip").read_bytes()).hexdigest()
    cache = json.loads((OUT / "cache.json").read_text())
    # Repacked ZIP files can differ in timestamps alone.
    if sha != cache["panel_sha256"]:
        with zipfile.ZipFile(ROOT / "pilot.zip") as z:
            if {
                k: hashlib.sha256(z.read(k)).hexdigest() for k in z.namelist()
            } == cache["members"]:
                sha = (
                    cache["panel_sha256"]
                    if json.loads(str(np.load(ROOT / model / "0.npz")["run"]))["panel"]
                    == cache["panel_sha256"]
                    else sha
                )
    gen = torch.Generator().manual_seed(seed)
    perm = torch.rand(b.shape[1] // 128, 128, generator=gen).argsort(1)
    signs = torch.randint(0, 2, perm.shape, generator=gen) * 2 - 1
    for i, row in enumerate(rows):
        z = np.load(ROOT / model / f"{i}.npz")
        run = json.loads(str(z["run"]))
        assert (
            run["panel"] == sha
            and run["scene"] == row["id"]
            and run["model"] == meta["models"][model]
        )
        k = decode(z["k"]) / 128**0.5
        q = qr[i]

        def field(u):
            return (
                torch.bmm(
                    u.reshape(len(u), len(k), -1, 128)
                    .permute(1, 0, 2, 3)
                    .flatten(1, 2),
                    k.mT,
                )
                .reshape(len(k), len(u), -1, n * n)
                .transpose(0, 1)
                .flatten(1, 2)
            )

        s = field(q)
        a = s.softmax(-1)
        t = torch.tensor(z["text"])
        mass = (s.logsumexp(-1) - t).sigmoid()
        torch.testing.assert_close(mass, torch.tensor(z["mass"]), atol=6e-6, rtol=2e-5)
        visual = mass[..., None] * a
        w = masks[i] / masks[i].sum(-1, keepdim=True)
        md = w[1] - w[0]
        ds = s[1] - s[0]
        natural = center(ds)

        def pref(change):
            return float((change.mean(0) * md).sum())

        def energies(u, f):
            x = center(f)
            return [
                norm(u),
                norm(x),
                float((a * (x - (a * x).sum(-1, keepdim=True)).square()).sum() / 2),
            ]

        parallel = basis @ (basis.T @ dq[i])
        ps = field(parallel[None])[0]
        energies_pair = [energies(parallel, ps), energies(dq[i] - parallel, ds - ps)]
        rnd = (frozen[i].reshape_as(signs).gather(1, perm) * signs).flatten()
        opts = dict(
            xy=diff[i, :2] @ b[:2],
            four=frozen[i],
            swap=diff[i, [1, 0, 3, 2]] @ b,
            random=rnd,
            shuffled=frozen[shuffled[i]],
            moments=torch.tensor(mom[i]).float() @ b,
        )
        alt = np.where(groups == groups[i])[0]
        if len(alt) == 2:
            opts["same_nouns"] = frozen[alt[alt != i][0]]
        denom = [
            norm(dq[i]),
            norm(natural),
            norm(a - a.flip(0)),
            norm(visual - visual.flip(0)),
        ]

        def predict(u, f):
            new = s + torch.stack([f, -f])
            p = new.softmax(-1)
            v = p * (new.logsumexp(-1) - t).sigmoid()[..., None]
            err = [
                norm(u - dq[i]),
                norm(center(f) - natural),
                norm(p - a.flip(0)),
                norm(v - visual.flip(0)),
            ]
            return dict(
                explained=1 - np.array(err) / denom,
                score_cos=cosine(center(f), natural),
                preference=pref(f),
                att_shift=pref(((p - a)[0] - (p - a)[1]) / 2),
            )

        results = {
            tag: predict(u, f)
            for (tag, u), f in zip(
                opts.items(), field(torch.stack(list(opts.values())))
            )
        }
        spectral = []
        for j in range(2):
            fields = center(field(cuts[:, j]))
            length = fields.flatten(1).norm(dim=1)
            equal = fields * (length[-1] / length)[:, None, None]
            sign = float(np.sign(delta[i, j]))
            spectral.append(
                [
                    dict(
                        cos=cosine(f, fields[-1]),
                        preference=sign * pref(f),
                        norm_ratio=float(m / length[-1]),
                    )
                    for f, m in zip(equal, length)
                ]
            )
        per.append(
            dict(
                run=run,
                tokens=z["tokens"].shape[1],
                support=bool((abs(pos[i]) <= 4).all()),
                axis=row["axis"],
                natural=pref(ds),
                energy=energies_pair,
                denom=denom,
                results=results,
                spectral=spectral,
            )
        )
        if i % 12 == 11:
            print(model, i + 1, flush=True)
    (OUT / f"{model}-trials.json").write_text(
        json.dumps(
            dict(
                seed=seed,
                shuffle=shuffled,
                columns=["query", "score", "conditional", "visual"],
                cutoffs=cutoffs,
                paired=paired,
                rows=per,
            ),
            default=lambda x: x.tolist(),
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    import sys

    torch.set_num_threads(4)
    for model in sys.argv[1:] or ["qwen", "llava"]:
        fit(model)
