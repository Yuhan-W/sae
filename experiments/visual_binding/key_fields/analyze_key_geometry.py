"""Cross-scene spatial structure of visual keys, using archived CPU tensors."""

import hashlib
import json
from pathlib import Path
import torch
import numpy as np
from experiments.visual_binding.steering.competition_audit import ROOT, TOTAL, SEED

RESULTS = Path(__file__).parents[1] / "results"
OUT = RESULTS / "2026-12-14-key-geometry"


def extract(i, hashes):
    path = ROOT / f"group-{i}.npz"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == hashes[path.name]
    with np.load(path) as z:
        meta = json.loads(str(z["meta"]))
        sl = slice(meta["start"], meta["end"])
        k = (
            torch.from_numpy(z["k"])
            .view(torch.bfloat16)[:, :, sl]
            .reshape(8, 12, 256, 4, 128)
            .transpose(2, 3)
        )
        q = torch.from_numpy(z["q"]).view(torch.bfloat16).reshape(8, 12, 4, 7, 128)

        def rotate(t, pos):
            def table(name):
                parts = torch.from_numpy(z[name])[:, 0, pos].bfloat16().split([16, 24, 24] * 2, -1)
                return torch.cat([v[j % 3] for j, v in enumerate(parts)], -1)

            return t * table("cos") + torch.cat((-t[..., 64:], t[..., :64]), -1) * table("sin")

        qr = rotate(q, slice(-1, None)).float()
        kr = rotate(k, sl).float()
        scores = (qr @ kr.transpose(-1, -2) / 128**0.5).reshape(8, 12, 28, 256)
        torch.testing.assert_close(scores, torch.tensor(z["scores"]), atol=0.002, rtol=0.0003)
        w = torch.tensor(z["masks"][:, 2], dtype=torch.float32)
        w = w / w.sum(-1, keepdim=True)

        def pool(keys):
            return (w[:, None, None, None, :] @ keys).squeeze(-2).reshape(8, 48, 128).numpy()

        return dict(
            xy=np.array(meta["moving"]),
            q=qr.reshape(8, 48, 7, 128).numpy(),
            pre=pool(k.float()),
            post=pool(kr),
            grid_pre=k.float().mean(0).numpy().reshape(48, 256, 128),
            grid_post=kr.mean(0).numpy().reshape(48, 256, 128),
        )


def collect():
    torch.set_num_threads(3)
    hashes = json.loads((RESULTS / "2026-12-14-competition-audit/metrics.json").read_text())["hashes"]
    rows = [extract(i, hashes) for i in range(TOTAL)]
    cache = ROOT.parent / "key-geometry"
    cache.mkdir(exist_ok=True)
    np.savez(cache / "features.npz", **{key: np.stack([r[key] for r in rows]) for key in rows[0]})


def center(x):
    return torch.cat([v - v.mean(1, keepdim=True) for v in x.split([5, 3], 1)], 1)


def evaluate(z, key):
    grid = key.startswith("grid")
    k = torch.tensor(z[key], dtype=torch.float64)
    if grid:
        y, x = torch.meshgrid(torch.arange(16), torch.arange(16), indexing="ij")
        coords = torch.stack([x, y], -1).reshape(-1, 2).double() - 7.5
    else:
        k = center(k)
        xy = center(torch.tensor(z["xy"], dtype=torch.float64))
        q = torch.tensor(z["q"], dtype=torch.float64).transpose(1, 2)
    totals = {}
    for fold in range(4):
        test = torch.arange(TOTAL) // 12 == fold
        if grid:

            def data(mask):
                v = k[mask].mean(0)
                return coords, v - v.mean(1, keepdim=True)

        else:

            def data(mask):
                return xy[mask].flatten(0, 1), k[mask].flatten(0, 1).transpose(0, 1)

        x, a = data(~test)
        y, b = data(test)

        def record(name, truth, pred):
            err = (truth - pred).square().sum((-2, -1))
            denom = truth.square().sum((-2, -1)).expand_as(err)
            totals[name] = totals.get(name, 0) + torch.stack([err, denom])

        coeff = torch.linalg.pinv(x) @ a
        record("xy_fit", b, y @ coeff)
        plane = torch.linalg.qr(coeff.mT).Q
        train = a @ plane
        record("decode_plane", y, (b @ plane) @ (torch.linalg.pinv(train) @ x))
        cov = a.mT @ a
        val, vec = torch.linalg.eigh(cov)
        decoder = torch.linalg.solve(cov + 0.001 * val[:, -1, None, None] * torch.eye(128), a.mT @ x)
        record("decode_ridge", y, b @ decoder)

        def project(label, basis):
            approx = (b @ basis) @ basis.mT
            record(label, b, approx)
            if key == "post":

                def score(v):
                    v = v.reshape(48, -1, 8, 128).transpose(0, 1)
                    # Fix each native query across all keys in its own shape block.
                    return torch.cat(
                        [
                            (q[test][:, :, s].flatten(2, 3) @ v[:, :, s].mT).transpose(0, 1).flatten(1)
                            for s in (slice(0, 5), slice(5, 8))
                        ],
                        1,
                    ).unsqueeze(-1)

                record("score_" + label, score(b), score(approx))

        project("decoder_plane", torch.linalg.qr(decoder).Q)
        project("xy_plane", plane)
        if not grid:
            tri = a.reshape(48, -1, 8, 128)[:, :, :5].flatten(1, 2)
            sq = b.reshape(48, -1, 8, 128)[:, :, 5:].flatten(1, 2)
            gram = tri.mT @ tri
            reg = 0.001 * torch.linalg.eigvalsh(gram)[:, -1, None, None] * torch.eye(128)
            tr = xy[~test][:, :5]
            target = xy[test][:, 5:].flatten(0, 1)
            rng = torch.Generator().manual_seed(SEED + fold)
            shuffled = tr[torch.arange(len(tr))[:, None], torch.rand(len(tr), 5, generator=rng).argsort(1)]
            for label, coords in [("transfer", tr), ("shuffled_transfer", shuffled)]:
                fit = torch.linalg.solve(gram + reg, tri.mT @ coords.flatten(0, 1))
                record(label, target, sq @ fit)
        for r in (2, 4, 8, 16, 32):
            project(f"pc{r}", vec[:, :, -r:])
    return {name: (1 - e / d).tolist() for name, (e, d) in totals.items()}


def analyze():
    torch.set_num_threads(3)
    with np.load(ROOT.parent / "key-geometry/features.npz") as z:
        report = {k: evaluate(z, k) for k in ("pre", "post", "grid_pre", "grid_post")}
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "metrics.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    for k, d in report.items():
        print(k, {name: round(float(np.median(v)), 3) for name, v in d.items()})


if __name__ == "__main__":
    collect()
    analyze()
