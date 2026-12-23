"""Decompose frozen prediction on COCO, with leave-one-photo-out mean keys."""

import json
from math import comb

import numpy as np
import torch

from .analyze import OUT, ROOT, center, decode, delta


def run(key):
    b = torch.tensor(np.load(f"tmp/direct/{key}.npz")["motion/smooth/128"]).float()

    def load(i):
        return np.load(ROOT / key / f"{i}.npz")

    def keys(z):
        return decode(z["k"]) / 128**0.5

    mean = sum(keys(load(i)).double() for i in range(len(delta))) / len(delta)

    def field(q, k):
        return center(
            torch.bmm(
                q.reshape(len(q), len(k), -1, 128).transpose(0, 1).flatten(1, 2), k.mT
            )
            .reshape(len(k), len(q), -1, k.size(1))
            .transpose(0, 1)
            .flatten(1, 2)
        )

    def energy(x):
        return x.double().square().sum((-1, -2))

    shared = energy(field(b.double(), mean))
    den = []
    rows = []
    ref = json.loads((OUT / f"{key}-trials.json").read_text())["rows"]
    for i in range(len(delta)):
        z = load(i)
        k = keys(z)
        q = decode(z["q"]).flatten(1)
        s = field(q, k)
        target = s[1] - s[0]
        a = s.softmax(-1)
        f = field(b, k)
        den.append(energy(f))
        d = torch.tensor(delta[i]).float()
        pred = d @ b
        res = q[1] - q[0] - pred
        u = torch.stack([pred, res])
        common = field(u, ((len(delta) * mean - k) / (len(delta) - 1)).float())
        varying = field(u, k) - common
        parts = torch.stack([common[0], varying[0], common[1], varying[1]])
        vals = []
        for mask in range(16):
            x = sum(
                (parts[j] for j in range(4) if mask >> j & 1), torch.zeros_like(target)
            )
            p = (s + torch.stack([x, -x])).softmax(-1)
            vals.append(
                [
                    1 - energy(target - x) / energy(target),
                    1 - energy(p - a.flip(0)).sum() / energy(a - a.flip(0)).sum(),
                ]
            )
        vals = np.array(vals)
        np.testing.assert_allclose(
            vals[3], ref[i]["results"]["four"]["explained"][1:3], atol=3e-5
        )
        np.testing.assert_allclose(vals[15], 1, atol=1e-6)
        allocation = []
        for j in range(4):
            allocation.append(
                sum(
                    (vals[m + (1 << j)] - vals[m]) / (4 * comb(3, m.bit_count()))
                    for m in range(16)
                    if not m >> j & 1
                )
            )
        np.testing.assert_allclose(np.sum(allocation, 0), 1, atol=1e-6)
        mat = f.double().flatten(1)
        coef = torch.linalg.solve(mat @ mat.T, mat @ target.flatten().double())
        oracle = 1 - (coef @ mat - target.flatten()).square().sum() / energy(target)
        rows.append(
            {
                "values": vals,
                "allocation": np.array(allocation),
                "oracle": oracle.item(),
            }
        )
    r = {"shared_fraction": (shared / torch.stack(den).mean(0)).numpy(), "rows": rows}
    (OUT / f"{key}-attribution.json").write_text(
        json.dumps(r, default=lambda x: x.tolist(), allow_nan=False) + "\n"
    )
    v = np.mean([x["values"] for x in rows], 0)
    print(
        key,
        r["shared_fraction"],
        v[[1, 2, 3, 12]],
        v[3] - v[1] - v[2],
        np.mean([x["allocation"] for x in rows], 0),
        np.mean([x["oracle"] for x in rows]),
        flush=True,
    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    for key in ["qwen", "llava"]:
        run(key)
