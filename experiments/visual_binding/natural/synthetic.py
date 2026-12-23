"""Match the photo projection to a frozen Motion projection on synthetic switches."""

import json

import numpy as np
import torch

from ..llava import common as ll
from ..llava.switch import dst, project, src, summarize, tensor
from .spectrum import OUT


def compare():
    archived = json.loads((OUT.parent / "spectral-filter/orthogonal.json").read_text())[
        "mov"
    ]
    qwen = [archived["values"][3][0], *archived["values"][2][1:3]]
    b = ll.motion()
    np.testing.assert_allclose(
        b, np.load("tmp/direct/llava.npz")["motion/smooth/128"], atol=1e-6
    )
    data = ll.switches()
    energy = []
    for j in range(24):
        keys = ll.load(f"K{j:02d}")["k"]
        for l in range(4):
            i = 4 * j + l
            q = data["q"][i]
            p = project(q - q.mean(0), b)
            k = tensor(ll.decode(keys[l])) / 128**0.5

            def field(u):
                return (tensor(u).reshape(4, -1, 128).transpose(0, 1) @ k.mT).transpose(
                    0, 1
                )

            s = field(q)
            ps = field(p)
            pi = s[src].softmax(-1)

            def stat(u, v):
                dq = tensor(u)[dst] - tensor(u)[src]
                ds = v[dst] - v[src]
                return [
                    dq.square().sum().item(),
                    (ds - ds.mean(-1, keepdim=True)).square().sum().item(),
                    (pi * (ds - (pi * ds).sum(-1, keepdim=True)).square()).sum().item(),
                ]

            energy.append([stat(p, ps), stat(q - p, s - ps), stat(q, s)])
    result = dict(
        columns=["fraction", "score_gain", "fisher_gain"],
        qwen=qwen,
        llava=summarize(np.array(energy))["pooled"][:3],
    )
    print(result)
    (OUT / "synthetic.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(4)
    compare()
