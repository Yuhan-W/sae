"""Keys as a filter: energy of query changes by key gain rank, before and after the keys.

Within each head, order the 128 eigenvectors of the held-out operator G by decreasing eigenvalue.
A change u has input energy (v_j'u)^2 and score energy l_j (v_j'u)^2 at rank j. Energies are summed over
heads and the four fitted motion directions. The control is the expectation over isotropic directions
with the same energy in every head. Used by prepare_data.py.
"""

import numpy as np

from experiments.visual_binding.llava.common import FIT, decode, load, motion, phi

QWEN = "output/binding_circuit/functional-geometry/"
FILES = [QWEN + "paired-trained.npz", QWEN + "smooth-trained-test.npz", "tmp/llava/moments1.npz", "tmp/llava/moments2.npz"]


def qwen():
    q = decode(np.load(FILES[0])["q"].view(np.uint16))[FIT].astype(float).mean(0)  # 81, 48 key groups, 7, 128
    return np.einsum("pi,pghd->ighd", phi / 81, q), np.load(FILES[1])["G"].astype(float)


def llava():
    a, c = load("moments1"), load("moments2")
    return np.asarray(motion(), float).reshape(4, 384, 1, 128), (a["G"].astype(float) + c["G"]) / 2


def spectrum(model):
    b, g = dict(qwen=qwen, llava=llava)[model]()
    l, v = np.linalg.eigh(g)
    l, v = l[:, ::-1], v[:, :, ::-1]
    raw = (np.einsum("ighd,gdj->ighj", b, v, optimize=True) ** 2).sum((0, 2))  # groups, ranks
    out, energy = raw * l, raw.sum(1)
    base = (energy[:, None] * l).sum(0) / 128  # isotropic score energy by rank
    return dict(
        input=raw.sum(0) / raw.sum(), output=out.sum(0) / out.sum(),
        filter=base / base.mean(), random=base / base.sum(), gain=out.sum() / base.sum())


if __name__ == "__main__":
    for m in ("qwen", "llava"):
        s = spectrum(m)
        print(m, "gain", s["gain"])
        for k in ("input", "output", "filter", "random"):
            print("  ", k, s[k][[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 23, 31, 63, 127]].round(4), "first 8:", s[k][:8].sum().round(3))
