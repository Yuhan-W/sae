"""Reconstruct natural visual scores and conditional attention at Laplace cutoffs."""

import numpy as np
import torch

from experiments.visual_binding.llava import common as ll

from . import qwen_laplace as qw
from .spatial_modes import decompose

OUT = qw.OUT.parent / "laplace-localization"
CUT = [1, 2, 4, 8, 12, 16, 32, 64, 128]
MODELS = ["Qwen2-VL", "LLaVA-1.5"]
PARTS = ["Shared", "Scene-specific", "Combined"]


def panel(model):
    sw = np.load(qw.CACHE / "switch.npz")
    p = sw["points"][:96]
    np.testing.assert_array_equal(
        p, [ll.META["rows"][f"B{i}"]["points"] for i in range(96)]
    )
    np.testing.assert_array_equal(
        sw["labels"][:96], [ll.META["rows"][f"B{i}"]["labels"] for i in range(96)]
    )
    assert (p.reshape(24, 4, 4, 2) == p[::4, None]).all()
    if model == MODELS[0]:
        z = np.load(qw.CACHE / "smooth-trained-fit.npz")
        q = qw.decode(sw["q"][:96])
        mass, text = sw["mass"][:96], sw["text_lse"][:96]
        raw = sw["k"][:96]

        def load(j):
            return torch.from_numpy(qw.decode(raw[4 * j : 4 * j + 4])).float()
    else:
        z = ll.load("moments0")
        data = ll.switches()
        mass, text = data["mass"], data["text"]
        q = data["q"].reshape(96, 4, 384, 1, 128)

        def load(j):
            return torch.from_numpy(ll.decode(ll.load(f"K{j:02d}")["k"]))

    g = z["G"].astype(float)
    _, b, _ = decompose(g, z["R"].astype(float))
    return (
        p,
        q.astype(float),
        load,
        b,
        b.transpose(0, 2, 1) @ g,
        [torch.from_numpy(z.reshape(96, 4, -1)) for z in (mass, text)],
    )


def analyze(model):
    p, q, load, b, proj, (mass, text) = panel(model)
    total = sum(load(j).sum(0) for j in range(24))
    n = total.shape[1]
    # Per image, cutoff, component, observable, prompt, patch.
    maps = np.empty((96, len(CUT), 3, 2, 4, n), np.float32)
    fixed = np.empty_like(maps[:, :, :, 0])
    error = mass_error = 0.0
    for j in range(24):
        keys = load(j)
        shared = (total - keys.sum(0)) / 92
        shared = shared.double()
        for u, k in enumerate(keys.double()):
            i = 4 * j + u
            x = q[i].transpose(1, 3, 0, 2).reshape(len(b), 128, -1)
            a = proj @ x
            w = np.stack([b[:, :, :r] @ a[:, :r] for r in CUT])
            np.testing.assert_allclose(w[-1], x, atol=1e-7)
            w = torch.from_numpy(w).permute(1, 0, 3, 2).flatten(1, 2)

            def score(f, w=w):
                s = torch.bmm(w, f.transpose(1, 2)) / 128**0.5
                return (
                    s.reshape(len(b), len(CUT), 4, -1, n)
                    .permute(1, 2, 0, 3, 4)
                    .flatten(2, 3)
                )

            h = score(shared)
            full = score(k)
            residual = score(k - shared)
            recovered = (full[-1].logsumexp(-1) - text[i]).sigmoid()
            mass_error = max(mass_error, float((recovered - mass[i]).abs().max()))
            torch.testing.assert_close(
                recovered, mass[i].double(), rtol=1e-3, atol=3e-5
            )
            base = full[-1].mean(0)
            error = max(error, float((full - h - residual).abs().max()))
            for l, s in enumerate((h, residual, full)):
                fixed[i, :, l] = (
                    (s - s.mean(1, keepdim=True) + base).softmax(-1).mean(2).numpy()
                )
                logits = s.mean(2)
                maps[i, :, l, 0] = (logits - logits.mean(-1, keepdim=True)).numpy()
                maps[i, :, l, 1] = s.softmax(-1).mean(2).numpy()
        if j % 6 == 5:
            print(model, j + 1, error, flush=True)
    assert error < 1e-8
    np.testing.assert_allclose(
        maps[:, :, 2, 0], maps[:, :, 0, 0] + maps[:, :, 1, 0], atol=1e-5
    )
    np.testing.assert_allclose(maps[:, :, :, 1].sum(-1), 1, atol=1e-6)
    np.testing.assert_allclose(fixed[:, -1, 2], maps[:, -1, 2, 1], atol=1e-7)
    np.savez(
        OUT / f"{model}.npz",
        points=p,
        cutoffs=CUT,
        maps=maps,
        fixed=fixed,
        max_error=error,
        mass_error=mass_error,
    )


if __name__ == "__main__":
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True, parents=True)
    for model in MODELS:
        analyze(model)
