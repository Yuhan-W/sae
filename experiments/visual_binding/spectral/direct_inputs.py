"""Freeze image panels and head-preserving projections locally, before scoring edits."""

import io
import json
import zipfile
from pathlib import Path

import numpy as np

from ..llava import common as ll
from ..llava.collect import MODEL, REV
from ..prefetch import DEFAULT_MODEL, DEFAULT_REVISION
from ..steering import spatial_axes as axes
from ..steering import spatial_axes_generalization as gen
from .basis_intervention import features, scene
from .smooth_keys import CACHE, decode
from .spatial_modes import FIT, WIDTHS, decompose, phi

ROOT = Path("tmp/direct")
OUT = Path("experiments/visual_binding/results/direct-spectrum")
MODELS = {"qwen": [DEFAULT_MODEL, DEFAULT_REVISION], "llava": [MODEL, REV]}


def bases(model):
    if model == "qwen":
        z = np.load(CACHE / "smooth-trained-fit.npz")
        a = np.load(CACHE / "paired-trained.npz")
        b = phi.T @ decode(a["q"][FIT]).mean(0).reshape(81, -1) / 81
        sw = np.load(CACHE / "switch.npz")
        p = sw["points"][:96].astype(int)
        x = phi[(p + 4) @ [1, 9]]
        y = decode(sw["q"][:96]).reshape(96, 4, -1)
    else:
        z = ll.load("moments0")
        b = ll.motion()
        sw = ll.switches()
        x, y = sw["x"], sw["q"].astype(float)
    ref = ll.fit(ll.center(x), ll.center(y))
    g = z["G"].astype(float)
    _, v, u = decompose(g, z["R"].astype(float))
    data = {}
    prior = json.loads(
        (
            (ll.OUT if model == "llava" else OUT.parent / "qwen2-laplace")
            / "laplace.json"
        ).read_text()
    )
    for name, basis in [("motion", b), ("referent", ref)]:
        q = basis.T.reshape(len(g), -1, 128, 4)
        for order, modes in [("smooth", v), ("gain", u)]:
            coeff = (modes.transpose(0, 2, 1) @ g)[:, None] @ q
            energy = (coeff**2).sum((0, 1))
            key = "share" if order == "smooth" else "gain_share"
            np.testing.assert_allclose(
                energy / energy.sum(0), prior[name][key], atol=1e-8
            )
            for d in WIDTHS:
                trunc = (modes[:, None, :, :d] @ coeff[:, :, :d]).reshape(-1, 4).T
                if d == 128:
                    np.testing.assert_allclose(trunc, basis, atol=1e-7)
                    trunc = basis
                data[f"{name}/{order}/{d}"] = trunc.astype("f")
    np.savez(ROOT / f"{model}.npz", **data)


def panels():
    rows = {}
    with zipfile.ZipFile(
        ROOT / "images.zip", "w", compression=zipfile.ZIP_DEFLATED
    ) as f:

        def add(key, im, **row):
            b = io.BytesIO()
            im.save(b, format="PNG")
            f.writestr(key, b.getvalue())
            rows[key] = row

        for split, count in (("cal", 24), ("axis", 48), ("corners", 48), ("angle", 48)):
            for i in range(count):
                idx = (1800 if split == "cal" else 1824) + i
                layout = split if split in ["corners", "angle"] else "cardinal"
                im, ps, row = scene(idx, layout)
                pos = features(np.asarray(row["pos"]) / 28)
                add(
                    f"{split}-{i}",
                    im,
                    prompts=ps[:1],
                    delta=(pos[1:] - pos[0]).tolist(),
                    **row,
                )
        for split, number, count in [
            ("train", 0, 24),
            ("valid", 1, 8),
            ("test", 2, 24),
        ] + [(c, 3, 24) for c in gen.COHORTS]:
            for i in range(count):
                if number == 3:
                    slots = gen.layout(i, split)
                    objects, bg = gen.scene(i)
                else:
                    slots, objects, bg = axes.scene(i, number)
                for rot in range(4 if number == 0 else 1):
                    objs = objects[rot:] + objects[:rot]
                    im, _ = axes.render_grid(slots, objs, bg)
                    n = 3 if number < 2 else 4
                    add(
                        f"{split}-{i}-{rot}",
                        im,
                        pos=slots,
                        objects=objs,
                        labels=[axes.COLORS_LIST.index(o["color"]) for o in objs],
                        prompts=axes.questions(slots[:n], objs[:n], "shape"),
                        position=axes.questions(slots[:n], objs[:n], "position"),
                    )
        f.writestr(
            "meta.json",
            json.dumps(
                dict(
                    rows=rows,
                    colors=axes.COLORS_LIST,
                    models=MODELS,
                    seed=axes.SEED,
                    scales=axes.SCALES,
                )
            ),
        )


if __name__ == "__main__":
    ROOT.mkdir(parents=True, exist_ok=True)
    panels()
    for name in MODELS:
        bases(name)
