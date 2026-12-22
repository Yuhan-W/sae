"""Reuse the Qwen movement and fixed-image scenes without remote rendering."""

import io
import json
import zipfile
from itertools import islice
from pathlib import Path

import numpy as np
from PIL import Image

from experiments.visual_binding.geometry.functional_geometry import FIT, IDS, P, dw, f
from experiments.visual_binding.geometry.referent_switch import scenes

CACHE = Path("tmp/llava")
OUT = Path("experiments/visual_binding/results/llava-ab")


def main():
    CACHE.mkdir(exist_ok=True, parents=True)
    rows = {}
    with zipfile.ZipFile(
        CACHE / "panels.zip", "w", compression=zipfile.ZIP_DEFLATED
    ) as z:

        def add(name, image, questions, points, objects):
            b = io.BytesIO()
            image.save(b, "PNG")
            z.writestr(name, b.getvalue())
            rows[name] = dict(
                questions=questions,
                points=np.asarray(points).tolist(),
                labels=[f.COLORS_LIST.index(o["color"]) for o in objects],
                shapes=[str(o["shape"]) for o in objects],
            )

        masks = []
        for j, i in enumerate(IDS):
            obj = f.receiver_scene(i, dw.SEED)[1][0]
            weights = []
            for l, (x, y) in enumerate(P):
                im, qs, _ = dw.image(i, x, y, 1)
                add(f"A{j}_{l}", im, qs, [(x, y)], [obj])
                m = Image.new("L", im.size)
                m.paste(
                    f.object_mask(obj["shape"], 0, 448, 0.047),
                    (112 + int(28 * x), int(28 * y)),
                )
                # 448 * 3 is divisible by 24. Area weights before CLIP resizing.
                a = np.asarray(m.resize((1344, 1344), Image.Resampling.NEAREST))
                w = a.reshape(24, 56, 24, 56).sum((1, 3)).ravel()
                weights.append(w / w.sum())
            masks.append(weights)
        for j, (im, qs, _, p, objs) in enumerate(islice(scenes(), 96)):
            add(f"B{j}", im, qs, p, objs)
        meta = dict(
            rows=rows,
            colors=f.COLORS_LIST,
            assignments=list(map(int, IDS)),
            fit=FIT.tolist(),
        )
        z.writestr("meta.json", json.dumps(meta))
        b = io.BytesIO()
        np.save(b, np.array(masks, dtype=np.float32))
        z.writestr("weights.npy", b.getvalue())


if __name__ == "__main__":
    main()
