"""Render signed score changes on the actual padded model inputs."""

import base64
import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import torch

from . import joint as j

root = j.sp.ROOT
out = root / "overlays"
models = {"qwen": "Qwen2-VL", "llava": "LLaVA-1.5"}


def compute():
    torch.set_num_threads(4)
    for key, model in models.items():
        grams, _, _ = j.photo_fields(key)
        q, *_ = j.jm.inputs(model)
        q = q.reshape(24, 81, -1).astype(float, copy=False)
        q -= q.mean(1, keepdims=True)
        x = q[j.jm.ll.FIT].reshape(648, -1)
        assert (
            hashlib.sha256(x.tobytes()).hexdigest()
            == json.loads((j.OUT / f"{key}.json").read_text())["query_sha"]
        )
        _, u, gu = j.jm.fit(x, grams.mean(0))
        ref = np.load(j.jm.OUT / f"{model}.npz")["directions"]
        u *= np.sign((ref * gu).sum(1))[:, None]
        b = np.load(f"tmp/direct/{key}.npz")["motion/smooth/128"]
        directions = np.vstack([b, u[:4]])
        heads = directions.shape[1] // 128
        fields = []
        for i in range(48):
            k = j.sp.decode(np.load(root / key / f"{i}.npz")["k"]).numpy() / 128**0.5
            k -= k.mean(1, keepdims=True)
            fields.append(j.field(directions, k) / heads)
        fields = np.stack(fields)
        np.testing.assert_allclose(
            fields[:, 4:].mean(0) * heads,
            np.load(j.OUT / f"{key}.npz")["photo_photo"][:4],
            atol=1e-6,
        )
        np.testing.assert_allclose(fields.mean((-1, -2)), 0, atol=2e-6)
        np.save(out / f"{key}.npy", fields)
        print(key, np.percentile(abs(fields), 98, axis=(0, 2, 3)), flush=True)


def correlations(rows, four):
    """Pearson correlations inside the unpadded photograph, by patch center."""
    a = four
    n = a.shape[-1]
    y, x = (np.indices((n, n)) + 0.5) / n
    g = np.stack([x, y, x * x - x, y * y - y])
    r = []
    for row, f in zip(rows.values(), a):
        w, h = row["wh"]
        l = max(w, h)
        u, v = row["pad"]
        mask = (x * l >= u) & (x * l < u + w) & (y * l >= v) & (y * l < v + h)
        r.append([np.corrcoef(s[mask], t[mask])[0, 1] for s, t in zip(f, g)])
    return np.asarray(r)


def render():
    rows = json.loads((j.sp.OUT / "panels.json").read_text())["rows"]
    with zipfile.ZipFile(root / "pilot.zip") as z:
        photos = [base64.b64encode(z.read(str(i))).decode() for i in range(48)]
    payload = []
    for key, title in models.items():
        f = np.load(out / f"{key}.npy")
        corr = correlations(rows, f[:, :4])
        np.savetxt(
            out / f"{key}-correlations.csv",
            corr,
            delimiter=",",
            header="x,y,x2,y2",
            comments="",
        )
        print(key, np.median(corr, axis=0))
        levels = np.percentile(abs(f), 98, axis=(0, 2, 3))
        payload.append(
            {
                "name": title,
                "side": f.shape[-1],
                "levels": levels.tolist(),
                "values": f.reshape(48, 8, -1).round(8).tolist(),
            }
        )
    meta = [
        f"{int(i):02d}   ·   {' / '.join(r['names'])}   ·   COCO {r['id']}"
        for i, r in rows.items()
    ]
    page = Path(__file__).with_name("overlay.html").read_text()
    (out / "index.html").write_text(
        page.replace(
            "/*DATA*/", json.dumps([photos, meta, payload], separators=(",", ":"))
        )
    )


if __name__ == "__main__":
    import sys

    out.mkdir(exist_ok=True)
    if "--render-only" not in sys.argv:
        compute()
    render()
