"""Internal check that overview scene 00 is typical of the 12 scenes. Not a headline result."""

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from experiments.visual_binding.transfer.overview_collect import ROOT, SHAPES, STAGE

EDITS = ("motion", "exchange", "random", "interchange")


def coverage(name, side):
    """Fraction of each visual token covered by each silhouette."""
    grids = []
    for item in json.loads((ROOT / f"{name}.json").read_text())["objects"]:
        mask = Image.new("L", (side * 32, side * 32))
        ImageDraw.Draw(mask).polygon([tuple(np.array(p) * side * 32 / 448) for p in item["silhouette"]], fill=1)
        grids.append(np.asarray(mask, float).reshape(side, 32, side, 32).mean((1, 3)).ravel())
    return np.array(grids)


def softmax(x):
    x = np.exp(x - x.max(-1, keepdims=True))
    return x / x.sum(-1, keepdims=True)


def summarize(model, root):
    data = np.load(root / f"{model}.npz")
    meta = json.loads(str(data["run"]))
    rows = []
    for name in sorted({k.split("/")[0] for k in data.files} - {"run"}):
        spec = json.loads((ROOT / f"{name}.json").read_text())["objects"]
        labels = np.array([meta["colors"].index(o["color"]) for o in spec])
        get = lambda k: data[f"{name}/{k}"].astype(float)
        scores, fields, attention = get("scores"), get("fields"), get("attention")
        cover = coverage(name, int(round(scores.shape[-1] ** 0.5)))
        share = lambda a: (cover @ a.reshape(-1, a.shape[-1]).mean(0)) / a.reshape(-1, a.shape[-1]).mean(0).sum()
        centered = lambda x: x - x.mean(-1, keepdims=True)
        staged = np.array(json.loads(STAGED)[name]["delta"])
        real = centered(scores[1:] - scores[0])
        pred = centered(np.einsum("tf,fbhn->tbhn", staged, fields))
        pooled = [np.corrcoef(a.sum((0, 1)), b.sum((0, 1)))[0, 1] for a, b in zip(real, pred)]
        explained = [1 - ((a - b) ** 2).sum() / (a**2).sum() for a, b in zip(real, pred)]
        logits = get("logits").reshape(4, 3, 6)
        replayed = attention.sum(-1).mean()
        rows.append(dict(
            scene=name,
            native=(get("native").argmax(1) == labels).tolist(),
            hits={e: (logits[i].argmax(1) == labels[1:]).tolist() for i, e in enumerate(EDITS)},
            answers={e: [meta["colors"][j] for j in logits[i].argmax(1)] for i, e in enumerate(EDITS)},
            native_share=[share(attention[i])[i] for i in range(4)],
            start_pyramid_share=share(attention[0])[3],
            steered_share={e: share(get("steered")[3 * i + 2])[3] for i, e in enumerate(EDITS[:3])},
            field_correlation=pooled, explained=explained, visual_mass=replayed))
    return meta, rows


if __name__ == "__main__":
    import zipfile

    STAGED = json.dumps(json.loads(zipfile.ZipFile(STAGE / "scenes.zip").read("meta.json"))["rows"])
    root = STAGE if "--smoke" in sys.argv else ROOT
    result = {}
    for model in ("qwen", "llava"):
        meta, rows = summarize(model, root)
        result[model] = dict(run=meta, scenes=rows)
        print("\n", model, "replay error", meta["replay_error"])
        for r in rows:
            print(r["scene"], "native", sum(r["native"]), "edit", {k: "".join(".x"[h] for h in v) for k, v in r["hits"].items()},
                  "pyramid share %.3f>%.3f (exch %.3f rand %.3f) asked %.3f" % (r["start_pyramid_share"], *r["steered_share"].values(), r["native_share"][3]),
                  "corr", np.round(r["field_correlation"], 2), "expl", np.round(r["explained"], 2), r["answers"]["motion"])
    if "--smoke" not in sys.argv:
        (ROOT / "check.json").write_text(json.dumps(result, indent=2) + "\n")
