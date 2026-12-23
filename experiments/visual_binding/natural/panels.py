"""Select disjoint category-matched COCO val2017 pairs before model scoring."""

import collections
import hashlib
import io
import itertools
import json
import random
import subprocess
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pycocotools import mask as coco
from tokenizers import Tokenizer

ROOT = Path("tmp/natural")
OUT = Path("experiments/visual_binding/results/natural-pilot")
SEED = 20261231
PROMPT = "What color is the {}? Answer with one word."


def digest(x):
    return hashlib.sha256(x).hexdigest()


def mask(a, h, w):
    return coco.decode(coco.merge(coco.frPyObjects(a["segmentation"], h, w))).astype(
        bool
    )


def candidates(data, models):
    tok = [
        Tokenizer.from_file(
            str(
                Path.home()
                / ".cache/huggingface/hub/models--Qwen--Qwen2-VL-7B-Instruct/snapshots"
                / models["qwen"][1]
                / "tokenizer.json"
            )
        ),
        Tokenizer.from_file(str(ROOT / "tok/tokenizer.json")),
    ]
    names = {c["id"]: c["name"] for c in data["categories"]}
    ids = {
        n: tuple(len(t.encode(PROMPT.format(n)).ids) for t in tok)
        for n in names.values()
    }
    ann = collections.defaultdict(list)
    for a in data["annotations"]:
        ann[a["image_id"]].append(a)
    pairs = collections.defaultdict(list)
    for im in data["images"]:
        w, h = im["width"], im["height"]
        if min(w, h) / max(w, h) < 0.62:
            continue
        count = collections.Counter(a["category_id"] for a in ann[im["id"]])
        objs = {}
        for a in ann[im["id"]]:
            n = names[a["category_id"]]
            if (
                a["iscrowd"]
                or count[a["category_id"]] != 1
                or n == "person"
                or not 0.012 <= a["area"] / max(w, h) ** 2 <= 0.33
            ):
                continue
            m = mask(a, h, w)
            y, x = np.nonzero(m)
            pos = (
                16
                * (np.array([x.mean(), y.mean()]) + 0.5 - np.array([w, h]) / 2)
                / max(w, h)
            )
            objs[n] = (pos, m, a["id"])
        for i, j in itertools.combinations(sorted(objs), 2):
            if ids[i] != ids[j]:
                continue
            p, a, u = objs[i]
            q, b, v = objs[j]
            d = q - p
            if (a & b).sum() > 0.08 * min(a.sum(), b.sum()) or np.linalg.norm(d) < 3:
                continue
            axis = int(np.abs(d).argmax())
            pairs[i, j].append(
                dict(
                    id=im["id"],
                    anns=[u, v],
                    axis=axis,
                    delta=d.tolist(),
                    support=bool(np.max(np.abs([p, q])) <= 4),
                )
            )
    return pairs


def select(data, models):
    pairs = candidates(data, models)
    rng = random.Random(SEED)
    pool = []
    for names, rows in pairs.items():
        for a, b in itertools.combinations(rows, 2):
            x, y = np.array(a["delta"]), np.array(b["delta"])
            if a["axis"] != b["axis"] or x @ y > -0.6 * np.linalg.norm(
                x
            ) * np.linalg.norm(y):
                continue
            pool.append((names, a, b))
    print("eligible matched pairs", len(pool), len(set(x[0] for x in pool)))

    rng.shuffle(pool)
    pool.sort(key=lambda t: -(int(t[1]["support"]) + int(t[2]["support"])))
    used = set()
    chosen = []
    for target in [1, 0]:
        for n, a, b in pool:
            if a["axis"] != target or sum(c[1]["axis"] == target for c in chosen) >= 12:
                continue
            if (
                a["id"] in used
                or b["id"] in used
                or any(c[0] == n and c[1]["axis"] == target for c in chosen)
            ):
                continue
            chosen.append((n, a, b))
            used.update([a["id"], b["id"]])
    selected = [
        dict(r, names=n, pair=i) for i, (n, a, b) in enumerate(chosen) for r in (a, b)
    ]
    singles = [(n, r) for n, rows in pairs.items() for r in rows if r["axis"] == 1]
    rng.shuffle(singles)
    singles.sort(key=lambda t: not t[1]["support"])
    for n, r in singles:
        if len(selected) == 48:
            break
        if r["id"] in used or any(
            t["names"] == n and t["pair"] is None for t in selected
        ):
            continue
        selected.append(dict(r, names=n, pair=None))
        used.add(r["id"])
    assert len(selected) == len(used) == 48 and sum(t["axis"] for t in selected) == 24
    print("pairs", len(chosen), "in support", sum(r["support"] for r in selected))
    return selected


def download(i, root=ROOT, split="val2017"):

    path = root / "images" / f"{i:012d}.jpg"
    if not path.exists():
        raw = subprocess.check_output(
            [
                "curl",
                "-fsSL",
                "--retry",
                "3",
                "--max-time",
                "40",
                f"https://s3.amazonaws.com/images.cocodataset.org/{split}/" + path.name,
            ]
        )
        Image.open(io.BytesIO(raw)).verify()
        path.write_bytes(raw)
    return path


def build(data, base, chosen, ROOT=ROOT, OUT=OUT, download=download):
    (ROOT / "selection.json").write_text(json.dumps(chosen))
    with ThreadPoolExecutor(6) as ex:
        list(ex.map(download, [r["id"] for r in chosen]))

    OUT.mkdir(exist_ok=True)
    images = {im["id"]: im for im in data["images"]}
    anns = {a["id"]: a for a in data["annotations"]}
    meta = dict(
        seed=SEED,
        models=base["models"],
        colors=base["colors"],
        rows={},
        annotations_sha=digest((ROOT / "instances.json").read_bytes()),
    )
    weights = {16: [], 24: []}
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as z:
        sheet = Image.new("RGB", (6 * 201, ((len(chosen) + 5) // 6) * 226), "white")
        try:
            font = ImageFont.truetype(
                "/System/Library/Fonts/Supplemental/Arial.ttf", 14
            )
        except OSError:
            font = ImageFont.load_default(size=14)
        for i, r in enumerate(chosen):
            raw = download(r["id"]).read_bytes()
            im = Image.open(io.BytesIO(raw)).convert("RGB")
            w, h = im.size
            assert (w, h) == (images[r["id"]]["width"], images[r["id"]]["height"])
            side = max(w, h)
            dx, dy = (side - w) // 2, (side - h) // 2
            square = Image.new("RGB", (side, side), (128, 128, 128))
            square.paste(im, (dx, dy))
            square = square.resize((448, 448), Image.Resampling.LANCZOS)
            buf = io.BytesIO()
            square.save(buf, "PNG")
            z.writestr(str(i), buf.getvalue())
            points = []
            moments = []
            ms = []
            for u in r["anns"]:
                m = mask(anns[u], h, w)
                y, x = np.nonzero(m)
                xy = 16 * (np.stack([x + dx, y + dy], 1) + 0.5) / side - 8
                points.append(xy.mean(0).tolist())
                moments.append((xy**2).mean(0).tolist())
                canvas = Image.new("L", (side, side))
                canvas.paste(Image.fromarray(m.astype("uint8")), (dx, dy))
                ms.append(
                    np.asarray(
                        canvas.resize((1344, 1344), Image.Resampling.NEAREST), float
                    )
                )
            for n in weights:
                weights[n].append(
                    np.array(ms)
                    .reshape(2, n, 1344 // n, n, 1344 // n)
                    .mean((2, 4))
                    .reshape(2, -1)
                )
            meta["rows"][str(i)] = dict(
                **r,
                points=points,
                moments=moments,
                wh=[w, h],
                pad=[dx, dy],
                sha=digest(raw),
                prompts=[PROMPT.format(n) for n in r["names"]],
            )
            x0, y0 = i % 6 * 201, i // 6 * 226
            sheet.paste(square.resize((196, 196)), (x0, y0))
            draw = ImageDraw.Draw(sheet)
            for (x, y), color in zip(points, ["#00e6ff", "#ffab23"]):
                cx, cy = x0 + (x + 8) * 196 / 16, y0 + (y + 8) * 196 / 16
                for rad, col in [(6, "black"), (5, color)]:
                    draw.ellipse(
                        (cx - rad, cy - rad, cx + rad, cy + rad), outline=col, width=2
                    )
            draw.text(
                (x0 + 3, y0 + 199),
                f"{i:02}  " + " / ".join(r["names"]),
                font=font,
                fill="#183449",
            )
        z.writestr("meta.json", json.dumps(meta))
    archive = ROOT / "pilot.zip"
    if archive.exists():
        # Keep original ZIP timestamps for cache identity.
        with zipfile.ZipFile(archive) as old, zipfile.ZipFile(buffer) as new:
            if old.namelist() != new.namelist() or any(
                old.read(k) != new.read(k) for k in old.namelist()
            ):
                raise ValueError(
                    "Panel differs from current cache. Use a separate directory."
                )
    else:
        archive.write_bytes(buffer.getvalue())
    (OUT / "panels.json").write_text(json.dumps(meta, indent=2) + "\n")
    np.savez_compressed(OUT / "masks.npz", **{str(k): v for k, v in weights.items()})
    sheet.save(ROOT / "contact.jpg", quality=93)
    sheet.thumbnail((900, 1350))
    sheet.save(ROOT / "small.jpg", quality=90)


if __name__ == "__main__":
    (ROOT / "images").mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    data = json.loads((ROOT / "instances.json").read_bytes())
    base = json.loads(zipfile.ZipFile("tmp/direct/images.zip").read("meta.json"))
    chosen = select(data, base["models"])
    build(data, base, chosen)
