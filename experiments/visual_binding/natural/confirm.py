"""Prepare disjoint COCO train2017 pairs before inference."""

import json
import random
import zipfile
from collections import Counter
from functools import partial
from pathlib import Path

import numpy as np

from . import panels as p

ROOT = Path("tmp/p2")
OUT = p.OUT.parent / "natural-p2"
download = partial(p.download, root=ROOT, split="train2017")


def pool(data, models):
    # Restrict to images with multiple eligible targets before decoding masks.
    counts = Counter(
        a["image_id"]
        for a in data["annotations"]
        if not a["iscrowd"] and a["category_id"] != 1 and a["area"] > 3000
    )
    data["images"] = [i for i in data["images"] if counts[i["id"]] >= 2]
    rows = p.candidates(data, models)
    rng = random.Random(p.SEED)
    options = []
    for names, group in rows.items():
        rng.shuffle(group)
        for axis in [1, 0]:
            sub = [z for z in group if z["axis"] == axis]
            f = [z for z in sub if z["delta"][axis] > 0]
            g = [z for z in sub if z["delta"][axis] < 0]
            for a in f[:24]:
                for b in g[:24]:
                    x, y = np.array(a["delta"]), np.array(b["delta"])
                    c = x @ y / np.linalg.norm(x) / np.linalg.norm(y)
                    if c <= -0.6:
                        options.append((names, a, b, c))
    rng.shuffle(options)
    options.sort(key=lambda z: z[3] - 0.08 * (z[1]["support"] + z[2]["support"]))
    used = set()
    seen = Counter()
    chosen = []
    # Initial and supplemental review queues, retaining a single no-reuse set.
    for quota, caps in [(36, (1, 2, 3, 4)), (24, (1, 2, 3, 4, 8))]:
        for axis in [1, 0]:
            total = 0
            for cap in caps:
                for names, a, b, c in options:
                    if (
                        total >= quota
                        or a["axis"] != axis
                        or seen[axis, names] >= cap
                        or used & {a["id"], b["id"]}
                    ):
                        continue
                    used.update([a["id"], b["id"]])
                    seen[axis, names] += 1
                    total += 1
                    ab = [a, b]
                    rng.shuffle(ab)
                    chosen.extend(dict(r, names=names) for r in ab)
    return chosen


if __name__ == "__main__":
    import sys

    (ROOT / "images").mkdir(parents=True, exist_ok=True)
    base = json.loads(zipfile.ZipFile("tmp/direct/images.zip").read("meta.json"))
    data = json.loads((ROOT / "instances.json").read_bytes())
    if "--screen" in sys.argv:
        folder = ROOT / "screen2"
        folder.mkdir(exist_ok=True)
        chosen = pool(data, base["models"])
        (ROOT / "pool.json").write_text(json.dumps(chosen))
    else:
        folder = ROOT
        choices = json.loads((OUT / "screening.json").read_text())
        original = json.loads((ROOT / "pool.json").read_text())
        assert [r["id"] for r in original] == choices["candidate_ids"]
        chosen = [
            dict(original[i], pair=j // 2) for j, i in enumerate(choices["images"])
        ]
        assert len({r["id"] for r in chosen}) == len(chosen)
        assert not {r["id"] for r in chosen} & {
            r["id"]
            for r in json.loads((p.OUT / "panels.json").read_text())["rows"].values()
        }
        for a, b in zip(chosen[::2], chosen[1::2]):
            assert (
                a["names"] == b["names"]
                and a["axis"] == b["axis"]
                and np.dot(a["delta"], b["delta"]) < 0
            )
    if folder != ROOT and not (folder / "instances.json").exists():
        (folder / "instances.json").symlink_to((ROOT / "instances.json").resolve())
    p.build(data, base, chosen, folder, folder if folder != ROOT else OUT, download)
