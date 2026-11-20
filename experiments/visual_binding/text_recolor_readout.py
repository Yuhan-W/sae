"""Paired final prompt residual response to a single-object recolor."""

import json
import modal
from experiments.visual_binding.modal_app import image, runs, run_dir

app = modal.App("text-recolor-readout")


@app.function(
    image=image, cpu=1, memory=2048, volumes={"/runs": runs.with_mount_options(read_only=True)}
)
def readout():
    import numpy as np
    from collections import defaultdict

    root = run_dir("baseline-smoke")
    groups = json.loads((root / "data/manifest.json").read_text())["groups"]
    measures = defaultdict(list)
    counts = []
    example = {}
    for g in groups:
        folder = root / "collection/groups" / g["group_id"]
        scenes = {s["variant"]: s for s in g["scenes"]}
        a, b = (scenes[v] for v in ("base", "target_recolor"))
        qs = a["queries"]
        assert [q["question"] for q in qs] == [q["question"] for q in b["queries"]]
        with np.load(folder / "base.npz") as f, np.load(folder / "target_recolor.npz") as z:
            w = f["merged_coverage"]
            counts.extend((w > 0).sum(axis=1).tolist())
            if not example:
                example = {
                    str(i): {"object": o, "indices": np.flatnonzero(w[i]).tolist()}
                    for i, o in enumerate(a["objects"])
                }
            for layer in (6, 13, 27):
                delta = z[f"last_{layer}"].astype(float) - f[f"last_{layer}"]
                for family in ("position_color", "shape_color"):
                    on, off = [
                        next(
                            i
                            for i, q in enumerate(qs)
                            if q["family"] == family and q["target_side"] == s
                        )
                        for s in (g["edited_side"], 1 - g["edited_side"])
                    ]
                    assert (
                        qs[on]["answer"] != b["queries"][on]["answer"]
                        and qs[off]["answer"] == b["queries"][off]["answer"]
                    )
                    measures[f"{layer}/{family}"].append(
                        float(np.linalg.norm(delta[on]) / np.linalg.norm(delta[off]))
                    )
    print(
        json.dumps(
            {
                "counts": [min(counts), max(counts)],
                "example": example,
                "groups": len(groups),
                "ratio_median_count_gt1": {
                    k: [float(np.median(v)), sum(x > 1 for x in v)] for k, v in measures.items()
                },
            }
        )
    )
