"""Summarize signed control changes in the archived fits. No fitting or input generation."""
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = "q4_p1_composition_20261217_c1.zip"
ARCHIVE = "9e055a018c3d80a3c7b9b89419ba2a855e6dc93b8a14d3d3c7cb1ef83a8efc96"
PLAN = "4215b2d85d46750cdc5bd7500e6b2b9b71edb21f154f6965ef0e5113532d799f"
MAIN = "381a2cb0ca5e55bc69901517d5217f0f267cee4d70789deb4e3995da1a5266d2"
MAPPING = "65a6b9624dd47ee5c7f4bc75b20db6a4bb6266395d21576e8df58748dfad24af"
ENDPOINTS = {"radial_to_arm": (3, 4), "arm_to_radial": (1, 2)}
BLOCKS = {"panela": slice(0, 60), "panelb": slice(60, 120), "combined": slice(None)}

def require(ok, what):
    if not ok:
        raise ValueError(what)

def sha(blob):
    return hashlib.sha256(blob).hexdigest()

def check_numeric(a, b):
    np.testing.assert_allclose(a, b, rtol=0., atol=1e-10)

def row_values(raw, endpoints):
    """Return [fit, row] signed deltas and [fit] per-scope active references."""
    require(raw.ndim == 4 and raw.shape[1] == 3 and raw.shape[-1] == 7
            and np.isfinite(raw).all(), "Layout")
    clipped = np.clip(raw, -64., 64.)
    original = clipped[:, 0]
    active = [np.median(np.abs(original[:, :, pair] - original[:, :, :1]), axis=(1, 2))
              for pair in ((1, 2), (3, 4))]
    reference = np.minimum(*active)
    require((reference > 0).all(), "Nonpositive denominator")
    change = {"arc": original[:, :, 5] - original[:, :, 0],
              "rotation": original[:, :, 6] - original[:, :, 0],
              "mirror": (clipped[:, 1] - original)[:, :, endpoints].reshape(len(raw), -1)}
    return change, reference, active

def compare(a, b, full, anchors):
    """Input vectors contain the same rows in identical order."""
    require(a.shape == b.shape == full.shape and len(a.shape) == 1 and len(a) > 0, "Alignment")
    require(min(anchors) > 0 and len(anchors) == 3, "Positive references")
    x, y, z = anchors
    cross = np.mean(a*b)
    half = np.mean((a*a + b*b)/2.)
    mean_term = np.mean(((a+b)/2.)**2)
    difference_term = np.mean(((a-b)/2.)**2)
    check_numeric([half, cross], [mean_term+difference_term, mean_term-difference_term])
    both = (a*b > 0) & (abs(a) >= x) & (abs(b) >= y)
    large = abs(full) >= z
    repeated = both & large & (a*full > 0)
    return dict(half_mse=float(half), mean_term=float(mean_term), difference_term=float(difference_term),
                product=float(cross), agreement=float(cross/half) if half > 0 else None,
                same_sign=int((a*b > 0).sum()), either_zero=int(((a == 0) | (b == 0)).sum()),
                both_large_same=int(both.sum()), repeated=int(repeated.sum()),
                same_fraction=float(np.mean(a*b > 0)), both_fraction=float(np.mean(both)),
                repeated_fraction=float(repeated.sum()/large.sum()) if large.any() else None)

def summarize(d, name, raw, prior):
    values, anchors, active = row_values(raw, ENDPOINTS[d])
    check_numeric(anchors, prior["anchor"])
    for key, vec in zip(["active_radial", "active_arm"], active):
        check_numeric(vec, prior[key])
    rows, pairs = [], []
    for control, v in values.items():
        q95 = np.quantile(abs(v), .95, axis=1)
        check_numeric(q95, prior[control+"_q95"])
        check_numeric(abs(v).mean(axis=1), prior[control+"_mae"])
        key = dict(direction=d, block=name, control=control)
        items = []
        for pair in range(33):
            i = 2*pair
            result = compare(v[i], v[i+1], v[66], (anchors[i], anchors[i+1], anchors[66]))
            items.append(result)
            pairs.append(dict(**key, pair=pair, **result))
        mixed = {}
        for k in items[0]:
            vals = [m[k] for m in items[1:] if m[k] is not None]
            mixed[k] = float(np.mean(vals)) if len(vals) == 32 else None
        rows.append(dict(**key, groups=raw.shape[2], rows=v.shape[1], full_anchor=float(anchors[66]),
                         full_q95=float(q95[66]), full_ratio=float(q95[66]/anchors[66]),
                         large_full=int((abs(v[66]) >= anchors[66]).sum()),
                         half_below=int((q95[:66] < anchors[:66]).sum()),
                         original_added=items[0], mixed_mean=mixed))
    return rows, pairs

def test():
    a = np.array([-2., 0., 3., 1.])
    b = np.array([-3., 1., 2., -2.])
    f = np.array([-3., 0., -2., 1.])
    r = compare(a, b, f, (2., 2., 2.))
    require((r["same_sign"], r["either_zero"], r["both_large_same"], r["repeated"]) == (2, 1, 2, 1), "Counts")
    check_numeric([r["product"], r["half_mse"], r["repeated_fraction"]], [2.5, 4., .5])
    z = np.zeros_like(a)
    u = compare(z, z, z, (2., 2., 2.))
    require(u["agreement"] is None and u["repeated_fraction"] is None, "Zero denominator")
    toy = np.zeros((2, 3, 4, 7))
    toy[:, 0] = [4., -12., 20., -90., 8., 9., -7.]
    toy[:, 1] = [0., 3., -6., -60., 11., 0., 0.]
    for d, expected in [("radial_to_arm", [4., 3.]), ("arm_to_radial", [15., -26.])]:
        change, ref, _ = row_values(toy, ENDPOINTS[d])
        require((ref == 16.).all() and (change["arc"] == 5.).all() and (change["rotation"] == -11.).all(), "Deltas")
        check_numeric(change["mirror"], np.tile(expected, (2, 4)))
    print("SYNTHETIC PASS")

def run():
    job = os.environ.get("SLURM_JOB_ID", "")
    require(job.isdigit() and not os.environ.get("CUDA_VISIBLE_DEVICES"), "School CPU session")
    require(sha((ROOT/"pilot-drift-scope.md").read_bytes()) == PLAN, "Plan")
    folder = ROOT/"pilot180"
    destination = folder/"q4_p1_drift_20261217_v1.json"
    require(not destination.exists(), "Existing result")
    blob = (folder/SOURCE).read_bytes()
    require(sha(blob) == ARCHIVE, "Archive")
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        info = json.loads(archive.read("half_fit.json"))
        score = json.loads(archive.read("half_scores.json"))
        data = archive.read("half_margin.npz")
        require(score["panel"] == MAIN and score["predictions"] == sha(data), "Forecast identity")
    require(info["seed"] == 2026121715 and info["map_hash"] == MAPPING and
            info["n_mixed_pairs"] == 32 and info["panels_scored"] == 0, "Prior model bank")
    roster = [f"{s}_c{c:02d}_r{r}" for s in ("panela", "panelb") for c in range(15) for r in range(4)]
    require(score["ids"] == roster, "Diagnostic roster")
    rows, pairs = [], []
    with np.load(io.BytesIO(data), allow_pickle=False) as arrays:
        require(set(arrays.files) == set(ENDPOINTS), "Only signed predictions")
        for d in ENDPOINTS:
            raw = arrays[d]
            require(raw.shape == (67, 3, 120, 7), "Complete array")
            for name, s in BLOCKS.items():
                r, p = summarize(d, name, raw[:, :, s], score["results"][d][name]["scores"])
                rows += r
                pairs += p
    require(len(rows) == 18 and len(pairs) == 594, "Full crossed report")
    report = dict(analysis="Post hoc signed drift recurrence. No new fits or thresholds.",
                  plan=PLAN, program=sha(Path(__file__).read_bytes()), source=ARCHIVE, job=job,
                  map=MAPPING, seed=info["seed"], summary=rows, comparisons=pairs)
    payload = (json.dumps(report, allow_nan=False, sort_keys=True, indent=2)+"\n").encode()
    with destination.open("xb") as handle:
        handle.write(payload)
    print("CHECKED", len(rows), len(pairs), len(payload), sha(payload))

if __name__ == "__main__":
    require(sys.argv[1:] in (["test"], ["summarize"]), "Mode")
    test()
    if sys.argv[1] == "summarize":
        run()
