"""Cross-fit low-rank native Q increments and replay them on fixed receivers."""
import gzip
import hashlib
import io
import json
from time import perf_counter

import modal

from experiments.visual_binding.steering.analyze_native_query_translation import edges
from experiments.visual_binding.modal_app import gpu_options, model_args
from experiments.visual_binding.steering.native_query_translation import OUTPUT, measure_transfer, transfer_jobs
from experiments.visual_binding.binding.selection_readout import READ_ONLY
from experiments.visual_binding.steering.spatial_axes import QueryExperiment

app = modal.App("visual-binding-native-query-rank")
SOURCE = OUTPUT/"native-query-translation"
ROOT = OUTPUT/"native-query-rank"
SEED = 2026121402
RANKS = (1, 2, 3, 4, 6, 8, 16, 32, 64, 128, 192)
CONDITIONS = ["self", "start", "end", "frozen_plane", "mean_edge",
              *[f"svd_{k}" for k in RANKS], *[f"random_{k}" for k in RANKS], "end_repeat"]


def read_archive():
    import numpy as np

    meta = json.loads((SOURCE/"manifest.json").read_text())
    assert meta["revision"] == model_args(SEED).revision
    assert meta["question_order"] == ["moving_object", "stationary_object"]
    assert list(meta["scenes"]) == ["perimeter", "irregular"]
    assert meta["positions"] == [[x, y] for y in (-.5625, 0, .5625) for x in (-.5625, 0, .5625)]
    values, hashes = [], {}
    for name in ("manifest.json", "axes.npy", "transfer.json"):
        hashes[name] = hashlib.sha256((SOURCE/name).read_bytes()).hexdigest()
    for layout, rows in meta["scenes"].items():
        assert [r["scene"] for r in rows] == list(range(16))
        group = []
        for i in range(16):
            path = SOURCE/f"{layout}-{i:02}.npz"
            hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            with np.load(path) as archive:
                q = archive["q"]
                assert list(q.shape) == [9, 2, *meta["shape"]] and np.isfinite(q).all()
                group.append(q.reshape(9, 2, -1))
        values.append(group)
    return meta, np.array(values, dtype=np.float64), hashes


def increments(q):
    a, b = edges().reshape(-1, 2).T
    return q[:, :, b] - q[:, :, a]


def basis(x, rank):
    """Right singular directions for row-stacked increments, with no mean subtraction."""
    import numpy as np

    values, u = np.linalg.eigh(x @ x.T)
    s = np.sqrt(np.maximum(values[::-1], 0))
    if s[rank-1] < s[0]*1e-8:
        raise ValueError("Requested rank exceeds numerical support")
    v = (u[:, ::-1][:, :rank].T @ x)/s[:rank, None]
    np.testing.assert_allclose(v @ v.T, np.eye(rank), atol=1e-7)
    return s, v


def prepare():
    import numpy as np

    ROOT.mkdir(exist_ok=True, parents=True)
    meta, q, hashes = read_archive()
    _, jobs = transfer_jobs(SOURCE)
    d = increments(q[:, :, :, 0])
    width = d.shape[-1]
    # Each group contributes both layouts to the same fold. Each fold contains
    # all four scene rotations. The archive has eight independent grid contrasts.
    folds = np.repeat(np.arange(4), 4)
    mass = np.zeros((2, 16, 12, len(RANKS)))
    random_mass = np.zeros_like(mass)
    spectra = []
    for fold in range(4):
        train = d[:, folds != fold]
        test = d[:, folds == fold]
        s, v = basis(train.reshape(-1, width), max(RANKS))
        spectra.append(s.tolist())
        # An orthogonal signed permutation rotates the entire nested family.
        rng = np.random.default_rng([SEED, fold])
        null = v[:, rng.permutation(width)]*rng.choice([-1., 1.], width)
        for base, out in [(v, mass), (null, random_mass)]:
            scores = test.reshape(-1, width) @ base.T
            out[:, folds == fold] = np.cumsum(scores**2, 1)[:, np.array(RANKS)-1].reshape(2, 4, 12, -1)
        for job in jobs:
            i = job["scene"]
            if folds[i] != fold:
                continue
            l = list(meta["scenes"]).index(job["layout"])
            a, b = [meta["positions"].index(p) for p in job["positions"]]
            j = edges().reshape(-1, 2).tolist().index([a, b])
            start, end, _, _, plane = job.pop("queries").astype(float)
            delta = end-start
            np.testing.assert_array_equal(delta, d[l, i, j])
            projected, controls = [], []
            for base, target in [(v, projected), (null, controls)]:
                coeff = base @ delta
                parts = np.cumsum(base*coeff[:, None], axis=0)[np.array(RANKS)-1]
                target.extend(parts)
            proj = np.stack(projected)
            random = np.stack(controls)
            np.testing.assert_allclose(np.sum(proj**2, axis=1), mass[l, i, j], rtol=1e-7)
            random *= (np.linalg.norm(proj, axis=1)/np.linalg.norm(random, axis=1))[:, None]
            queries = np.stack([start, end, plane, start+train[l, :, j].mean(0),
                                *(start+proj), *(start+random), end]).astype(np.float32)
            assert len(queries)+1 == len(CONDITIONS)
            rounded = queries.copy().view(np.uint32)
            rounded += 32767 + ((rounded >> 16) & 1)
            packed = (rounded >> 16).astype(np.uint16)
            realized = (packed.astype(np.uint32) << 16).view(np.float32)
            job.update(edge=j, fold=int(fold), norm=np.linalg.norm(realized-realized[0], axis=1).tolist())
            file = ROOT/f"queries-{l}-{i:02}-{j}.npy"
            np.save(file, packed)
            job["file"] = file.name
        print("Prepared fold", fold, flush=True)
    np.savez_compressed(ROOT/"energy.npz", total=(d*d).sum(-1), projected=mass, random=random_mass)
    (ROOT/"jobs.json").write_text(json.dumps(dict(meta=meta, hashes=hashes, seed=SEED, ranks=RANKS,
        conditions=CONDITIONS, folds=folds.tolist(), spectra=spectra, jobs=jobs), allow_nan=False))


@app.function(**{**gpu_options, "volumes": READ_ONLY})
def replay(meta, jobs, binary, labels=None):
    import numpy as np
    import torch
    import transformers

    start = perf_counter()
    packed = labels is None
    labels = labels or CONDITIONS
    exp = QueryExperiment()
    assert meta["revision"] == model_args(SEED).revision
    rows = []
    with np.load(io.BytesIO(binary)) as archive:
        for i, job in enumerate(jobs):
            raw = archive[str(i)]
            job["queries"] = (raw.astype(np.uint32) << 16).view(np.float32) if packed else raw
            row = measure_transfer(exp, [job], meta["layers"], meta["shape"])[0]
            assert row["logits"][2] == row["logits"][-1]
            assert len(row["margin"]) == len(labels)
            rows.append(row)
            if (i+1) % 8 == 0:
                print("Receivers", i+1, flush=True)
    return dict(rows=rows, seconds=perf_counter()-start, gpu=torch.cuda.get_device_name(),
                peak_bytes=torch.cuda.max_memory_allocated(), torch=str(torch.__version__),
                transformers=transformers.__version__, conditions=labels)


@app.local_entrypoint()
def main():
    import numpy as np

    cfg = json.loads((ROOT/"jobs.json").read_text())
    assert cfg["conditions"] == CONDITIONS and len(cfg["jobs"]) == 64
    buf = io.BytesIO()
    np.savez_compressed(buf, **{str(i): np.load(ROOT/j["file"]) for i, j in enumerate(cfg["jobs"])})
    result = replay.remote(cfg["meta"], cfg["jobs"], buf.getvalue())
    result["jobs_sha256"] = hashlib.sha256((ROOT/"jobs.json").read_bytes()).hexdigest()
    (ROOT/"replay.json.gz").write_bytes(gzip.compress(json.dumps(result, allow_nan=False).encode()))



def coordinate_edits(meta, q, jobs, folds):
    """Predict changes from coordinates alone, with no target Q in the fit or prediction."""
    import numpy as np

    p = np.array(meta["positions"])
    x, y = p.T
    a, b = edges().reshape(-1, 2).T
    d = increments(q[:, :, :, 0])
    contrasts = []
    for f in (p, np.c_[x, y, x*x, y*y], np.c_[x, y, x*x, y*y, x*y], np.eye(9)):
        z = f[b]-f[a]
        contrasts.append(z @ np.linalg.pinv(z))
    predictions = [np.stack(contrasts) @ d[:, folds != fold].mean((0, 1)) for fold in range(4)]
    for job in jobs:
        start, end = job["queries"][:2].astype(float)
        i = job["scene"]
        pair = [meta["positions"].index(pos) for pos in job["positions"]]
        j = edges().reshape(-1, 2).tolist().index(pair)
        edits = predictions[folds[i]][:, j]
        matched = edits[1:] * (np.linalg.norm(edits[0])/np.linalg.norm(edits[1:], axis=1, keepdims=True))
        job["queries"] = np.stack([start, end, *(start+edits), *(start+matched), end]).astype(np.float32)
    return jobs


@app.local_entrypoint()
def coordinates():
    import numpy as np

    meta, q, hashes = read_archive()
    cfg = json.loads((ROOT/"jobs.json").read_text())
    assert cfg["hashes"] == hashes
    _, jobs = transfer_jobs(SOURCE)
    rows = coordinate_edits(meta, q, jobs, np.asarray(cfg["folds"]))
    buf = io.BytesIO()
    np.savez_compressed(buf, **{str(i): job.pop("queries") for i, job in enumerate(rows)})
    labels = ["self", "start", "end", "linear", "separable", "quadratic", "grid",
              "equal_separable", "equal_quadratic", "equal_grid", "end_repeat"]
    result = replay.remote(meta, rows, buf.getvalue(), labels)
    result["jobs_sha256"] = hashlib.sha256((ROOT/"jobs.json").read_bytes()).hexdigest()
    (ROOT/"coordinates.json.gz").write_bytes(gzip.compress(json.dumps(result, allow_nan=False).encode()))


if __name__ == "__main__":
    prepare()
