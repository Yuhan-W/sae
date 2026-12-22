"""Data checks and fits common to both panels."""

import hashlib
import json
import zipfile

import numpy as np

from experiments.visual_binding.geometry.matched_qk import (
    FIT,
    phi,
)
from experiments.visual_binding.geometry.matched_qk import TEST as TEST
from experiments.visual_binding.geometry.matched_qk import P as P
from experiments.visual_binding.geometry.matched_qk import interval as interval

from .panels import CACHE, OUT


def meta():
    with zipfile.ZipFile(CACHE / "panels.zip") as z:
        a = z.read("meta.json")
        return json.loads(a), hashlib.sha256(a + z.read("weights.npy")).hexdigest()


META, SHA = meta()


def load(name):
    with np.load(CACHE / (name + ".npz")) as z:
        run = json.loads(str(z["run"]))
        assert SHA == run["panel_sha"]
        assert run["first_layer"] == 20 and run["gpu"] == "NVIDIA L40S"
        return {k: z[k] for k in z.files}


def decode(z):
    assert z.dtype == np.uint16
    return (z.astype(np.uint32) << 16).view(np.float32)


def write(name, x):
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / name).write_text(
        json.dumps(x, default=lambda a: a.tolist(), allow_nan=False, indent=2) + "\n"
    )


def baseline(logits, labels):
    pred = logits.argmax(-1)
    n = labels.size
    matrix = np.zeros((6, 6), int)
    np.add.at(matrix, (labels.ravel(), pred.ravel()), 1)
    hit = pred == labels
    return dict(
        n=n,
        hits=int(hit.sum()),
        group_accuracy=hit.mean(1),
        confusion=matrix,
        colors=META["colors"],
        accuracy=hit.mean(),
        all_correct=int(hit.all(1).sum()),
    )


def switches():
    rows = [META["rows"][f"B{i}"] for i in range(96)]
    data = [load(f"B{i:02d}") for i in range(24)]
    stack = lambda k: np.concatenate([z[k] for z in data])
    q = decode(stack("q")).reshape(96, 4, -1)
    p = np.array([r["points"] for r in rows])
    labels = np.array([r["labels"] for r in rows])
    _, idx = np.unique([r["shapes"] for r in rows], return_inverse=True)
    return dict(
        q=q,
        x=phi[(p + 4) @ [1, 9]],
        noun=np.eye(4)[idx.reshape(96, 4)],
        color=np.eye(6)[labels],
        text=stack("text"),
        mass=stack("mass"),
        baseline=baseline(stack("logits"), labels),
    )


def center(a):
    return a - a.mean(1, keepdims=True)


def fit(x, y):
    return np.linalg.pinv(x.reshape(-1, x.shape[-1]), rcond=1e-9) @ y.reshape(
        -1, y.shape[-1]
    )


def motion():
    return (
        phi.T
        @ np.mean(
            [decode(load(f"A{i:02d}")["q"]).reshape(81, -1) for i in FIT],
            axis=0,
            dtype=float,
        )
        / 81
    )
