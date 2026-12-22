"""Run the shared spectral analysis on the archived Qwen2-VL trained checkpoint."""

import json

import numpy as np

from experiments.visual_binding.geometry.matched_qk import FIT, phi

from .smooth_keys import CACHE, decode
from .smooth_keys import OUT as SMOOTH
from .spatial_modes import analyze

OUT = SMOOTH.parent / "qwen2-laplace"


def main():
    z = np.load(CACHE / "smooth-trained-fit.npz")
    t = np.load(CACHE / "smooth-trained-test.npz")
    a = np.load(CACHE / "paired-trained.npz")
    sw = np.load(CACHE / "switch.npz")
    assert (
        json.loads(str(a["meta"]))["revision"]
        == json.loads(str(sw["meta"]))["revision"]
    )
    k = a["object_k"].astype(float)
    k -= k.mean(1, keepdims=True)
    mov = phi.T @ decode(a["q"][FIT]).mean(0).reshape(81, -1) / 81
    p = sw["points"][:96]
    assert np.array_equal(p, p.astype(int)) and abs(p).max() <= 4
    x = phi[(p.astype(int) + 4) @ [1, 9]]
    q = decode(sw["q"][:96]).reshape(96, 4, -1)
    x -= x.mean(1, keepdims=True)
    q -= q.mean(1, keepdims=True)
    ref = np.linalg.pinv(x.reshape(-1, 4), rcond=1e-9) @ q.reshape(384, -1)
    old = json.loads((SMOOTH / "smooth.json").read_text())["trained"]["smooth4"][
        "ranks"
    ]["4"]["transfer"]
    analyze(z["G"], z["R"], z["mean"], t["G"], t["mean"], k, mov, ref, old, OUT)


if __name__ == "__main__":
    main()
