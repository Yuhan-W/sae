"""Recover full grid K fields for within-layout transfer diagnostics."""

import modal
import numpy as np
from time import perf_counter
import json
from experiments.visual_binding.duality import native_duality as nd
from experiments.visual_binding.duality.native_duality import ad, f, tensor

app = modal.App("grid-key-fields")
CACHE = nd.CACHE.parent / "grid-key-fields"


@app.function(**f.opts)
def get(t):
    import torch

    start = perf_counter()
    exp = f.QueryExperiment(f.model_args(nd.SEED))
    for i in range(48):
        im, ps, _, _ = nd.grid(i)
        r = exp.runner(im, ps)
        hooks, k, _ = ad.watch(r, tensor(t))
        try:
            y, _ = r.run()
        finally:
            for h in hooks:
                h.remove()
        z = torch.cat(k)[:, :, r.start : r.end].float()
        yield i, z.to(torch.float16).cpu().numpy(), y[0].numpy(), f.environment(start)


@app.local_entrypoint()
def collect():
    CACHE.mkdir(exist_ok=True, parents=True)
    check = np.load(nd.OUT / "checks.npz")["base"]
    for i, k, y, env in get.remote_gen(ad.tables()):
        np.testing.assert_array_equal(y, check[i])
        np.savez_compressed(CACHE / f"k{i}.npz", k=k, env=json.dumps(env))
        print(i, env, flush=True)
