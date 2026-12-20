"""Replicate the temporal split in new scenes with live write removal."""

import hashlib, json
from pathlib import Path
from time import perf_counter
from experiments.visual_binding.circuits.writer_removal import (
    ROOT,
    SEED,
    LAYERS,
    app,
    gpu_options,
    READ_ONLY,
    QueryExperiment,
    model_args,
    trial,
    plan,
    diff,
)


def followup(native, heads, obs, grad, selection, i):
    original = plan(native, heads, obs, grad, selection, i)
    plans = {"zero": {}}
    for suffix in ("", "_proj", "_orth", "_rest"):
        plans["joint" + suffix] = {**original["last_attn" + suffix], **original["last_mlp" + suffix]}
    for label in ("word", "vision", "last_mlp", "last_all"):
        for l in (19, 20, 21):
            plans[label + str(l)] = {key: x for key, x in original[label].items() if key[0] == l}
        plans[label + "_early"] = {key: x for key, x in original[label].items() if key[0] < 19}
    for site in ("last", "ref"):
        for suffix in ("", "_proj", "_orth"):
            plans[site + "_attn" + suffix] = original[site + "_attn" + suffix]
        plans[site + "_mlp"] = original[site + "_mlp"]
    plans["both_sites"] = {**original["ref_attn"], **original["last_attn"]}
    plans["ref14"] = {(14, "attn"): original["ref_all"][14, "attn"]}
    return plans


@app.function(**{**gpu_options, "volumes": READ_ONLY})
def confirm(selection):
    start = perf_counter()
    exp = QueryExperiment(model_args(SEED))
    exp.backend.model.requires_grad_(False)
    for i in range(36, 60):
        r = trial(exp, i, selection, followup)
        print("Checked", i, flush=True)
        yield dict(**r, seconds=perf_counter() - start)


@app.local_entrypoint()
def follow():
    selection = json.loads((ROOT / "selection.json").read_text())
    for r in confirm.remote_gen(selection):
        r["code"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        (ROOT / f"extra-{r['index']}.json").write_text(json.dumps(r, allow_nan=False))
