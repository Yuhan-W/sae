"""Follow the L15 referring-word patch through L21 values to the actual late queries."""

import hashlib
import json
from pathlib import Path
from time import perf_counter

from experiments.visual_binding.circuits.ov21 import (
    ROOT,
    SEED,
    TOTAL,
    READ,
    READ_ONLY,
    QueryExperiment,
    gpu_options,
    model_args,
    app,
    capture,
    pullback,
    diff,
)


def decompose_sources(d, runner, g):
    import torch

    att = runner.blocks[21].self_attn
    O = att.o_proj.weight.T.reshape(28, 128, -1)[18:21].float()
    pull = torch.einsum("hdw,tw->thd", O, g)
    # Each token contributes its weighted V difference. Group the 256 image patches.
    p = d["p"][:, 4:]
    v = d["v"]
    full = diff(p[..., None] * v[:, None])
    value = p[1:, ..., None] * diff(v)[:, None]
    result = {}
    start, end = d["vis"].start, d["vis"].stop

    def pool(t):
        return torch.cat(
            [t[..., :start].sum(-1, keepdim=True), t[..., start:end].sum(-1, keepdim=True), t[..., end:]], -1
        )

    for name, x in [("full", full), ("value", value), ("gate", full - value)]:
        result[name] = pool(torch.einsum("thnd,thd->thn", x, pull)).tolist()
    result["mass"] = pool(p[1:]).tolist()
    result["labels"] = ["prefix", "image"] + [
        runner.backend.processor.tokenizer.decode([t])
        for t in runner.inputs_base["input_ids"][0, end:].tolist()
    ]
    result["labels"][d["ref"] - end + 2] = "[shape]"
    return result


def run_scene(exp, i):
    import torch

    d, runner, meta = capture(exp, i)
    g, _ = pullback(runner, d)
    meta["tokens"] = decompose_sources(d, runner, g[0])
    ref = d["ref"]
    att = runner.blocks[21].self_attn
    # Counterfactual changes only the referring token at L15. All later tokens run live.
    _, saved = runner.run(record={("res", 15)})
    donor = saved["res", 15][:1, ref : ref + 1].expand(4, 1, -1)
    pos = torch.full((4, 1), ref, device=donor.device)
    patch = ("res", 15, pos, donor, None)
    buf = {}

    def save(m, a, y):
        buf["v"] = y.view(4, -1, 4, 128)[:, :, 2].float()

    hook = att.v_proj.register_forward_hook(save)
    try:
        _, patched = runner.run(edits=[patch], record={("head", 21)})
    finally:
        hook.remove()
    old = patched["head", 21][:, -1].reshape(4, 28, 128).float()[:, 18:21]
    true = d["heads"][:, 4:]
    gap = true - old
    p = d["p"][:, 4:]
    v = d["v"]
    dv = v - buf["v"]
    word = p[:, :, ref, None] * dv[:, None, ref]
    assert dv[:, :ref].abs().max() < 0.01
    slopes = torch.einsum("hdw,tw->thd", att.o_proj.weight.T.reshape(28, 128, -1)[18:21].float(), g[0])

    def response(x):
        return (slopes * x[1:]).sum(-1).tolist()

    meta.update(
        through_l15=response(gap),
        word_v_l15=response(word),
        all_v_l15=response(p @ dv),
        value_r2=[
            diff(v[:, ref]).square().sum(-1).tolist(),
            diff(buf["v"][:, ref]).square().sum(-1).tolist(),
        ],
    )
    # Use a fixed batch for all rows. Swap exact pre-output-projection slices, or the word V at native weights.
    edits = {
        "native": (False, torch.zeros_like(gap)),
        "patch": (True, torch.zeros_like(gap)),
        "block_path": (False, -gap),
        "restore_path": (True, gap),
        "block_word": (False, -word),
        "block_values": (False, -(p @ dv)),
        "block_weight_part": (False, -gap + (p @ dv)),
    }
    for j in range(3):
        x = torch.zeros_like(gap)
        x[:, j] = gap[:, j]
        edits[f"block_h{j+18}"] = (False, -x)
    summary = {}
    for use_patch in [False, True]:
        batch = [k for k, (flag, _) in edits.items() if flag == use_patch]
        shift = torch.stack([edits[k][1] for k in batch])

        def write(m, args):
            y = args[0].clone()
            t = y[:, -1].reshape(len(batch), 4, 28, 128)
            t[:, :, 18:21] = (t[:, :, 18:21].float() + shift).to(t.dtype)
            return (y,)

        hook = att.o_proj.register_forward_pre_hook(write)
        try:
            logits, record = runner.run(
                edits=[[patch] if use_patch else [] for _ in batch], record={("q", l) for l in READ}
            )
        finally:
            hook.remove()
        q = torch.stack([record["q", l][:, -1].float() for l in READ], 1).reshape(len(batch), 4, 6, 28, 128)[
            :, 1:
        ]
        read = (q * d["keys"]).sum(-1).mean((2, 3))
        for j, k in enumerate(batch):
            summary[k] = dict(q=read[j].tolist(), logits=logits[j].tolist())
    return dict(**meta, conditions=summary)


@app.function(**{**gpu_options, "volumes": READ_ONLY})
def follow():
    start = perf_counter()
    exp = QueryExperiment(model_args(SEED))
    exp.backend.model.requires_grad_(False)
    for i in range(TOTAL, TOTAL + 24):
        row = run_scene(exp, i)
        print("Checked", i, flush=True)
        yield dict(**row, seconds=perf_counter() - start)


@app.local_entrypoint()
def check():
    for obj in follow.remote_gen():
        obj.update(
            seed=SEED,
            revision=model_args(SEED).revision,
            code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        )
        (ROOT / f"source-{obj['index']}.json").write_text(json.dumps(obj, allow_nan=False))
