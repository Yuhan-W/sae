"""Trace native writer outputs against downstream visual key contrasts."""

import gzip
import hashlib
import io
import json
from pathlib import Path
from time import perf_counter

import modal
from experiments.visual_binding.circuits.key_write import (
    OUTPUT,
    READ_ONLY,
    gpu_options,
    model_args,
    receiver_scene,
    render_grid,
    QueryExperiment,
    questions,
    positions_by_site,
    COLORS_LIST,
    rotate,
)
from experiments.visual_binding.circuits.native_write_paths import capture, diff

app = modal.App("visual-binding-writer-alignment")
ROOT = OUTPUT / "writer-alignment"
SEED = 2026121502
DEV = 12
TOTAL = 36
LAYERS = list(range(13, 22))
READ = list(range(22, 28))
KINDS = ["attn", "mlp", "word", "vision", "other", "before", "mid", "end"]
MODES = ["true", "wrong", "cross", "distractors"]


def key_contrast(runner, masks):
    import torch

    tables = []
    keys = []
    handles = []

    def pre(m, args, kwargs):
        for t in kwargs["position_embeddings"]:
            chunks = t[:, 0].split([16, 24, 24] * 2, -1)
            tables.append(torch.cat([c[j % 3] for j, c in enumerate(chunks)], -1))

    handles.append(runner.blocks[22].self_attn.register_forward_pre_hook(pre, with_kwargs=True))

    def record(m, args, y):
        keys.append(y[0, runner.start : runner.end].clone())

    for j in READ:
        handles.append(runner.blocks[j].self_attn.k_proj.register_forward_hook(record))
    try:
        runner.run()
    finally:
        for h in handles:
            h.remove()
    k = torch.stack(keys).reshape(6, 256, 4, 128).transpose(1, 2)
    k = rotate(k, [t[runner.start : runner.end] for t in tables]).float().repeat_interleave(7, 1)
    k = rotate(k, [t[-1:].float() for t in tables], True) / 128**0.5
    w = torch.tensor(masks, device=k.device, dtype=k.dtype)
    w = w / w.sum(1, keepdim=True)
    return torch.einsum("tn,lhnd->tlhd", w[1:] - w[:1], k), tables, w


def inputs(exp, i, controls=True):
    import torch

    slots, objects, bg = receiver_scene(i, SEED)
    image, masks = render_grid(slots, objects, bg)
    prompts = questions(slots, objects, "shape")
    runner = exp.runner(image, prompts)
    refs = positions_by_site(runner, prompts, [o["shape"] for o in objects])["referent"][:, -1]
    assert refs.unique().numel() == 1 and runner.inputs_base["attention_mask"].all()
    ref = int(refs[0])
    contrast, tables, w = key_contrast(runner, masks)
    keys = [contrast]
    if controls:
        keys.append(contrast.roll(1, 0))
        # Nonoverlapping scene seeds, identical destination and source locations.
        alt_slots, alt, alt_bg = receiver_scene(i + 400, SEED)
        assert alt_slots == slots

        def other(items, background):
            im, ma = render_grid(slots, items, background)
            alt_runner = exp.runner(im, prompts[:1])
            assert torch.equal(alt_runner.inputs_base["input_ids"], runner.inputs_base["input_ids"][:1])
            return key_contrast(alt_runner, ma)[0]

        keys.append(other(alt, alt_bg))
        changed = []
        for j in range(1, 4):
            objs = objects.copy()
            a, b = [s for s in range(1, 4) if s != j]
            objs[a], objs[b] = objs[b], objs[a]
            changed.append(other(objs, bg)[j - 1])
        keys.append(torch.stack(changed))
    # Collect native head outputs before W_O, with no editing or score gradients.
    heads = {}
    handles = []

    def hook(l):
        def save(m, args):
            heads[l] = args[0][:, ref if l < 16 else -1].float().clone()

        return save

    for l in LAYERS:
        handles.append(runner.blocks[l].self_attn.o_proj.register_forward_pre_hook(hook(l)))
    try:
        logits, obs, saved = capture(runner, ref)
    finally:
        for h in handles:
            h.remove()
    meta = dict(index=i, slots=slots, objects=objects, bg=bg, ref=ref, logits=logits.tolist())
    return runner, ref, torch.stack(keys), tables, w, heads, obs, saved, meta


def compute(runner, ref, keys, tables, heads, obs, saved):
    import torch

    # Jacobians at each unedited target prompt. Only the K reference changes across controls.
    state = saved["res", 12][1:].clone().requires_grad_()
    pos = tuple(t[None, None].expand(3, 3, -1, -1) for t in tables)
    taps = []
    reader_inputs = []
    qs = []
    for l in range(13, 28):
        block = runner.blocks[l]
        handles = []
        if l < 22:
            handles.append(
                block.post_attention_layernorm.register_forward_pre_hook(lambda m, a: taps.append(a[0]))
            )
        else:
            reader_inputs.append(state[:, -1].detach().float())
            handles.append(block.self_attn.q_proj.register_forward_hook(lambda m, a, y: qs.append(y[:, -1])))
        try:
            state = block(state, position_embeddings=pos, use_cache=False)[0]
        finally:
            for h in handles:
                h.remove()
        if l < 22:
            taps.append(state)
    q = torch.stack(qs, 1).float().reshape(3, 6, 28, 128)
    mismatch = max(
        float(
            (t.detach()[:, [ref, -1]].float() - obs[key, l][1:].float()).norm()
            / obs[key, l][1:].float().norm()
        )
        for l in LAYERS
        for t, key in zip(taps[2 * (l - 13) :], ("mid", "out"))
    )
    assert mismatch < 0.02, mismatch

    def back(k):
        grads = torch.autograd.grad(q, taps, grad_outputs=k, retain_graph=True)
        return (
            torch.stack([g[:, ref if j < 6 else -1].float() for j, g in enumerate(grads)], 1).reshape(
                3, 9, 2, -1
            )
            / 168
        )

    full = torch.stack([back(k) for k in keys])
    per_layer = []
    for j in range(6):
        temp = torch.zeros_like(keys[0])
        temp[:, j] = keys[0][:, j]
        per_layer.append(back(temp) * 6)
    per_layer = torch.stack(per_layer)
    err = (per_layer.mean(0) - full[0]).norm() / full[0].norm()
    assert err < 0.04
    # Direct path from any earlier final-token residual via identity skips only.
    direct = []
    for j, l in enumerate(READ):
        block = runner.blocks[l]
        h = reader_inputs[j]
        norm = block.input_layernorm
        scale = (h.square().mean(-1, keepdim=True) + norm.variance_epsilon).rsqrt()
        w = block.self_attn.q_proj.weight.float().reshape(28, 128, -1)
        u = torch.einsum("thd,hdw->thw", keys[0, :, j], w) * norm.weight.float() * scale[:, None]
        direct.append(u - h[:, None] * (u * h[:, None]).mean(-1, keepdim=True) * scale[:, None].square())
    direct = torch.cat(direct, 1)
    # Decompose actual additions after rounding, plus pre-rounding head-level contributions.
    writes = []
    hw = []
    for j, l in enumerate(LAYERS):
        ix = 0 if l < 16 else 1
        before, mid, end = [diff(obs[k, l][:, ix]) for k in ("in", "mid", "out")]
        word, vision, total = diff(obs["paths", l]).unbind(1)
        if l < 16:
            # The earlier capture computes path terms for the last token only.
            word = vision = total = torch.zeros_like(end)
        writes.append(
            torch.stack([mid - before, end - mid, word, vision, total - word - vision, before, mid, end], 1)
        )
        wo = runner.blocks[l].self_attn.o_proj.weight.float().T.reshape(28, 128, -1)
        hw.append(torch.einsum("thd,hdw->thw", diff(heads[l]).reshape(3, 28, 128), wo))
    writes = torch.stack(writes, 1)
    hw = torch.stack(hw, 1)
    error = (hw.sum(2) - writes[:, :, 0]).norm() / writes[:, :, 0].norm()
    assert error < 0.06
    # The common L21 endpoint gives an additive signed decomposition for last-token writes.
    anchor = full[:, :, -1, 1]
    anchor_dot = torch.einsum("tljd,mtd->mtlj", writes[:, 3:], anchor)
    torch.testing.assert_close(
        anchor_dot[:, :, 0, 5] + anchor_dot[:, :, :, 0:2].sum((2, 3)),
        anchor_dot[:, :, -1, -1],
        atol=0.0002,
        rtol=0.0002,
    )

    def dot(g):
        return torch.einsum("tljd,mtljd->mtlj", writes, g[:, :, :, [0, 1, 0, 0, 0, 0, 0, 1]])

    g = full[:, :, :, [0, 1, 0, 0, 0, 0, 0, 1]]
    cos = torch.nn.functional.cosine_similarity(writes[None], g, dim=-1)
    head_dot = torch.einsum("tlhd,mtld->mtlh", hw, full[:, :, :, 0])
    mat = torch.einsum("tlhd,trd->tlhr", hw[:, 3:], direct)
    mlp_mat = torch.einsum("tld,trd->tlr", writes[:, 3:, 1], direct)
    data = dict(
        dot=dot(full),
        cos=cos,
        via=dot(per_layer),
        head=head_dot,
        head_via=torch.einsum("tlhd,rtld->rtlh", hw, per_layer[:, :, :, 0]),
        direct=mat,
        direct_mlp=mlp_mat,
        anchor=anchor_dot,
        cumulative=torch.nn.functional.cosine_similarity(
            writes[None, :, 3:, 5:], anchor[:, :, None, None], dim=-1
        ),
        knorm=keys.flatten(2).norm(dim=2),
        key_cos=torch.nn.functional.cosine_similarity(keys.flatten(2), keys[:1].flatten(2), dim=-1),
    )
    return full[0], data, dict(replay=mismatch, head_rounding=float(error), grad_sum=float(err))


def measure(exp, i):
    import numpy as np

    runner, ref, keys, tables, w, heads, obs, saved, meta = inputs(exp, i)
    _, data, checks = compute(runner, ref, keys, tables, heads, obs, saved)
    stream = io.BytesIO()
    np.savez_compressed(stream, **{k: t.detach().cpu().numpy() for k, t in data.items()})
    return dict(**meta, checks=checks), stream.getvalue()


@app.function(**{**gpu_options, "volumes": READ_ONLY})
def collect():
    import torch, transformers

    start = perf_counter()
    exp = QueryExperiment(model_args(SEED))
    exp.backend.model.requires_grad_(False)
    for i in range(TOTAL):
        meta, raw = measure(exp, i)
        print("Measured", i, meta["checks"], flush=True)
        yield dict(
            **meta,
            gpu=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            transformers=transformers.__version__,
            seconds=perf_counter() - start,
        ), raw


@app.local_entrypoint()
def main():
    ROOT.mkdir(exist_ok=True, parents=True)
    for meta, raw in collect.remote_gen():
        p = ROOT / f"group-{meta['index']}"
        p.with_suffix(".npz").write_bytes(raw)
        meta.update(
            sha256=hashlib.sha256(raw).hexdigest(),
            code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            seed=SEED,
            revision=model_args(SEED).revision,
            colors=COLORS_LIST,
        )
        p.with_suffix(".json").write_text(json.dumps(meta, allow_nan=False))
