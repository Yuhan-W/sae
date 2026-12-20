"""Test development-selected writers by subtracting measured edits on new target prompts."""

import json
import hashlib
from pathlib import Path
from time import perf_counter
import modal
from experiments.visual_binding.circuits.writer_alignment import (
    ROOT,
    SEED,
    DEV,
    TOTAL,
    READ,
    LAYERS,
    inputs,
    compute,
    gpu_options,
    READ_ONLY,
    QueryExperiment,
    model_args,
    questions,
    render_grid,
    diff,
)

app = modal.App("visual-binding-writer-removal")


def select():
    import numpy as np

    heads = np.stack([np.load(ROOT / f"group-{i}.npz")["head"] for i in range(DEV)])
    score = (heads[:, 0] - heads[:, 1]).mean((0, 1))
    mask = np.zeros((9, 28), bool)
    for start, stop, n in [(0, 3, 4), (3, 9, 8)]:
        mask[start:stop].flat[np.argsort(-score[start:stop].flatten())[:n]] = True
    rng = np.random.default_rng(SEED)
    controls = np.zeros((3, 9, 28), bool)
    for control in controls:
        for j, row in enumerate(mask):
            control[j, rng.choice(np.where(~row)[0], int(row.sum()), replace=False)] = True
    return dict(score=score.tolist(), mask=mask.tolist(), controls=controls.tolist())


def parts(x, g, gen):
    import torch

    u = torch.nn.functional.normalize(g, dim=-1)
    proj = (u * x).sum(-1, keepdim=True) * u
    r = torch.randn(x.shape, device=x.device, generator=gen)
    orth = torch.nn.functional.normalize(r - (u * r).sum(-1, keepdim=True) * u, dim=-1) * proj.norm(
        dim=-1, keepdim=True
    )
    torch.testing.assert_close(proj.norm(dim=-1), orth.norm(dim=-1))
    return proj, orth


def plan(runner, heads, obs, grad, selection, i):
    import torch

    gen = torch.Generator(device=grad.device).manual_seed(SEED + i)
    masks = torch.tensor([selection["mask"], *selection["controls"]], device=grad.device)
    plans = {"zero": {}}

    def add(name, l, kind, t):
        plans.setdefault(name, {})[l, kind] = t

    for j, l in enumerate(LAYERS):
        site = "ref" if l < 16 else "last"
        wo = runner.blocks[l].self_attn.o_proj.weight.float()
        h = diff(heads[l]).reshape(3, 28, 128)
        selected = (h[None] * masks[:, j, None, :, None]).flatten(2) @ wo.T
        mlp = diff(obs["mlp", l][:, int(l >= 16)])
        for kind, x, k in [("attn", selected[0], 0), ("mlp", mlp, 1)]:
            proj, orth = parts(x, grad[:, j, k], gen)
            prefix = site + "_" + kind
            for suffix, t in [("", x), ("_proj", proj), ("_orth", orth), ("_rest", x - proj)]:
                add(prefix + suffix, l, kind, t)
        for b in range(3):
            add(site + "_control" + str(b), l, "attn", selected[b + 1])
        add(site + "_all", l, "attn", diff(obs["attn", l][:, int(l >= 16)]))
        if l >= 16:
            word, vision, _ = diff(obs["paths", l]).unbind(1)
            for label, x in [("word", word), ("vision", vision)]:
                add(label, l, "attn", x)
                proj, orth = parts(x, grad[:, j, 0], gen)
                add(label + "_proj", l, "attn", proj)
                add(label + "_orth", l, "attn", orth)
    return plans


def trial(exp, i, selection, build=plan):
    import torch
    from transformers.models.qwen2_vl.modeling_qwen2_vl import apply_multimodal_rotary_pos_emb, repeat_kv

    native, ref, keys, tables, w, heads, obs, saved, meta = inputs(exp, i, False)
    grad, _, _ = compute(native, ref, keys, tables, heads, obs, saved)
    plans = build(native, heads, obs, grad, selection, i)
    image = render_grid(meta["slots"], meta["objects"], meta["bg"])[0]
    runner = exp.runner(image, questions(meta["slots"], meta["objects"], "shape")[1:])
    assert torch.equal(runner.inputs_base["input_ids"], native.inputs_base["input_ids"][1:])
    prefix = saved["res", 12][1:]
    outputs = {}
    vis = slice(runner.start, runner.end)

    def bind(l, kind, shift):
        pos = ref if l < 16 else -1

        def apply(m, args, y):
            t = y[0] if kind == "attn" else y
            x = t.clone()
            x[:, pos] = t[:, pos].float() - shift
            return (x, *y[1:]) if kind == "attn" else x

        hooks.append(runner.module(kind, l).register_forward_hook(apply))

    def read(l):
        attn = runner.blocks[l].self_attn
        cache = {}

        def pre(m, args, kw):
            cache["rope"] = kw["position_embeddings"]

        def get(m, args, y):
            cache["q"] = y

        def take(m, args, y):
            n, b, _ = y.shape
            q, k = apply_multimodal_rotary_pos_emb(
                cache["q"].view(n, b, 28, 128).transpose(1, 2),
                y.view(n, b, 4, 128).transpose(1, 2),
                *cache["rope"],
                attn.rope_scaling["mrope_section"],
            )
            score = (q[:, :, -1:].float() @ repeat_kv(k, 7).float().mT).squeeze(-2) / 128**0.5
            pooled = (score[..., vis] @ w.T).reshape(-1, 3, 28, 4)
            mass = (score.softmax(-1)[..., vis] @ (w > 0).float().T).reshape_as(pooled)
            ix = torch.arange(3, device=y.device)

            def contrast(t):
                return (t[:, ix, :, ix + 1].transpose(0, 1) - t[:, :, :, 0]).mean(-1)

            measures.append(torch.stack([contrast(pooled), contrast(mass)], -1))
            cache.clear()

        hooks.extend(
            [
                attn.register_forward_pre_hook(pre, with_kwargs=True),
                attn.q_proj.register_forward_hook(get),
                attn.k_proj.register_forward_hook(take),
            ]
        )

    names = list(plans)
    for offset in range(0, len(names), 6):
        batch = names[offset : offset + 6]
        hooks, measures = [], []
        try:
            for l, kind in sorted(set().union(*(plans[name] for name in batch))):
                shift = torch.cat(
                    [plans[name].get((l, kind), torch.zeros_like(grad[:, 0, 0])) for name in batch]
                )
                bind(l, kind, shift)
            for l in READ:
                read(l)
            logits = runner.run(edits=[[] for name in batch], prefix=(12, prefix))[0]
            vals = torch.stack(measures, 2).tolist()
            for j, name in enumerate(batch):
                outputs[name] = dict(logits=logits[j].tolist(), read=vals[j])
        finally:
            for h in hooks:
                h.remove()
    norms = {
        name: float(sum(v.square().sum() for v in p.values()).item() / 3) ** 0.5
        for name, p in plans.items()
        if p
    }
    return dict(**meta, outputs=outputs, norms=norms)


@app.function(**{**gpu_options, "volumes": READ_ONLY})
def evaluate(selection):
    start = perf_counter()
    exp = QueryExperiment(model_args(SEED))
    exp.backend.model.requires_grad_(False)
    for i in range(DEV, TOTAL):
        r = trial(exp, i, selection)
        print("Intervened", i, flush=True)
        yield dict(**r, seconds=perf_counter() - start)


@app.local_entrypoint()
def main():
    selection = select()
    (ROOT / "selection.json").write_text(json.dumps(selection))
    for r in evaluate.remote_gen(selection):
        r["code"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
        (ROOT / f"remove-{r['index']}.json").write_text(json.dumps(r, allow_nan=False))
