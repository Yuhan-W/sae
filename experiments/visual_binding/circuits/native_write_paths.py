"""Natural attention and MLP writes at the referring and final prompt tokens."""

import hashlib
import json
import gzip
from pathlib import Path
from time import perf_counter

import modal

from experiments.visual_binding.circuits.key_write import (
    SEED,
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
)

app = modal.App("visual-binding-natural-writes")
OUT = OUTPUT / "native-write-paths"
LAYERS = range(13, 22)


def capture(runner, ref):
    import torch
    from transformers.models.qwen2_vl.modeling_qwen2_vl import apply_multimodal_rotary_pos_emb, repeat_kv

    hooks = []
    obs = {}

    # Save both residual additions after BF16 rounding and the unadded branch outputs.
    def bind(l):
        block = runner.blocks[l]

        def before(key):
            def save(m, args):
                obs[key, l] = args[0][:, [ref, -1]].float()

            return save

        def after(key):
            def save(m, args, y):
                t = y[0] if isinstance(y, tuple) else y
                obs[key, l] = t[:, [ref, -1]].clone()

            return save

        hooks.extend(
            [
                block.register_forward_pre_hook(before("in")),
                block.post_attention_layernorm.register_forward_pre_hook(before("mid")),
                block.register_forward_hook(after("out")),
                block.self_attn.register_forward_hook(after("attn")),
                block.mlp.register_forward_hook(after("mlp")),
            ]
        )
        buf = {}

        def pre(m, args, kwargs):
            buf["rope"] = kwargs["position_embeddings"]

        def project(key):
            def save(m, args, y):
                buf[key] = y

            return save

        def contributions(m, args):
            n, length, _ = args[0].shape
            q, k, v = [buf[t].view(n, length, -1, 128).transpose(1, 2) for t in "qkv"]
            q, k = apply_multimodal_rotary_pos_emb(
                q, k, *buf["rope"], block.self_attn.rope_scaling["mrope_section"]
            )
            p = ((q[:, :, -1:].float() @ repeat_kv(k, 7).float().mT) / 128**0.5).softmax(-1)
            v = repeat_kv(v, 7).float()
            scores = []
            for sl in (slice(ref, ref + 1), slice(runner.start, runner.end), slice(None)):
                x = (p[..., sl] @ v[:, :, sl]).reshape(n, -1)
                scores.append(x @ m.weight.float().T)
            obs["paths", l] = torch.stack(scores, 1)
            buf.clear()

        hooks.append(block.self_attn.register_forward_pre_hook(pre, with_kwargs=True))
        for t in "qkv":
            hooks.append(getattr(block.self_attn, t + "_proj").register_forward_hook(project(t)))
        hooks.append(block.self_attn.o_proj.register_forward_pre_hook(contributions))

    try:
        for l in LAYERS:
            bind(l)
        logits, saved = runner.run(record={("res", 12), ("res", 15)})
    finally:
        for h in hooks:
            h.remove()
    return logits[0], obs, saved


def diff(x):
    return x[1:].float() - x[:1].float()


def decompose(obs):
    import torch

    result = {}
    for slot, label, ls in [(0, "ref", range(13, 16)), (1, "last", range(16, 22))]:
        end = diff(obs["out", ls[-1]][:, slot])

        def stats(t):
            return torch.stack(
                [
                    t.norm(dim=-1),
                    torch.nn.functional.cosine_similarity(t, end),
                    (t * end).sum(-1) / end.square().sum(-1),
                ],
                -1,
            ).tolist()

        initial = diff(obs["in", ls[0]][:, slot])
        pieces = {"initial": stats(initial), "end": stats(end)}
        total = initial
        for l in ls:
            a = diff(obs["mid", l][:, slot]) - diff(obs["in", l][:, slot])
            m = diff(obs["out", l][:, slot]) - diff(obs["mid", l][:, slot])
            pieces[f"attn{l}"] = stats(a)
            pieces[f"mlp{l}"] = stats(m)
            total = total + a + m
            if slot:
                for j, name in enumerate(["word", "vision", "sum"]):
                    pieces[f"{name}{l}"] = stats(diff(obs["paths", l][:, j]))
        torch.testing.assert_close(total, end, atol=1e-5, rtol=1e-5)
        result[label] = pieces
    return result


def interventions(runner, ref, obs, saved, reverse):
    import torch

    rows = torch.arange(1, 4, device=runner.backend.device)
    src = torch.zeros_like(rows) if reverse else rows
    dst = rows if reverse else torch.zeros_like(rows)
    results = {}
    for site, slot, pos, start, stop in [("ref", 0, ref, 13, 16), ("last", 1, -1, 16, 22)]:
        conditions = {"zero": [], "full": [("res", stop - 1)]}
        for key in ("attn", "mlp"):
            conditions[key] = [(key, l) for l in range(start, stop)]
            for l in range(start, stop):
                conditions[f"{key}{l}"] = [(key, l)]
        conditions["both"] = conditions["attn"] + conditions["mlp"]
        prefix = saved["res", start - 1][dst].clone()
        names = list(conditions)
        logits = {}
        for offset in range(0, len(names), 5):
            batch = names[offset : offset + 5]
            specs = []
            for name in batch:
                spec = []
                for kind, l in conditions[name]:
                    val = obs["out" if kind == "res" else kind, l][src, slot : slot + 1]
                    spec.append((kind, l, torch.full((3, 1), pos, device=rows.device), val, None))
                specs.append(spec)
            out = runner.run(edits=specs, prefix=(start - 1, prefix))[0]
            logits.update(zip(batch, out.tolist()))
        results[site] = logits
    return results


def scene(exp, i):
    import torch

    slots, objects, bg = receiver_scene(i, SEED)
    im = render_grid(slots, objects, bg)[0]
    prompts = questions(slots, objects, "shape")
    runner = exp.runner(im, prompts)
    refs = positions_by_site(runner, prompts, [o["shape"] for o in objects])["referent"][:, -1]
    assert refs.unique().numel() == 1 and runner.inputs_base["attention_mask"].all()
    ref = int(refs[0])
    logits, obs, saved = capture(runner, ref)
    # The underlying decoder receives an already-computed prefix on these suffix replays.
    forward = interventions(exp.runner(im, [prompts[0]] * 3), ref, obs, saved, False)
    reverse = interventions(exp.runner(im, prompts[1:]), ref, obs, saved, True)
    error = max(
        float((obs["paths", l][:, 2] - obs["attn", l][:, 1]).norm() / obs["attn", l][:, 1].float().norm())
        for l in LAYERS
    )
    swapped = [obs]
    for j in [1, 2, 3]:
        items = [o.copy() for o in objects]
        items[0]["shape"], items[j]["shape"] = items[j]["shape"], items[0]["shape"]
        swap = exp.runner(render_grid(slots, items, bg)[0], prompts[:1])
        swapped.append(capture(swap, ref)[1])
    controlled = {key: torch.cat([s[key][:1] for s in swapped]) for key in obs}
    return dict(
        index=i,
        objects=objects,
        bg=bg,
        slots=slots,
        ref=ref,
        logits=logits.tolist(),
        forward=forward,
        reverse=reverse,
        native=decompose(obs),
        swap=decompose(controlled),
        path_error=error,
    )


@app.function(**{**gpu_options, "volumes": READ_ONLY})
def run():
    import torch, transformers

    start = perf_counter()
    exp = QueryExperiment(model_args(SEED))
    for i in range(52, 76):
        r = scene(exp, i)
        print("Scene", i, flush=True)
        yield dict(
            row=r,
            seconds=perf_counter() - start,
            gpu=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            transformers=transformers.__version__,
        )


@app.local_entrypoint()
def main():
    OUT.mkdir(exist_ok=True, parents=True)
    for r in run.remote_gen():
        r.update(
            seed=SEED,
            candidates=COLORS_LIST,
            revision=model_args(SEED).revision,
            code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        )
        (OUT / f"group-{r['row']['index']}.json.gz").write_bytes(
            gzip.compress(json.dumps(r, allow_nan=False).encode(), mtime=0)
        )
