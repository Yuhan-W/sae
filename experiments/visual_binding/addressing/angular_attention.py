"""Replay the frozen single write and record last-prompt visual attention."""

import json
from time import perf_counter
import modal
import numpy as np
from experiments.visual_binding.addressing.angular_control import (
    OUT,
    ANGLES,
    SEED,
    build,
    unit_edits,
    QueryExperiment,
    gpu_options,
    model_args,
    environment,
)

CASES = [(44, 20), (64, 20), (53, 30), (45, 30), (36, 30), (38, 30), (44, 30), (53, 20)]
DEST = OUT / "attention"
app = modal.App("angular-attention")


@app.function(**{**gpu_options, "gpu": ["H100", "A100", "L40S"]})
def trace(v, scale):
    import torch
    from transformers.models.qwen2_vl.modeling_qwen2_vl import (
        apply_multimodal_rotary_pos_emb,
        repeat_kv,
    )

    start = perf_counter()
    exp = QueryExperiment(model_args(SEED))
    v = torch.tensor(v, device="cuda", dtype=torch.float32)
    for i, gap in CASES:
        im, questions, objects, _, _, sign = build(i, gap)
        r = exp.runner(im, questions[:1])
        rad = np.deg2rad(ANGLES)
        coords = torch.tensor(
            np.stack([np.cos(rad), np.sin(rad)], 1) * sign,
            device="cuda",
            dtype=torch.float32,
        )
        d = unit_edits(coords, v) * scale

        def inject(m, args, out):
            t = out[0].clone()
            t[1:, -1] = t[1:, -1].float() + d
            return (t, *out[1:])

        rows = []
        errors = []
        cache = {}

        def pre(m, args, kw):
            cache["rot"] = kw["position_embeddings"]
            cache["sections"] = m.rope_scaling["mrope_section"]

        def save(name):
            def hook(m, args, out):
                cache[name] = out

            return hook

        def check(m, args):
            n, t, _ = args[0].shape
            q, k, val = [
                cache[key].reshape(n, t, -1, 128).transpose(1, 2) for key in "qkv"
            ]
            q, k = apply_multimodal_rotary_pos_emb(
                q, k, *cache["rot"], cache["sections"]
            )
            scores = q[:, :, -1:].float() @ repeat_kv(k, 7).float().mT / 128**0.5
            p = scores.softmax(-1)
            y = (p @ repeat_kv(val, 7).float()).reshape(n, -1)
            x = args[0][:, -1].float()
            errors.append(float(((x - y).norm(dim=1) / x.norm(dim=1)).max()))
            rows.append(p[:, :, 0, r.start : r.end].contiguous())

        handles = [r.blocks[21].register_forward_hook(inject)]
        try:
            for l in range(22, 28):
                a = r.blocks[l].self_attn
                handles.append(a.register_forward_pre_hook(pre, with_kwargs=True))
                for name in "qkv":
                    handles.append(
                        getattr(a, name + "_proj").register_forward_hook(save(name))
                    )
                handles.append(a.o_proj.register_forward_pre_hook(check))
            logits = r.run(edits=[[] for _ in range(18)])[0][:, 0].numpy()
        finally:
            for h in handles:
                h.remove()
        attention = torch.stack(rows, 1).cpu().numpy()
        print(i, gap, errors, flush=True)
        yield i, gap, attention, logits, errors, environment(start)


@app.local_entrypoint()
def main():
    DEST.mkdir(exist_ok=True)
    fit = json.loads((OUT / "fit.json").read_text())
    for i, gap, a, y, err, env in trace.remote_gen(
        fit["axes"][fit["name"]], fit["scale"]
    ):
        ref = json.loads((OUT / f"full{36 if i<60 else 60}_gap{gap}.json").read_text())
        orig = np.array(next(r["single"] for r in ref["rows"] if r["i"] == i))
        assert (
            a.shape == (18, 6, 28, 256)
            and np.isfinite(a).all()
            and a.min() >= 0
            and a.sum(-1).max() <= 1.00001
        )
        print(
            i,
            gap,
            np.abs(y - orig).max(),
            (y.argmax(1) != orig.argmax(1)).sum(),
            flush=True,
        )
        np.savez_compressed(
            DEST / f"{i}-{gap}.npz",
            attention=a,
            logits=y,
            errors=err,
            environment=json.dumps(env),
        )
