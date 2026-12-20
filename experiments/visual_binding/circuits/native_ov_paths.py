"""Separate weight changes, value changes and MLP responses on the same paired prompts."""

from pathlib import Path
import gzip, hashlib, json
from time import perf_counter
import modal
from experiments.visual_binding.circuits.native_write_paths import (
    OUT,
    SEED,
    READ_ONLY,
    gpu_options,
    model_args,
    receiver_scene,
    render_grid,
    QueryExperiment,
    questions,
    positions_by_site,
    COLORS_LIST,
    LAYERS,
)

app = modal.App("visual-binding-natural-ov")


def mixtures(runner, ref):
    import torch
    from transformers.models.qwen2_vl.modeling_qwen2_vl import apply_multimodal_rotary_pos_emb, repeat_kv

    paths = {}
    handles = []

    def bind(l):
        module = runner.blocks[l].self_attn
        buf = {}

        def pre(m, args, kwargs):
            buf["rope"] = kwargs["position_embeddings"]

        def projection(t):
            def hook(m, args, y):
                buf[t] = y

            return hook

        def before(m, args):
            pos = ref if l < 16 else args[0].shape[1] - 1
            q, k, v = [buf[t].view(4, -1, 28 if t == "q" else 4, 128).transpose(1, 2) for t in "qkv"]
            q, k = apply_multimodal_rotary_pos_emb(q, k, *buf["rope"], module.rope_scaling["mrope_section"])
            v = repeat_kv(v[:, :, : pos + 1], 7).float()
            p = (
                (q[:, :, pos : pos + 1].float() @ repeat_kv(k[:, :, : pos + 1], 7).float().mT) / 128**0.5
            ).softmax(-1)
            torch.testing.assert_close(
                v[1:, :, runner.start : runner.end],
                v[:1, :, runner.start : runner.end].expand(3, -1, -1, -1),
                atol=0.001,
                rtol=0.001,
            )
            indices = torch.arange(1, 4, device=v.device)
            zeros = torch.zeros_like(indices)
            for mode, d, s in [("forward", indices, zeros), ("reverse", zeros, indices)]:
                # Changes in the O-projection input relative to the native receiving query.
                original = args[0][s, pos].float()
                dest = args[0][d, pos].float()

                def term(w, val, sl=slice(None)):
                    return (w[..., sl] @ val[:, :, sl]).reshape(3, -1)

                shifts = dict(
                    weights=term(p[d] - p[s], v[s]),
                    values=term(p[s], v[d] - v[s]),
                    vision=term(p[d] - p[s], v[s], slice(runner.start, runner.end)),
                )
                if l >= 16:
                    word = slice(ref, ref + 1)
                    shifts["word_v"] = term(p[s], v[d] - v[s], word)
                    shifts["word"] = term(p[d], v[d], word) - term(p[s], v[s], word)
                    shifts["no_word"] = dest - original - shifts["word"]
                    shifts["no_vision"] = dest - original - shifts["vision"]
                for name, shift in shifts.items():
                    paths[mode, l, name] = torch.nn.functional.linear(
                        (original + shift).to(args[0].dtype), m.weight, m.bias
                    )
                paths[mode, l, "reconstruct"] = torch.nn.functional.linear(
                    term(p[d], v[d]).to(args[0].dtype), m.weight, m.bias
                )
            buf.clear()

        handles.append(module.register_forward_pre_hook(pre, with_kwargs=True))
        for t in "qkv":
            handles.append(getattr(module, t + "_proj").register_forward_hook(projection(t)))
        handles.append(module.o_proj.register_forward_pre_hook(before))

    try:
        for l in LAYERS:
            bind(l)
        logits, states = runner.run(
            record={("res", 12), ("res", 15)} | {(k, l) for k in ("attn", "mlp") for l in LAYERS}
        )
    finally:
        for handle in handles:
            handle.remove()
    return logits[0], states, paths


def scene(exp, i):
    import torch

    slots, objects, bg = receiver_scene(i, SEED)
    image = render_grid(slots, objects, bg)[0]
    prompts = questions(slots, objects, "shape")
    native = exp.runner(image, prompts)
    refs = positions_by_site(native, prompts, [o["shape"] for o in objects])["referent"][:, -1]
    assert refs.unique().numel() == 1 and native.inputs_base["attention_mask"].all()
    ref = int(refs[0])
    logits, states, paths = mixtures(native, ref)
    row = dict(index=i, objects=objects, bg=bg, slots=slots, logits=logits.tolist())
    indices = torch.arange(1, 4, device=refs.device)
    zeros = torch.zeros_like(indices)
    for mode, src, dst in [("forward", indices, zeros), ("reverse", zeros, indices)]:
        runner = exp.runner(image, [prompts[int(j)] for j in dst.tolist()])
        row[mode] = {}
        for site, pos, ls in [("ref", ref, range(13, 16)), ("last", -1, range(16, 22))]:
            coords = torch.full((3, 1), pos, device=refs.device)
            names = ["zero", "all", "blocked_mlp", "reconstruct", "weights", "values", "vision"]
            if site == "last":
                names += ["word_v", "word", "no_word", "no_vision"]
            edits = {}
            for name in names:
                group = []
                if name != "zero":
                    for l in ls:
                        if name in ("all", "blocked_mlp"):
                            value = states["attn", l][src, pos]
                        else:
                            value = paths[mode, l, name]
                        group.append(("attn", l, coords, value[:, None], None))
                        if name == "blocked_mlp":
                            group.append(("mlp", l, coords, states["mlp", l][dst, pos][:, None], None))
                edits[name] = group
            summary = {}
            for offset in range(0, len(names), 4):
                batch = names[offset : offset + 4]
                out = runner.run(
                    edits=[edits[n] for n in batch], prefix=(ls.start - 1, states["res", ls.start - 1][dst])
                )[0]
                summary.update(zip(batch, out.tolist()))
            row[mode][site] = summary
    return row


@app.function(**{**gpu_options, "volumes": READ_ONLY})
def run():
    start = perf_counter()
    exp = QueryExperiment(model_args(SEED))
    for i in range(52, 76):
        r = scene(exp, i)
        print("Scene", i, flush=True)
        yield dict(row=r, seconds=perf_counter() - start)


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
        (OUT / f"ov-{r['row']['index']}.json.gz").write_bytes(
            gzip.compress(json.dumps(r, allow_nan=False).encode(), mtime=0)
        )
