"""Matched address geometry for an instruction checkpoint and fresh full Qwen2-VL initializations."""

import json
from time import perf_counter
import modal
import numpy as np
from experiments.visual_binding.duality import native_duality as nd
from experiments.visual_binding.duality.native_duality import dw, ad, f
from experiments.visual_binding.circuits.key_write import rotate

app = modal.App("address-alignment")
CACHE = nd.CACHE.parent / "address-alignment"
OUT = nd.OUT.parent / "address-alignment"
SEEDS = [2026122201, 2026122202, 2026122203]
NAMES = ["trained"] + [f"init{i}" for i in range(3)]
P = nd.POINTS
IDS = nd.assignments()
# Two colors per shape reserved for deriving commands. The remaining 16 pairs are receivers.
FIT = np.array([i for i in range(24) if (i % 6 - 2 * (i // 6)) % 6 < 2])
TEST = np.setdiff1d(np.arange(24), FIT)


def build(name):
    import torch
    from transformers import Qwen2VLForConditionalGeneration, Qwen2VLConfig
    from experiments.visual_binding.model import Backend

    args = f.model_args(nd.SEED)
    if name == "trained":
        backend = f.QueryExperiment(args).backend
    else:
        seed = SEEDS[int(name[-1])]
        torch.manual_seed(seed)
        config = Qwen2VLConfig.from_pretrained(args.model, revision=args.revision)
        config._attn_implementation = "sdpa"
        # Keep the rotary frequency buffers in float32, as in from_pretrained.
        with torch.device("cuda"):
            model = Qwen2VLForConditionalGeneration(config)
        model.to(device="cuda")
        for param in model.parameters():
            param.data = param.data.bfloat16()
        print(
            "buffers",
            [(k, str(v.dtype)) for k, v in model.named_buffers() if "inv_freq" in k],
            flush=True,
        )
        backend = Backend(model, Backend.load_processor(args.model, args.revision, 448))
    model = backend.model
    model.requires_grad_(False)
    audit = {
        k: float(p.flatten()[:65536].float().std())
        for k, p in model.named_parameters()
        if k
        in [
            "model.visual.patch_embed.proj.weight",
            "model.language_model.embed_tokens.weight",
            "model.language_model.layers.16.self_attn.q_proj.weight",
            "model.language_model.layers.16.self_attn.k_proj.weight",
            "lm_head.weight",
        ]
    }
    assert len(audit) >= 4 and min(audit.values()) > 0
    print(name, audit, flush=True)
    return backend, audit


def batches(backend, tab):
    import torch

    proc = backend.processor
    model = backend.model
    cand = [x[0] for x in backend.candidate_ids(list(f.COLORS_LIST))]
    cache = {}
    handles = []

    def tables(m, args, kwargs):
        cache["rot"] = []
        for x in kwargs["position_embeddings"]:
            parts = x.split([16, 24, 24] * 2, -1)
            z = torch.cat([a[i % 3] for i, a in enumerate(parts)], -1)
            cache["rot"].append(z)

    blocks = model.model.language_model.layers
    handles.append(
        blocks[16].self_attn.register_forward_pre_hook(tables, with_kwargs=True)
    )

    def key(m, args, z):
        raw = (
            z[:, cache["start"] : cache["start"] + 256]
            .reshape(len(z), 256, 4, 128)
            .transpose(1, 2)
        )
        rot = rotate(
            raw,
            [a[:, None, cache["start"] : cache["start"] + 256] for a in cache["rot"]],
        )
        for n, v in [("k", rot), ("pre", raw)]:
            cache[n].append(
                torch.einsum("bi,bgid->bgd", cache["mask"], v.float()) / 128**0.5
            )

    def query(m, args, z):
        raw = z[:, -1].reshape(len(z), 4, 7, 128)
        # Keep grouped pre-rotation Q to compare with earlier cached measurements.
        cache["q"].append(raw.float().mean(2))

    for b in blocks[16:]:
        handles.append(b.self_attn.q_proj.register_forward_hook(query))
        handles.append(b.self_attn.k_proj.register_forward_hook(key))

    def run(rows):
        images, ps, masks = zip(*rows)
        texts = [
            proc.apply_chat_template(
                [
                    dict(
                        role="user",
                        content=[dict(type="image"), dict(type="text", text=p)],
                    )
                ],
                tokenize=False,
                add_generation_prompt=True,
            )
            for p in ps
        ]
        inputs = proc(
            text=texts, images=list(images), padding=True, return_tensors="pt"
        ).to("cuda")
        visual = inputs["input_ids"] == model.config.image_token_id
        start = int(visual[0].nonzero()[0].item())
        assert (
            visual[:, start : start + 256].all()
            and (visual.sum(1) == 256).all()
            and inputs["attention_mask"].all()
        )
        cache.update(q=[], k=[], pre=[], start=start, mask=nd.tensor(np.stack(masks)))
        logits = backend.forward(inputs, logit_start=-1)[0][:, -1, cand].float()
        torch.testing.assert_close(
            torch.stack([z[0, -1] for z in cache["rot"]]).float(), tab, atol=0, rtol=0
        )
        data = [torch.stack(cache[k], 1).flatten(1) for k in ["q", "k", "pre"]] + [
            logits
        ]
        assert all(torch.isfinite(v).all() for v in data)
        return [v.cpu().numpy() for v in data]

    def all_rows():
        for i in IDS:
            for x, y in P:
                im, ps, w = dw.image(i, x, y, 1)
                yield im, ps[0], w
        for i in range(48):
            im, ps, masks, _ = nd.grid(i)
            for p, m in zip(ps, masks):
                yield im, p, m / m.sum()
        for i in IDS:
            slots, objects, _ = f.receiver_scene(i, dw.SEED)
            question = f.questions(slots, objects, "shape")[1]
            for x, y in 3 * dw.D:
                im, _, w = dw.image(i, x, y, 1)
                yield im, question, w

    try:
        batch = []
        for row in all_rows():
            batch.append(row)
            if len(batch) == 12:
                yield run(batch)
                batch = []
        assert not batch
    finally:
        for h in handles:
            h.remove()


@app.function(**{**f.opts, "memory": 65536, "cpu": 6})
def collect_gpu(name, t):
    import torch

    torch.set_num_threads(6)
    start = perf_counter()
    backend, audit = build(name)
    print(name, "ready", f.environment(start), flush=True)
    with torch.inference_mode():
        rows = []
        for j, row in enumerate(batches(backend, nd.tensor(t))):
            rows.append(row)
            if j % 30 == 0:
                print(name, j, f.environment(start), flush=True)
    result = {
        k: np.concatenate(z) for k, z in zip(["q", "k", "pre", "logits"], zip(*rows))
    }
    return (
        name,
        result,
        dict(
            audit=audit,
            env=f.environment(start),
            model=f.model_args(nd.SEED).model,
            revision=f.model_args(nd.SEED).revision,
        ),
    )


@app.local_entrypoint()
def collect():
    CACHE.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    missing = [n for n in NAMES if not (CACHE / f"{n}.npz").exists()]
    jobs = [collect_gpu.spawn(n, ad.tables()) for n in missing]
    for job in jobs:
        n, data, meta = job.get()
        np.savez_compressed(CACHE / f"{n}.npz", **data)
        (OUT / f"{n}.json").write_text(json.dumps(meta, indent=2))
        print(n, meta, flush=True)
