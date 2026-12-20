"""Collect cacheable competition scenes and test score paths on held-out groups."""

import io
import json
from pathlib import Path
from time import perf_counter

import modal

from experiments.visual_binding.modal_app import gpu_options, model_args
from experiments.visual_binding.spectral.query_function import COLORS_LIST, environment, render
from experiments.visual_binding.binding.selection_readout import READ_ONLY, positions_by_site
from experiments.visual_binding.steering.spatial_axes import QueryExperiment

ROOT = Path("output/binding_circuit/competition-audit")
SEED = 2026121404
DEV, TOTAL = 12, 48
PROMPT = "What color is the circle? Answer with one word."
LAYOUTS = ("diag", "row", "col", "far", "mid", "swap_far", "swap_mid", "swap_near")
app = modal.App("visual-binding-competition-audit")


def scenes(i):
    import numpy as np

    rng = np.random.default_rng([SEED, i])
    x, y = rng.integers(-28, 29, 2).tolist()
    sx, sy = 1 if i % 4 < 2 else -1, 1 if i % 4 in (0, 3) else -1
    horizontal = i % 2 == 0
    # Each four-group block crosses the two axes with both reference alignments.
    reference_horizontal = (i // 2) % 2 == 0
    origin = (x - 112 * sx, y) if reference_horizontal else (x, y - 112 * sy)
    block = np.random.default_rng([SEED, 100, i // 6])
    colors = np.roll(block.permutation(COLORS_LIST), i % 6).tolist()
    bg = str(rng.choice(["#ffffff", "#f3f3f3", "#e8e8e8"]))

    def radial(d):
        return (x + sx * d, y) if horizontal else (x, y + sy * d)

    coords = [
        (x + 128 * sx, y + 128 * sy),
        (x + 84 * sx, y),
        (x, y + 84 * sy),
        radial(168),
        radial(126),
        radial(168),
        radial(126),
        radial(84),
    ]
    images, masks = [], []
    for j, pt in enumerate(coords):
        r, c = ("square", "triangle") if j < 5 else ("triangle", "square")
        image, mask = render(
            [(x, y, 26, "round", colors[0]), (*origin, 26, r, colors[1]), (*pt, 26, c, colors[2])], bg
        )
        assert ((mask > 0).sum(0) <= 1).all()
        images.append(image)
        masks.append(mask)
    return (
        images,
        np.stack(masks),
        dict(
            group=i,
            colors=colors,
            bg=bg,
            target=[x, y],
            fixed=origin,
            moving=coords,
            near=1 if horizontal else 2,
        ),
    )


def pairs(meta):
    return [(0, 1), (0, 2), (3, meta["near"]), (5, 7), (3, 4), (4, meta["near"]), (5, 6), (6, 7)]


def archive(exp, i, reuse=False):
    import numpy as np
    import torch
    from transformers.models.qwen2_vl.modeling_qwen2_vl import apply_multimodal_rotary_pos_emb, repeat_kv

    images, masks, meta = scenes(i)
    # Run the eight different images together with identical tokenization.
    runner = exp.runner(images[0], [PROMPT])
    processor = exp.backend.processor
    text = processor.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}],
        tokenize=False,
        add_generation_prompt=True,
    )
    batch = processor(text=[text] * len(images), images=images, padding=True, return_tensors="pt")
    batch = {k: v.to(exp.backend.device) for k, v in batch.items()}
    assert (batch["input_ids"] == runner.inputs_base["input_ids"]).all() and batch["attention_mask"].all()
    ref = positions_by_site(runner, [PROMPT], ["circle"])["referent"][0, -1].item()
    meta.update(ref=ref, start=runner.start, end=runner.end)
    imagespan = slice(runner.start, runner.end)
    cache, hooks = {}, []

    def save(name, x):
        cache.setdefault(name, []).append(x.contiguous().clone())

    def pre(module, args, kw):
        if "cos" not in cache:
            for name, t in zip(("cos", "sin"), kw["position_embeddings"]):
                assert (t == t[:, :1]).all()
                save(name, t[:, :1])

    def record(name):
        def hook(module, args, out):
            save(name, out[:, -1] if name == "q" else out)

        return hook

    def residual(module, args, out):
        if reuse and "prefix" not in cache:
            save("prefix", out[0] if isinstance(out, tuple) else out)
        save("residual", (out[0] if isinstance(out, tuple) else out)[:, [ref, -1]])

    try:
        for layer in range(15, 28):
            block = runner.blocks[layer]
            hooks.append(block.register_forward_hook(residual))
            if layer == 15:
                continue
            attn = block.self_attn
            hooks.append(attn.register_forward_pre_hook(pre, with_kwargs=True))
            for name in "qkv":
                hooks.append(getattr(attn, name + "_proj").register_forward_hook(record(name)))
        logits = exp.backend.forward(batch, logit_start=-1)[0][:, -1, runner.candidates].float()
    finally:
        for hook in hooks:
            hook.remove()
    tables = [cache[k][0] for k in ("cos", "sin")]

    def rotate(x, pos):
        return apply_multimodal_rotary_pos_emb(
            x, x, *(t[..., pos, :] for t in tables), attn.rope_scaling["mrope_section"]
        )[0]

    if reuse:
        return runner, cache["prefix"][0], torch.stack(cache["q"], 1), masks, meta, logits
    scores, weights = [], []
    for q, k in zip(cache["q"], cache["k"]):
        q = rotate(q.reshape(8, 28, 1, 128), slice(-1, None))
        k = rotate(k.reshape(8, -1, 4, 128).transpose(1, 2), slice(None))
        k = repeat_kv(k, 7)
        s = (q.float() @ k.float().transpose(-2, -1)).squeeze(2) * attn.scaling
        scores.append(s[..., imagespan])
        weights.append(s.softmax(-1)[..., imagespan])

    def bits(x):
        assert x.dtype == torch.bfloat16
        return x.contiguous().view(torch.int16).cpu().numpy()

    buf = io.BytesIO()
    np.savez(
        buf,
        **{name: bits(torch.stack(cache[name], 1)) for name in ("q", "k", "v", "residual")},
        cos=tables[0].float().cpu().numpy(),
        sin=tables[1].float().cpu().numpy(),
        scores=torch.stack(scores, 1).cpu().numpy(),
        weights=torch.stack(weights, 1).cpu().numpy(),
        masks=masks,
        logits=logits.cpu().numpy(),
        meta=json.dumps(meta),
    )
    return buf.getvalue()


@app.function(**{**gpu_options, "volumes": READ_ONLY})
def collect_gpu(indices):
    start = perf_counter()
    exp = QueryExperiment()
    for i in indices:
        yield i, archive(exp, i), environment(start)
        print("Cached", i, flush=True)


@app.local_entrypoint()
def collect():
    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = dict(
        seed=SEED,
        revision=model_args(SEED).revision,
        model=model_args(SEED).model,
        dev=DEV,
        total=TOTAL,
        layouts=LAYOUTS,
        prompt=PROMPT,
        candidates=COLORS_LIST,
    )
    path = ROOT / "manifest.json"
    payload = json.dumps(cfg, indent=2)
    if path.exists() and path.read_text() != payload:
        raise ValueError("Incompatible archive")
    path.write_text(payload)
    indices = [i for i in range(TOTAL) if not (ROOT / f"group-{i}.npz").exists()]
    if indices:
        for i, binary, env in collect_gpu.remote_gen(indices):
            temp = ROOT / f"group-{i}.tmp"
            temp.write_bytes(binary)
            temp.replace(ROOT / f"group-{i}.npz")
            print(i, env, flush=True)


def cross_scores(z):
    """Compute every donor's visual scores against each receiver, checking native diagonals."""
    import torch

    def bf(k):
        return torch.from_numpy(z[k]).view(torch.bfloat16)

    def rotate(t, pos):
        half = t.shape[-1] // 2

        def table(k):
            parts = torch.from_numpy(z[k])[:, 0, pos].bfloat16().split([16, 24, 24] * 2, -1)
            return torch.cat([chunk[j % 3] for j, chunk in enumerate(parts)], -1)

        return t * table("cos") + torch.cat((-t[..., half:], t[..., :half]), -1) * table("sin")

    m = json.loads(str(z["meta"]))
    sl = slice(m["start"], m["end"])
    q = rotate(bf("q").reshape(8, 12, 28, 1, 128), slice(-1, None)).squeeze(-2).float()
    k = rotate(bf("k")[:, :, sl].reshape(8, 12, 256, 4, 128).transpose(2, 3), sl).float()
    scores = (
        torch.einsum("ilhgd,jlhpd->ijlhgp", q.reshape(8, 12, 4, 7, 128), k).reshape(8, 8, 12, 28, 256)
        / 128**0.5
    )
    ix = torch.arange(8)
    torch.testing.assert_close(scores[ix, ix], torch.tensor(z["scores"]), atol=0.002, rtol=0.0003)
    return scores


def rank_heads():
    import numpy as np
    import torch

    torch.set_num_threads(3)
    effects = []
    for i in range(DEV):
        with np.load(ROOT / f"group-{i}.npz") as z:
            scores = cross_scores(z)
            probs = torch.from_numpy(z["weights"]).double()
            mask = torch.tensor(z["masks"]).double()
            changes = []
            for f, n in pairs(json.loads(str(z["meta"])))[2:4]:

                def mass(d, r):
                    # Fixed native text denominator, with visual scores replaced.
                    w = probs[r] * (scores[d, r] - scores[r, r]).double().exp()
                    p = w / (1 - probs[r].sum(-1, keepdim=True) + w.sum(-1, keepdim=True))
                    return p @ (mask[r, 0] - mask[r, 2])

                changes.append((mass(n, n) - mass(f, n)) - (mass(n, f) - mass(f, f)))
            effects.append(torch.stack(changes).mean(0).numpy())
    profile = np.mean(effects, 0)
    chosen = np.zeros((12, 28), bool)
    chosen.flat[np.argsort(-profile.ravel())[:32]] = True
    controls = []
    for j in range(3):
        rng = np.random.default_rng([SEED, 101, j])
        r = np.zeros_like(chosen)
        for l in range(12):
            r[l, rng.choice(28, int(chosen[l].sum()), replace=False)] = True
        controls.append(r)
    return dict(chosen=chosen.tolist(), controls=np.array(controls).tolist(), profile=profile.tolist())


REGIONS = (
    "target",
    "fixed",
    "moving",
    "background",
    "empty",
    "heads",
    "random0",
    "random1",
    "random2",
    "heads_moving",
)
OV = ("v_target", "v_fixed", "v_moving", "v_bg", "v_text")
EDITS = ["self", "far", "near"] + [f"{op}_{region}" for region in REGIONS + OV for op in ("only", "remove")]


def plan_masks(masks, selection, i, r):
    import numpy as np

    t, f, m = masks[r] > 0
    bg = ~(t | f | m)
    empty = np.zeros(256, bool)
    rng = np.random.default_rng([SEED, 102, i, r])
    empty[rng.choice(np.flatnonzero(bg), m.sum(), replace=False)] = True
    regions = [t, f, m, bg, empty]
    heads = np.array(selection["chosen"])[:, :, None]
    part = [np.broadcast_to(a, (12, 28, 256)) for a in regions]
    part.extend(
        [
            np.broadcast_to(h, (12, 28, 256))
            for h in [heads, *(np.array(a)[:, :, None] for a in selection["controls"]), heads & m]
        ]
    )
    return np.stack(part), np.stack([t, f, m, bg])


def bind(attn, vis, donors, score_masks, value_masks, handles, summary):
    import torch
    from transformers.models.qwen2_vl.modeling_qwen2_vl import apply_multimodal_rotary_pos_emb, repeat_kv

    cache = {}

    def pre(module, args, kwargs):
        cache["tables"] = kwargs["position_embeddings"]

    def save(key):
        def hook(module, args, y):
            cache[key] = y

        return hook

    def apply(module, args):
        out = args[0]
        n, length, _ = out.shape
        full = n == len(EDITS)
        cos, sin = cache["tables"]
        sections = attn.rope_scaling["mrope_section"]
        q = cache["q"].reshape(n, length, 28, 128).transpose(1, 2)
        k, v = [repeat_kv(cache[key].reshape(n, length, 4, 128).transpose(1, 2), 7) for key in ("k", "v")]
        q, k = apply_multimodal_rotary_pos_emb(q, k, cos, sin, sections)
        d = donors.reshape(2, 28, 1, 128)
        d, _ = apply_multimodal_rotary_pos_emb(d, d, cos[:, :2, -1:], sin[:, :2, -1:], sections)
        scores = (q[:, :, -1:].float() @ k.float().transpose(-2, -1)).squeeze(-2) * attn.scaling
        raw = (d.float() @ k[:2, :, vis].float().transpose(-2, -1)).squeeze(-2) * attn.scaling
        live = scores.softmax(-1)
        dest = scores.clone()
        dest[1:, :, vis] = raw[0]
        dest[2, :, vis] = raw[1]
        if full:
            stop = 3 + 2 * len(REGIONS)
            dest[3:stop:2, :, vis] = torch.where(score_masks, raw[1], raw[0])
            dest[4:stop:2, :, vis] = torch.where(score_masks, raw[0], raw[1])
            dest[stop::2, :, vis] = raw[1]
            dest[stop + 1 :: 2, :, vis] = raw[0]
        p = dest.softmax(-1)
        if n == 8:
            # Swap image mass and within-image profile independently at live text scores.
            p[3:5] = swap_mass(dest[3:5], raw, vis)
            # Repeat far, near and live controls.
            dest[5:7, :, vis] = raw
            p[5:7] = dest[5:7].softmax(-1)
            p[7] = live[7]
        if full:
            # Swap weighted value contributions after normalization. Keep text and
            # visual values live. Other rows edit logits before normalization.
            rows = p[stop:]
            mixed = dest[stop:].clone()
            mixed[:, :, vis] = raw.repeat(len(OV), 1, 1)
            other = mixed.softmax(-1)
            which = torch.zeros((len(OV), length), dtype=torch.bool, device=out.device)
            which[:4, vis] = value_masks
            which[-1] = True
            which[-1, vis] = False
            p[stop:] = torch.where(which.repeat_interleave(2, 0)[:, None, :], rows, other)
        summary.append(p[:3, :, vis].clone())
        correction = ((p - live)[:, :, None] @ v.float()).reshape(n, -1)
        updated = out.clone()
        updated[:, -1] = (out[:, -1].float() + correction).to(out.dtype)
        return (updated,)

    handles.append(attn.register_forward_pre_hook(pre, with_kwargs=True))
    for key in "qkv":
        handles.append(getattr(attn, key + "_proj").register_forward_hook(save(key)))
    handles.append(attn.o_proj.register_forward_pre_hook(apply))


def evaluate(exp, i, selection):
    import torch
    import numpy as np

    runner, hidden, q, masks, meta, base = archive(exp, i, True)
    rows = []
    maps = []
    for j, (a, b) in enumerate(pairs(meta)):
        for r in (a, b):
            full = j in (2, 3)
            n = len(EDITS) if full else 3
            handles, summary = [], []
            sm, vm = (
                (torch.tensor(x, device=q.device) for x in plan_masks(masks, selection, i, r))
                if full
                else (None, None)
            )
            try:
                for layer in exp.layers:
                    l = layer - 16
                    bind(
                        runner.blocks[layer].self_attn,
                        slice(runner.start, runner.end),
                        q[[a, b], l],
                        sm[:, l] if full else None,
                        vm,
                        handles,
                        summary,
                    )
                logits = runner.run(edits=[[] for _ in range(n)], prefix=(15, hidden[r : r + 1]))[0][:, 0]
            finally:
                for hook in handles:
                    hook.remove()
            if j == 2 and r == b:
                # Verify replay against the existing visual-only Q transplant at matched batch size.
                from experiments.visual_binding.binding.readout_closure import bind_attention

                source = exp.source(q[[a, b] + [a] * (n - 2)].reshape(n, 12, 28, 128))
                handles = []
                try:
                    for layer in exp.layers:
                        edit = ("q_image_raw", "last", list(range(28)), exp.placeholder, source[layer], "all")
                        bind_attention(runner.blocks[layer].self_attn, runner, None, [edit], handles)
                    check = runner.run(edits=[[] for _ in range(n)], prefix=(15, hidden[r : r + 1]))[0][:, 0]
                finally:
                    for hook in handles:
                        hook.remove()
                torch.testing.assert_close(check[:2], logits[1:3], atol=0, rtol=0)
                native = runner.run(edits=[[] for _ in range(n)], prefix=(15, hidden[r : r + 1]))[0][:, 0]
                torch.testing.assert_close(native[0], logits[0], atol=0, rtol=0)
            att = torch.stack(summary, dim=1)
            assert torch.isfinite(att).all() and torch.isfinite(logits).all()
            maps.append(att.cpu().numpy())
            rows.append(logits.tolist())
    buf = io.BytesIO()
    np.savez_compressed(
        buf,
        attention=np.stack(maps),
        logits=json.dumps(rows),
        native=base.cpu().numpy(),
        meta=json.dumps(meta),
    )
    return buf.getvalue()


@app.function(**{**gpu_options, "volumes": READ_ONLY})
def evaluate_gpu(indices, selection):
    start = perf_counter()
    exp = QueryExperiment()
    for i in indices:
        yield i, evaluate(exp, i, selection), environment(start)
        print("Completed", i, environment(start), flush=True)


@app.local_entrypoint()
def intervene():
    selection = rank_heads()
    cfg = dict(edits=EDITS, selection=selection, seed=SEED, dev=DEV, total=TOTAL)
    path = ROOT / "heads.json"
    payload = json.dumps(cfg, indent=2)
    if path.exists() and path.read_text() != payload:
        raise ValueError("Incompatible head selection")
    path.write_text(payload)
    indices = [i for i in range(DEV, TOTAL) if not (ROOT / f"edit-{i}.npz").exists()]
    if indices:
        for i, binary, env in evaluate_gpu.remote_gen(indices, selection):
            temp = ROOT / f"edit-{i}.tmp"
            temp.write_bytes(binary)
            temp.replace(ROOT / f"edit-{i}.npz")
            print(i, env, flush=True)


def swap_mass(logits, raw, vis):
    """Rows: near image mass with far profile, far mass with near profile."""
    import torch

    adjusted = logits.clone()
    source = raw.flip(0)
    shift = source.logsumexp(-1, keepdim=True) - raw.logsumexp(-1, keepdim=True)
    adjusted[:, :, vis] = raw + shift
    return adjusted.softmax(-1)


@app.function(**{**gpu_options, "volumes": READ_ONLY})
def mass_gpu():
    import torch

    start = perf_counter()
    exp = QueryExperiment()
    for i in range(DEV, TOTAL):
        runner, h, q, masks, meta, base = archive(exp, i, True)
        rows = []
        for j, (a, b) in enumerate([*pairs(meta)[:4], (1, 2)]):
            for r in (a, b):
                handles, summary = [], []
                try:
                    for l in exp.layers:
                        bind(
                            runner.blocks[l].self_attn,
                            slice(runner.start, runner.end),
                            q[[a, b], l - 16],
                            None,
                            None,
                            handles,
                            summary,
                        )
                    logits = runner.run(edits=[[] for _ in range(8)], prefix=(15, h[r : r + 1]))[0][:, 0]
                finally:
                    for hook in handles:
                        hook.remove()
                torch.testing.assert_close(logits[:1], logits[-1:], rtol=0, atol=0)
                torch.testing.assert_close(logits[1:3], logits[5:7], rtol=0, atol=0)
                rows.append(logits.tolist())
        print("Mass", i, environment(start), flush=True)
        yield i, dict(rows=rows, meta=meta, env=environment(start))


@app.local_entrypoint()
def mass():
    for i, result in mass_gpu.remote_gen():
        (ROOT / f"mass-{i}.json").write_text(json.dumps(result, allow_nan=False))
