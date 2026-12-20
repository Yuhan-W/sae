"""Native L21 shared-value transport into late query matching, with held-out path edits."""

import hashlib
import json
from pathlib import Path
from time import perf_counter
import modal
from experiments.visual_binding.circuits.writer_alignment import (
    READ_ONLY,
    gpu_options,
    model_args,
    QueryExperiment,
    receiver_scene,
    render_grid,
    questions,
    positions_by_site,
    ROOT as PREVIOUS,
    key_contrast,
    diff,
    COLORS_LIST,
    READ,
)

app = modal.App("visual-binding-ov21")
SEED = 2026121503
DEV = 16
TOTAL = 40
ROOT = PREVIOUS.parent / "ov21"
HEADS = list(range(14, 21))


def project(x, b):
    return (x @ b.T) @ b


def fit(rows):
    import torch

    x = torch.cat([r["xy"] for r in rows]).double()
    z = torch.cat([r["swap"] for r in rows]).double()
    reg = torch.linalg.pinv(x) @ z
    raw = torch.cat([r["delta"] for r in rows]).double()
    s, v = torch.linalg.eigh(raw @ raw.T)
    svd = (v.flip(1)[:, :16].T @ raw) / s.flip(0)[:16, None].sqrt()
    torch.testing.assert_close(svd @ svd.T, torch.eye(16, dtype=z.dtype, device=z.device))
    space = torch.linalg.qr(reg.T).Q.T
    return dict(space=space.float(), reg=reg.float(), svd=svd.float())


def capture(exp, i):
    import torch
    from transformers.models.qwen2_vl.modeling_qwen2_vl import apply_multimodal_rotary_pos_emb, repeat_kv

    slots, items, bg = receiver_scene(i, SEED)
    im, masks = render_grid(slots, items, bg)
    prompts = questions(slots, items, "shape")
    runner = exp.runner(im, prompts)
    refs = positions_by_site(runner, prompts, [o["shape"] for o in items])["referent"][:, -1]
    assert refs.unique().numel() == 1 and runner.inputs_base["attention_mask"].all()
    ref = int(refs[0])
    keys, tables, w = key_contrast(runner, masks)
    block = runner.blocks[21]
    att = block.self_attn
    buf = {}

    def pre(m, args, kw):
        buf["rope"] = kw["position_embeddings"]

    def get(key):
        def save(m, args, y):
            buf[key] = y

        return save

    def mid(m, args):
        buf["mid"] = args[0].clone()

    handles = [
        att.register_forward_pre_hook(pre, with_kwargs=True),
        block.post_attention_layernorm.register_forward_pre_hook(mid),
        block.input_layernorm.register_forward_hook(get("norm")),
    ]
    handles.extend(getattr(att, t + "_proj").register_forward_hook(get(t)) for t in "qkv")
    try:
        logits, saved = runner.run(record={("res", 15), ("res", 20), ("head", 21)})
    finally:
        for handle in handles:
            handle.remove()
    q, k, v = [buf[t].view(4, -1, 28 if t == "q" else 4, 128).transpose(1, 2) for t in "qkv"]
    q, k = apply_multimodal_rotary_pos_emb(q, k, *buf["rope"], att.rope_scaling["mrope_section"])
    p = ((q[:, :, -1:].float() @ repeat_kv(k, 7).float().mT) / 128**0.5).softmax(-1).squeeze(2)[:, 14:21]
    shared = v[:, 2].float()
    h = saved["head", 21][:, -1].reshape(4, 28, 128).float()[:, 14:21]
    err = (p @ shared - h).norm() / h.norm()
    assert err < 0.012, err
    z = buf["norm"][:, ref].float()
    # Swap only the two shape labels in the image. The question and colors stay fixed.
    swapped = []
    for j in range(1, 4):
        changed = [o.copy() for o in items]
        changed[0]["shape"], changed[j]["shape"] = changed[j]["shape"], changed[0]["shape"]
        other = exp.runner(render_grid(slots, changed, bg)[0], prompts[:1])
        _, st = other.run(record={("res", 20)})
        swapped.append(block.input_layernorm(st["res", 20][:, ref].clone()).float()[0])
    data = dict(
        xy=torch.tensor(slots[1:], device=z.device, dtype=torch.float32),
        delta=diff(z),
        swap=torch.stack(swapped) - z[0],
        raw=diff(saved["res", 20][:, ref]),
        early=diff(saved["res", 15][:, ref]),
        logits=logits[0],
        p=p,
        v=shared,
        heads=h,
        mid=buf["mid"],
        prefix=saved["res", 20],
        keys=keys,
        tables=tables,
        w=w,
        ref=ref,
        vis=slice(runner.start, runner.end),
        err=float(err),
    )
    return (
        data,
        runner,
        dict(
            index=i, objects=items, slots=slots, bg=bg, ref=ref, logits=logits[0].tolist(), rebuild=float(err)
        ),
    )


def pullback(runner, d):
    import torch

    # Keep earlier projections fixed and differentiate only the suffix at the target state.
    x = d["mid"][1:].clone().requires_grad_()
    b = runner.blocks[21]
    h = x + b.mlp(b.post_attention_layernorm(x))
    pos = tuple(t[None, None].expand(3, 3, -1, -1) for t in d["tables"])
    qs = []
    for l in READ:
        block = runner.blocks[l]
        hook = block.self_attn.q_proj.register_forward_hook(lambda m, a, y: qs.append(y[:, -1]))
        try:
            h = block(h, position_embeddings=pos, use_cache=False)[0]
        finally:
            hook.remove()
    q = torch.stack(qs, 1).float().reshape(3, 6, 28, 128)
    grads = []
    for offset in (0, 1, 2):
        g = torch.autograd.grad(q, x, grad_outputs=d["keys"].roll(offset, 0), retain_graph=True)[0]
        grads.append(g[:, -1].float() / 168)
    return torch.stack(grads), q.detach()


def decompose(p, v, ref, vis):
    import torch

    a = p[:, :, ref, None]
    value = v[:, None, ref]
    word = diff(a * value)
    content = a[1:] * diff(value)
    gate = diff(a) * value[:1]
    torch.testing.assert_close(word, content + gate, atol=1e-5, rtol=1e-5)
    image = diff(p[:, :, vis] @ v[:, vis])
    total = diff(p @ v)
    return dict(
        word=word,
        content=content,
        gate=gate,
        image=image,
        other=total - word - image,
        total=total,
        unit=diff(value).expand_as(word),
    )


def measure(d, runner, basis, early_axes):
    import torch

    g, q = pullback(runner, d)
    att = runner.blocks[21].self_attn
    V = att.v_proj.weight[256:384].float()
    O = att.o_proj.weight.T.reshape(28, 128, -1)[14:21].float()
    p, v, ref = d["p"], d["v"], d["ref"]
    a = p[:, :, ref, None]
    natural = decompose(p, v, ref, d["vis"])
    delta = d["delta"]
    vdelta = diff(v[:, ref])
    recon = delta @ V.T
    ve = (recon - vdelta).norm() / vdelta.norm()
    assert ve < 0.02
    # Use a shared V-space input and test each O slice independently.
    x = dict(
        linear=delta,
        swap=d["swap"],
        space=project(delta, basis["space"]),
        coordinate=d["xy"] @ basis["reg"],
        residual=delta - project(delta, basis["space"]),
        early_axes=project(delta, early_axes),
    )
    for r in (2, 4, 8, 16):
        x[f"pc{r}"] = project(delta, basis["svd"][:r])
    terms = {**natural, **{name: (t @ V.T)[:, None] * a[1:] for name, t in x.items()}}
    # Truncating W_O W_V itself differs from truncating the observed inputs.
    for rank, space in basis["operator"].items():
        low = torch.einsum("tw,hwr->thr", delta, space)
        low = torch.einsum("thr,hrd->thd", low, space.transpose(-1, -2) @ V.T)
        terms[f"operator{rank}"] = low * a[1:]
    out = {name: torch.einsum("thd,hdw->thw", u, O) for name, u in terms.items()}
    # Save all contractions, including both alternative destinations.
    meta = dict(
        value_error=float(ve),
        attention=a.squeeze(-1).tolist(),
        norm=delta.norm(dim=-1).tolist(),
        before_cos=torch.nn.functional.cosine_similarity(delta, g[0], dim=-1).tolist(),
        early_cos=torch.nn.functional.cosine_similarity(d["early"], g[0], dim=-1).tolist(),
        raw_cos=torch.nn.functional.cosine_similarity(d["raw"], g[0], dim=-1).tolist(),
        q_gap=(q * d["keys"]).sum(-1).mean((1, 2)).tolist(),
        geometry={},
        inputs={},
    )
    for name, z in out.items():
        meta["geometry"][name] = dict(
            dot=torch.einsum("thw,ctw->cth", z, g).tolist(),
            cos=torch.nn.functional.cosine_similarity(z, g[0, :, None], dim=-1).tolist(),
            norm=z.norm(dim=-1).tolist(),
            combined_cos=torch.nn.functional.cosine_similarity(z[:, 4:].sum(1), g[0], dim=-1).tolist(),
            error=(z[:, 4:].sum(1) - out["content"][:, 4:].sum(1)).square().sum(-1).tolist(),
        )
    meta["output_energy"] = out["content"][:, 4:].sum(1).square().sum(-1).tolist()
    for name, t in x.items():
        meta["inputs"][name] = dict(
            error=(delta - t).square().sum(-1).tolist(),
            value_error=(vdelta - t @ V.T).square().sum(-1).tolist(),
        )
    meta["value_energy"] = vdelta.square().sum(-1).tolist()
    # Form coefficients for actual activation edits at the input to W_O.
    readback = torch.einsum("hdw,tw->thd", O, g[0])
    unit = torch.nn.functional.normalize(readback, dim=-1)
    proj = (terms["content"] * unit).sum(-1, keepdim=True) * unit
    terms["aligned"] = proj
    terms["off"] = terms["content"] - proj
    terms["full"] = diff(d["heads"])
    return meta, terms, g


def effects(runner, d, terms, g, i):
    import torch
    from transformers.models.qwen2_vl.modeling_qwen2_vl import apply_multimodal_rotary_pos_emb, repeat_kv

    p = d["p"]
    v = d["v"]
    ref = d["ref"]
    edits = {}

    def add(name, x, ids=(4, 5, 6)):
        z = torch.zeros_like(x)
        z[:, ids] = x[:, ids]
        edits[name] = z

    add("zero", torch.zeros_like(terms["word"]))
    for key, x in terms.items():
        if key != "unit":
            add(key, x)
    for r in (2, 4, 8, 16):
        for tag in ("pc", "operator"):
            add("restore_" + tag + str(r), terms["content"] - terms[tag + str(r)])
    add("except_word", terms["full"] - terms["word"])
    add("except_content", terms["full"] - terms["content"])
    for j in range(4, 7):
        add(f"h{j+14}", terms["content"], [j])
        add(f"peer{j-4}", terms["content"], [b for b in range(4) if b != j - 4])
    add("peer3", terms["content"], [0, 1, 2])
    add("equal_gate", terms["unit"] * p[1:, 4:, ref].mean(1)[:, None, None])
    add("peer_equal_gate", terms["unit"] * p[1:, 4:, ref].mean(1)[:, None, None], [0, 1, 2])
    add("restore_space", terms["content"] - terms["space"])
    add("restore_coordinate", terms["content"] - terms["coordinate"])
    add("restore_swap", terms["content"] - terms["swap"])
    add("restore_wrong", terms["content"] - terms["unit"].roll(1, 0) * p[1:, :, ref, None])
    # Matched random control in the pre-O head slice, orthogonal to the K pullback.
    gen = torch.Generator(device=p.device).manual_seed(SEED + i)
    r = torch.randn(terms["word"].shape, device=p.device, generator=gen)
    a = torch.nn.functional.normalize(terms["aligned"], dim=-1)
    r = torch.nn.functional.normalize(r - (r * a).sum(-1, keepdim=True) * a, dim=-1)
    add("random", r * terms["aligned"].norm(dim=-1, keepdim=True))
    for key in ("word", "content", "full"):
        add("amplify_" + key, -terms[key])
    # All four prompts replayed. Target rows subtract the measured contribution.
    result = {}
    names = list(edits)
    for start in range(0, len(names), 4):
        batch = names[start : start + 4]
        hooks = []
        reads = []

        def change(m, args):
            orig = args[0]
            y = orig.clone()
            t = y[:, -1, 14 * 128 : 21 * 128].reshape(len(batch), 4, 7, 128).float()
            t[:, 1:] -= torch.stack([edits[k] for k in batch])
            y[:, -1, 14 * 128 : 21 * 128] = t.flatten(0, 1).flatten(1)
            return (y,)

        def bind(l):
            cache = {}
            module = runner.blocks[l].self_attn

            def pre(m, args, kw):
                cache["r"] = kw["position_embeddings"]

            def query(m, args, y):
                cache["q"] = y

            def key(m, args, y):
                n, b, _ = y.shape
                q, k = apply_multimodal_rotary_pos_emb(
                    cache["q"].reshape(n, b, 28, 128).transpose(1, 2),
                    y.reshape(n, b, 4, 128).transpose(1, 2),
                    *cache["r"],
                    module.rope_scaling["mrope_section"],
                )
                s = (q[:, :, -1:].float() @ repeat_kv(k, 7).float().mT).squeeze(-2) / 128**0.5

                def gap(t, masks):
                    z = (t[..., d["vis"]] @ masks.T).reshape(-1, 4, 28, 4)[:, 1:].mean(2)
                    return z[:, :, 1:].diagonal(dim1=1, dim2=2) - z[:, :, 0]

                reads.append(torch.stack([gap(s, d["w"]), gap(s.softmax(-1), (d["w"] > 0).float())], -1))
                cache.clear()

            hooks.extend(
                [
                    module.register_forward_pre_hook(pre, with_kwargs=True),
                    module.q_proj.register_forward_hook(query),
                    module.k_proj.register_forward_hook(key),
                ]
            )

        try:
            hooks.append(runner.blocks[21].self_attn.o_proj.register_forward_pre_hook(change))
            for l in READ:
                bind(l)
            logits = runner.run(edits=[[] for _ in batch], prefix=(20, d["prefix"]))[0]
            maps = torch.stack(reads, 2)
            for j, k in enumerate(batch):
                result[k] = dict(logits=logits[j].tolist(), read=maps[j].tolist())
        finally:
            for hook in hooks:
                hook.remove()
    return result


def operator(exp):
    import torch

    att = exp.backend.model.model.language_model.layers[21].self_attn
    V = att.v_proj.weight[256:384].double()
    qv, rv = torch.linalg.qr(V.T)
    enc = att.o_proj.weight.reshape(3584, 28, 128).permute(1, 0, 2)[14:21].double()
    _, ro = torch.linalg.qr(enc)
    _, sing, vh = torch.linalg.svd(ro @ rv.T, full_matrices=False)
    space = qv @ vh.mT
    ratio = sing.square().cumsum(1) / sing.square().sum(1, keepdim=True)
    return {r: space[:, :, :r].float() for r in (2, 4, 8, 16)}, ratio[:, [1, 3, 7, 15]].tolist()


@app.function(**{**gpu_options, "volumes": READ_ONLY})
def run(axes):
    import torch, transformers

    start = perf_counter()
    exp = QueryExperiment(model_args(SEED))
    exp.backend.model.requires_grad_(False)
    axes = torch.linalg.qr(torch.tensor(axes, device="cuda", dtype=torch.float32)).Q.T
    train = []
    for i in range(TOTAL):
        d, runner, meta = capture(exp, i)
        if i < DEV:
            train.append({k: d[k] for k in ("xy", "swap", "delta")})
        else:
            if i == DEV:
                basis = fit(train)
                basis["operator"], spectrum = operator(exp)
            geo, terms, g = measure(d, runner, basis, axes)
            meta.update(geo=geo, outputs=effects(runner, d, terms, g, i), spectrum=spectrum)
        print("Measured", i, round(perf_counter() - start, 1), flush=True)
        yield dict(
            **meta,
            gpu=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            transformers=transformers.__version__,
            seconds=perf_counter() - start,
        )


@app.local_entrypoint()
def main():
    import numpy as np

    path = PREVIOUS.parent / "l15-spatial-write-axes.npy"
    ROOT.mkdir(exist_ok=True, parents=True)
    for row in run.remote_gen(np.load(path)):
        row.update(
            seed=SEED,
            revision=model_args(SEED).revision,
            model=model_args(SEED).model,
            axes=hashlib.sha256(path.read_bytes()).hexdigest(),
            code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            colors=COLORS_LIST,
        )
        (ROOT / f"group-{row['index']}.json").write_text(json.dumps(row, allow_nan=False))
