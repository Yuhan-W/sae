"""Key-derived visual queries and residual writes versus paired native contrasts."""

import hashlib
import json
from pathlib import Path
from time import perf_counter
import modal
from experiments.visual_binding.modal_app import gpu_options, model_args
from experiments.visual_binding.steering.native_binding_ablation import receiver_scene
from experiments.visual_binding.steering.native_query_translation import OUTPUT, load_fit
from experiments.visual_binding.binding.selection_readout import READ_ONLY, positions_by_site, Runner
from experiments.visual_binding.steering.spatial_axes import COLORS_LIST, QueryExperiment, questions, render_grid

app = modal.App("visual-binding-key-write")
SEED = 20261215
ROOT = OUTPUT / "key-write"
DEV = 4


def unit(x):
    return x / x.flatten(1).norm(dim=1).clamp_min(1e-20).reshape(-1, *([1] * (x.ndim - 1)))


def rotate(x, tables, inverse=False):
    import torch

    c, s = tables
    half = x.shape[-1] // 2
    return x * c + torch.cat((-x[..., half:], x[..., :half]), -1) * s * (-1 if inverse else 1)


def fields(q, k, masks, vis):
    """q: depth x heads x d. k: depth x heads x sequence x d, scaled in raw Q coordinates."""
    import torch

    s = (k @ q[..., None]).squeeze(-1)
    p = s.softmax(-1)[..., vis]
    a = k[..., vis, :]
    pooled = torch.einsum("tn,lhnd->tlhd", masks / masks.sum(1, keepdim=True), a)
    mu = (p[..., None] * a).sum(-2)
    g = pooled[1:] - mu
    cov = (a.mT @ (a * p[..., None])) - mu[..., None] * mu[..., None, :]
    # One common ridge across heads, proportional to the mean per-coordinate curvature.
    reg = cov.diagonal(dim1=-2, dim2=-1).mean() * 0.1
    sol = torch.linalg.solve(
        cov + torch.eye(q.shape[-1], device=q.device) * reg, g.permute(1, 2, 3, 0)
    ).permute(3, 0, 1, 2)
    return dict(key=pooled[1:], contrast=pooled[1:] - pooled[0], gradient=g, natural=sol), p, float(reg)


def kl(u, p):
    import torch

    return torch.logaddexp(
        (1 - p.double().sum(-1)).clamp_min(0).log(), torch.logsumexp(p.double().log() + u.double(), -1)
    ) - (p.double() * u).sum(-1)


def match_kl(u, p, budget):
    import torch

    lo = torch.zeros_like(budget)
    hi = torch.ones_like(lo)

    def score(scale):
        return kl(u * scale[:, None, None, None], p).mean((1, 2))

    for _ in range(14):
        hi = torch.where(score(hi) < budget, 2 * hi, hi)
    for _ in range(22):
        mid = (lo + hi) / 2
        less = score(mid) < budget
        lo = torch.where(less, mid, lo)
        hi = torch.where(less, hi, mid)
    torch.testing.assert_close(score(hi), budget, rtol=0.001, atol=1e-7)
    return hi.float()


def capture(exp, runner, ref, keys):
    import torch

    handles = []
    tables = []

    def pre(module, args, kwargs):
        if not tables:
            for t in kwargs["position_embeddings"]:
                chunks = t[:, 0].split([16, 24, 24] * 2, -1)
                tables.append(torch.cat([c[j % 3] for j, c in enumerate(chunks)], -1))

    handles.append(runner.blocks[16].self_attn.register_forward_pre_hook(pre, with_kwargs=True))
    ks = []
    if keys:
        for l in exp.layers:
            handles.append(
                runner.blocks[l].self_attn.k_proj.register_forward_hook(
                    lambda m, a, y: ks.append(y[0].clone())
                )
            )
    try:
        logits, states = runner.run(
            record={("res", l) for l in [14, 15, 20, 21]} | {("q", l) for l in exp.layers}
        )
    finally:
        for handle in handles:
            handle.remove()
    q = torch.stack([states["q", l][:, -1] for l in exp.layers], 1).float().reshape(-1, 12, 28, 128)
    hs = {l: states["res", l][:, ref if l < 20 else -1].float() for l in (14, 15, 20, 21)}
    out = dict(logits=logits[0], q=q, h=hs)
    if keys:
        kt = torch.stack(ks).reshape(12, -1, 4, 128).transpose(1, 2)
        rot = rotate(kt, tables).float().repeat_interleave(7, 1)
        out.update(
            k=rotate(rot, [t[-1:].float() for t in tables], True) / 128**0.5,
            tables=[t.clone() for t in tables],
            prefix=states["res", 15][:1].clone(),
        )
    return out


def pullback(exp, base, ref, directions):
    import torch

    h = base["prefix"].expand(3, -1, -1).clone().requires_grad_()
    src = h
    qs = []
    handles = []
    pos = tuple(t[None, None].expand(3, 3, -1, -1) for t in base["tables"])
    # Reproduce the three mRoPE sections at all three table indices.
    try:
        for l in exp.layers:
            block = exp.backend.model.model.language_model.layers[l]
            handles.append(block.self_attn.q_proj.register_forward_hook(lambda m, a, y: qs.append(y[:, -1])))
            h = block(h, position_embeddings=pos, use_cache=False)[0]
            if l == 21:
                last = h
    finally:
        for handle in handles:
            handle.remove()
    q = torch.stack(qs, 1).float().reshape(3, 12, 28, 128)
    diff = (q.detach() - base["q"][0]).flatten(1).norm(dim=1) / base["q"][0].norm()
    assert diff.max() < 0.02, diff
    b, c = {}, {}
    for name, v in directions.items():
        dx, dy = torch.autograd.grad(q, (src, last), grad_outputs=unit(v), retain_graph=True)
        b[name] = dy[:, -1].float()
        c[name] = dx[:, ref].float()
    return b, c, float(diff.max())


def local_inverse(block, h, d):
    """Transpose and ridge inversion of the full L22 raw Q Jacobian, including RMSNorm."""
    import torch

    norm = block.input_layernorm
    scale = (h.square().mean() + norm.variance_epsilon).rsqrt()
    w = block.self_attn.q_proj.weight.float() * norm.weight.float() * scale
    j = w - (w @ h)[:, None] * h[None, :] * (scale.square() / len(h))
    rhs = j.T @ d.flatten(1).T
    gram = j.T @ j
    gram.diagonal().add_(gram.diagonal().mean() * 0.1)
    return rhs.T, torch.linalg.solve(gram, rhs).T


def apply_query(module, vis, donor, handles):
    import torch

    buf = {}

    def pre(m, args, kwargs):
        for key, t in zip(("cos", "sin"), kwargs["position_embeddings"]):
            chunks = t[:, 0].split([16, 24, 24] * 2, -1)
            buf[key] = torch.cat([c[j % 3] for j, c in enumerate(chunks)], -1)

    def hook(key):
        def get(m, args, y):
            buf[key] = y

        return get

    def change(m, args):
        out = args[0]
        n, length, _ = out.shape
        tables = [buf["cos"], buf["sin"]]
        q = buf["q"][:, -1].reshape(n, 28, 128)
        k, v = [buf[key].reshape(n, length, 4, 128).transpose(1, 2) for key in ("k", "v")]
        k = rotate(k, tables).float().repeat_interleave(7, 1)

        def logits(raw):
            qr = rotate(raw, [t[-1] for t in tables])
            return (k @ qr.float().unsqueeze(-1)).squeeze(-1) / 128**0.5

        old = logits(q)
        edited = old.clone()
        edited[..., vis] = logits(donor.to(q.dtype))[..., vis]
        delta = edited.softmax(-1) - old.softmax(-1)
        updated = out.clone()
        updated[:, -1] = out[:, -1].float() + (
            delta.unsqueeze(-2) @ v.float().repeat_interleave(7, 1)
        ).reshape(n, -1)
        return (updated,)

    handles.append(module.register_forward_pre_hook(pre, with_kwargs=True))
    for key in "qkv":
        handles.append(getattr(module, key + "_proj").register_forward_hook(hook(key)))
    handles.append(module.o_proj.register_forward_pre_hook(change))


def replay(runner, base, ref, site, edits):
    import torch

    names = list(edits)
    out = {}
    for start in range(0, len(names), 5):
        batch = names[start : start + 5]
        handles = []
        n = len(batch) * 3
        vals = torch.cat([edits[name] for name in batch])
        state = base["prefix"].expand(n, -1, -1).clone()
        if site == "C":
            state[:, ref] = base["h"][15][0] + vals
        if site == "B":

            def inject(m, args, y):
                tmp = y[0].clone()
                tmp[:, -1] = base["h"][21][0] + vals
                return (tmp, *y[1:])

            handles.append(runner.blocks[21].register_forward_hook(inject))
        if site == "A":
            for j in range(12):
                apply_query(
                    runner.blocks[16 + j].self_attn,
                    slice(runner.start, runner.end),
                    base["q"][0, j] + vals[:, j],
                    handles,
                )
        try:
            # Runner repeats a single prefix, so supply the batched state via a block hook after prefix replay.
            if site == "C":

                def write(m, args, y):
                    return (state, *y[1:])

                handles.append(runner.blocks[15].register_forward_hook(write))
            logits = runner.run(edits=[[] for _ in range(n)], prefix=(15, base["prefix"]))[0][:, 0]
        finally:
            for handle in handles:
                handle.remove()
        out.update(zip(batch, logits.reshape(-1, 3, 6).tolist()))
    return out


def scene(exp, i, axes, budgets):
    import torch

    slots, objects, bg = receiver_scene(i, SEED)
    image, masks = render_grid(slots, objects, bg)
    prompts = questions(slots, objects, "shape")
    native = exp.runner(image, prompts)
    refs = positions_by_site(native, prompts, [o["shape"] for o in objects])["referent"][:, -1]
    assert refs.unique().numel() == 1 and native.inputs_base["attention_mask"].all()
    ref = int(refs[0])
    base = capture(exp, native, ref, True)
    receiver = exp.runner(image, prompts[:1])
    assert receiver.start == native.start and torch.equal(
        receiver.inputs_base["input_ids"], native.inputs_base["input_ids"][:1]
    )
    swapped = []
    for j in range(1, 4):
        changed = [o.copy() for o in objects]
        changed[0]["shape"], changed[j]["shape"] = changed[j]["shape"], changed[0]["shape"]
        im = render_grid(slots, changed, bg)[0]
        swapped.append(capture(exp, exp.runner(im, prompts[:1]), ref, False))
    vis = slice(receiver.start, receiver.end)
    device = base["q"].device
    mask = torch.tensor(masks, device=device, dtype=torch.float32)
    a, p, reg = fields(base["q"][0], base["k"], mask, vis)
    b, c, diff = pullback(exp, base, ref, a)
    b["transpose"], b["ridge"] = local_inverse(receiver.blocks[22], base["h"][21][0], a["gradient"][:, 6])
    raw = base["q"][1:] - base["q"][0]
    a["coordinate"] = (torch.tensor(slots[1:], device=device, dtype=torch.float32) @ axes.T).reshape_as(raw)
    plane = torch.linalg.qr(axes).Q
    a["projected"] = ((raw.flatten(1) @ plane) @ plane.T).reshape_as(raw)
    row = dict(
        index=i,
        objects=objects,
        slots=slots,
        bg=bg,
        ref=ref,
        reg=reg,
        trace_error=diff,
        native=base["logits"].tolist(),
        swapped=torch.cat([s["logits"] for s in swapped]).tolist(),
    )

    def score(v):
        return (base["k"][..., vis, :] @ v.unsqueeze(-1)).squeeze(-1)

    def cos(x, y):
        return (unit(x) * unit(y)).flatten(1).sum(1).tolist()

    for site, vecs, l in [("A", a, None), ("B", b, 21), ("C", c, 15)]:
        native_delta = raw if not l else base["h"][l][1:] - base["h"][l][0]
        swap_delta = (
            torch.cat([s["q"] for s in swapped]) - base["q"][0]
            if not l
            else torch.cat([s["h"][l] for s in swapped]) - base["h"][l][0]
        )
        refs = {"native": native_delta, "swap": swap_delta}
        if l:
            refs["update"] = native_delta - (base["h"][l - 1][1:] - base["h"][l - 1][0])
            refs["swap_update"] = swap_delta - (
                torch.cat([s["h"][l - 1] for s in swapped]) - base["h"][l - 1][0]
            )
        norm = native_delta.flatten(1).norm(dim=1)
        shape = [3] + [1] * (native_delta.ndim - 1)
        gen = torch.Generator(device=device).manual_seed(SEED + 10 * i + ord(site))
        vecs["random"] = torch.randn(native_delta.shape, device=device, generator=gen)
        vecs["wrong"] = vecs["gradient"].roll(1, 0)
        vecs["reverse"] = -vecs["gradient"]
        vecs.update(refs)
        logs = {}
        edits = {"zero": torch.zeros_like(native_delta), **refs}
        if site == "A":
            budget = kl(score(raw), p).mean((1, 2))
        for name, v in vecs.items():
            u = unit(v)
            logs[name] = dict(
                norm=v.flatten(1).norm(dim=1).tolist(), **{k: cos(v, w) for k, w in refs.items()}
            )
            if name in refs:
                continue
            matched = u * norm.reshape(shape)
            edits[name] = matched
            if budgets and name not in ("projected", "reverse"):
                edits[name + "_fixed"] = u * budgets[site]
            if site == "A":
                us = score(matched)
                logs[name]["kl"] = kl(us, p).mean((1, 2)).tolist()
                scale = match_kl(us, p, budget)
                logs[name]["kl_scale"] = scale.tolist()
                edits[name + "_kl"] = matched * scale.reshape(shape)
                if name == "projected":
                    edits["projection_raw"] = v
        if site == "A":
            row["kl"] = budget.tolist()
        row[site] = dict(alignment=logs, logits=replay(receiver, base, ref, site, edits))
    return row


@app.function(**{**gpu_options, "volumes": READ_ONLY})
def run(axes, count):
    import torch, numpy as np, transformers

    start = perf_counter()
    exp = QueryExperiment(model_args(SEED))
    exp.backend.model.requires_grad_(False)
    axes = torch.tensor(axes, dtype=torch.float32, device=exp.backend.device)
    rows = []
    budgets = None
    for i in range(count):
        if i == DEV:
            budgets = {s: float(np.mean([r[s]["alignment"]["native"]["norm"] for r in rows])) for s in "ABC"}
        r = scene(exp, i, axes, budgets)
        rows.append(r)
        print("Scene", i, "seconds", round(perf_counter() - start, 2), flush=True)
        yield dict(
            row=r,
            seconds=perf_counter() - start,
            budgets=budgets,
            gpu=torch.cuda.get_device_name(),
            torch=str(torch.__version__),
            transformers=transformers.__version__,
            peak=torch.cuda.max_memory_allocated(),
        )


@app.local_entrypoint()
def main(count: int = 28):
    axes, meta = load_fit()
    ROOT.mkdir(exist_ok=True, parents=True)
    for obj in run.remote_gen(axes, count):
        obj.update(
            seed=SEED,
            dev=DEV,
            model=model_args(SEED).model,
            revision=model_args(SEED).revision,
            colors=COLORS_LIST,
            meta=meta,
            code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        )
        (ROOT / f"group-{obj['row']['index']}.json").write_text(json.dumps(obj, allow_nan=False))
