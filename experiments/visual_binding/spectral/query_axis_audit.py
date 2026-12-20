"""Fit spatial query edits on cardinal targets and evaluate held-out compositions."""
import gzip
import hashlib
import io
import json
from pathlib import Path
from time import perf_counter

import modal

from experiments.visual_binding.modal_app import gpu_options, model_args
from experiments.visual_binding.steering.native_binding_ablation import receiver_scene
from experiments.visual_binding.steering.native_query_translation import OUTPUT, load_fit
from experiments.visual_binding.binding.readout_closure import run_trace
from experiments.visual_binding.binding.selection_readout import READ_ONLY
from experiments.visual_binding.steering.spatial_axes import (
    COLORS_LIST, QueryExperiment, fit, fit_controls, questions, render_grid, scene,
)

app = modal.App("visual-binding-query-axis-audit")
ROOT = OUTPUT / "query-axis-audit"
SEED = 2026121401
CARDINAL = ((-1, 0), (1, 0), (0, -1), (0, 1))
BATCH = 16


def effective_keys(exp, runner):
    """Pull rotated visual keys back through the final-token rotation."""
    import torch
    from transformers.models.qwen2_vl.modeling_qwen2_vl import apply_multimodal_rotary_pos_emb

    tables = {}
    def capture(module, args, kwargs):
        tables["cos"], tables["sin"] = kwargs["position_embeddings"]

    attn = runner.blocks[exp.layers[0]].self_attn
    handle = attn.register_forward_pre_hook(capture, with_kwargs=True)
    try:
        logits, trace, _ = run_trace(runner, None, [exp.placeholder]*2, exp.heads,
                                      capture=True, capture_head_attention=True)
    finally:
        handle.remove()
    cos, sin = (tables[k][..., :1, -1:, :].float() for k in ("cos", "sin"))
    keys = torch.stack([trace[l]["k"][0] for l in exp.layers]).float()
    # Same prompt length and position IDs in all three rows and all layers.
    sections = attn.rope_scaling["mrope_section"]
    back, _ = apply_multimodal_rotary_pos_emb(keys, keys, cos, -sin, sections)
    q = exp.queries(trace)
    forward, _ = apply_multimodal_rotary_pos_emb(q[0, :, :, None], q[0, :, :, None], cos, sin, sections)
    torch.testing.assert_close((forward @ keys.transpose(-2, -1)),
                               q[0, :, :, None] @ back.transpose(-2, -1), atol=.001, rtol=.001)
    p = torch.stack([trace[l]["head_attention"] for l in exp.layers], 1)
    return q, back * attn.scaling, p, logits


def fisher(keys, p):
    """Visual block of the full softmax Fisher. Text logit perturbations are zero."""
    weighted = keys * p[..., None]
    mean = weighted.sum(-2, keepdim=True)
    return weighted.transpose(-2, -1) @ keys - mean.transpose(-2, -1) @ mean


def original_design(exp, original):
    import torch

    queries, coords, groups, diffs = [], [], [], []
    h = (len(exp.layers), *exp.shape)
    gram = torch.zeros((2, *h, h[-1]), dtype=torch.float64, device=exp.backend.device)
    rhs = torch.zeros((2, *h, 1), dtype=gram.dtype, device=gram.device)
    correct = 0
    for i in range(24):
        slots, objects, bg = scene(i, 0)
        for rotation in range(4):
            objs = objects[rotation:] + objects[:rotation]
            image = render_grid(slots, objs, bg)[0]
            prompts = questions(slots, objs[:3], "shape")
            runner = exp.runner(image, prompts)
            assert runner.inputs_base["attention_mask"].all()
            q, keys, p, logits = effective_keys(exp, runner)
            queries.append(q.cpu())
            coords.extend(slots[:3])
            groups.extend([i]*3)
            correct += sum(COLORS_LIST[idx] == obj["color"] for idx, obj in zip(logits.argmax(-1), objs))
            delta = torch.stack([(q[j]-q[0])*slots[j][j-1] for j in (1, 2)])
            diffs.append(delta.cpu().flatten(1))
            # Average local metrics at the two endpoints of each contrast.
            g = torch.stack([fisher(keys, prob) for prob in p]).double()
            g = (g[:1] + g[1:])/2
            gram += g
            rhs += g @ delta.double().unsqueeze(-1)
    ols, _ = fit(torch.cat(queries), torch.tensor(coords).float(), torch.tensor(groups))
    diff = torch.stack(diffs).double()
    paired = diff.mean(0).T
    # Shrink the Fisher solution toward the unweighted paired mean, per head.
    ridge = gram.diagonal(dim1=-1, dim2=-2).mean(-1, keepdim=True).unsqueeze(-1).clamp_min(1e-12)
    prior = paired.T.reshape_as(rhs).to(gram.device)
    matrix = (gram + gram.transpose(-2, -1))/2 + ridge*torch.eye(h[-1], device=gram.device)
    target = rhs + ridge*prior
    solution = torch.linalg.solve(matrix, target)
    torch.testing.assert_close(matrix @ solution, target, atol=1e-7, rtol=1e-5)
    # Regularized inverse within-axis scatter in sample space (Woodbury).
    residual = (diff - diff.mean(0)).flatten(0, 1)
    kernel = residual @ residual.T
    white = paired - residual.T @ torch.linalg.solve(
        kernel + kernel.diag().mean()*torch.eye(len(kernel), dtype=kernel.dtype), residual @ paired)
    info = dict(train_correct=correct, ols_relative_error=float((ols-original).norm()/original.norm()),
                paired_relative_error=float((paired-ols).norm()/ols.norm()))
    print("Original design", info, flush=True)
    return dict(original=original, paired=paired.float(), whitened=white.float(),
                fisher=solution.cpu().reshape(2, -1).T.float()), info


def contrasts(exp):
    import torch

    symmetric, motion = [], []
    for i in range(24):
        _, objs, bg = receiver_scene(i, SEED)
        center = dict(shape="pentagon", color=next(c for c in COLORS_LIST if c not in [o["color"] for o in objs]))
        for r in range(4):
            arranged = objs[r:] + objs[:r]
            image = render_grid((*CARDINAL, (0, 0)), [*arranged, center], bg)[0]
            prompts = questions(CARDINAL, arranged, "shape")
            _, trace = exp.trace(exp.runner(image, prompts))
            symmetric.append(exp.queries(trace).cpu().flatten(1))
        fixed = ((-1, -1), (1, -1), (1, 1), (-1, 1))
        fixed = fixed[i % 4:] + fixed[:i % 4]
        prompt = questions(CARDINAL, objs, "shape")[:1]
        movement = []
        for point in CARDINAL:
            image = render_grid((point, *fixed[:3]), objs, bg)[0]
            _, trace = exp.trace(exp.runner(image, prompt))
            movement.append(exp.queries(trace).cpu().flatten())
        motion.append(torch.stack(movement))

    def axes(samples):
        q = torch.stack(samples).mean(0)
        return torch.stack([(q[1]-q[0])/2, (q[3]-q[2])/2], 1)
    return dict(symmetric=axes(symmetric), motion=axes(motion))


def environment(start):
    import torch
    import transformers
    return dict(seconds=perf_counter()-start, peak_bytes=torch.cuda.max_memory_allocated(),
                gpu=torch.cuda.get_device_name(), torch=str(torch.__version__), transformers=transformers.__version__)


@app.function(**{**gpu_options, "volumes": READ_ONLY})
def train(frozen, meta):
    import numpy as np
    import torch

    start = perf_counter()
    exp = QueryExperiment()
    assert meta["shape"] == [len(exp.layers), *exp.shape]
    axes, info = original_design(exp, torch.tensor(frozen).float())
    axes.update(contrasts(exp))
    buffer = io.BytesIO()
    np.savez(buffer, **{k: v.numpy() for k, v in axes.items()})
    return buffer.getvalue(), dict(**meta, **info, **environment(start), seed=SEED, model=model_args(SEED).model)


@app.local_entrypoint()
def prepare():
    ROOT.mkdir(parents=True, exist_ok=True)
    binary, meta = train.remote(*load_fit())
    (ROOT/"axes.npz").write_bytes(binary)
    meta["axes_sha256"] = hashlib.sha256(binary).hexdigest()
    (ROOT/"train.json").write_text(json.dumps(meta, indent=2))


def candidates(axes):
    """Normalize columns before calibration. Mixing stays inside the old plane."""
    import torch

    orig = axes["original"]
    options = {}
    for name, base in axes.items():
        for mix in ([0, -.25, .25, -.5, .5] if name == "original" else [0]):
            vectors = base + mix*base.flip(1)
            vectors = vectors * (orig.norm(dim=0)/vectors.norm(dim=0))
            for scale in (1., 1.5, 2., 2.5, 3., 4.):
                options[f"{name}/{mix:g}/{scale:g}"] = scale*vectors
    assert torch.isfinite(torch.stack(list(options.values()))).all()
    return options


def choose(rows, options):
    import numpy as np
    import torch

    scores = {}
    for key in options:
        values = []
        for r in rows:
            colors = [COLORS_LIST.index(o["color"]) for o in r["objects"]]
            logits = np.array(r["edits"][key]["logits"])
            values.append([(int(v.argmax() == t), v[t]-np.delete(v, t).max())
                           for v, t in zip(logits, colors[1:3])])
        scores[key] = np.mean(values, axis=0).tolist()

    def best(name, axis, mix=False):
        keys = [k for k in options if k.startswith(name+"/") and (mix or k.split("/")[1]=="0")]
        return max(keys, key=lambda k: scores[k][axis])

    selection = {"frozen": ["original/0/2"]*2}
    for name in dict.fromkeys(k.split("/")[0] for k in options):
        selection[name] = [best(name, j) for j in range(2)]
    selection["mixed"] = [best("original", j, True) for j in range(2)]
    fitted = {name: torch.stack([options[key][:, j] for j, key in enumerate(keys)], 1)
              for name, keys in selection.items()}
    return fitted, selection, scores


def evaluate(exp, index, layout, axes, *, followup=False):
    import numpy as np
    import torch

    validation = layout == "validation"
    slots, objects, bg = receiver_scene(index, SEED + (4 if followup else 1 if validation else 2))
    slots = np.array(slots, dtype=float)
    if layout == "shifted":
        rng = np.random.default_rng([SEED, 5 if followup else 3, index])
        slots = slots*rng.uniform(.72, 1.02, 2) + rng.uniform(-.17, .17, 2)
    image, masks = render_grid(slots, objects, bg, grid=layout != "shifted")
    n = 2 if validation else 3
    prompts = questions(slots, objects, "shape")[:n+1]
    natural, traced = exp.trace(exp.runner(image, prompts))
    native = exp.queries(traced)
    del traced
    steps = torch.tensor(slots[1:n+1]-slots[0], dtype=torch.float32)
    changes = {name: steps @ matrix.T for name, matrix in axes.items()}
    if followup:
        for scale in (2, 2.5):
            target = changes[f"original_{scale}"].norm(dim=1, keepdim=True)
            delta = changes[f"fisher_{scale}"]
            changes[f"equal_{scale}"] = delta*(target/delta.norm(dim=1, keepdim=True))
    elif not validation:
        norms = changes["frozen"].norm(dim=1, keepdim=True)
        for name, delta in list(changes.items()):
            if name != "frozen":
                changes["matched_"+name] = delta*(norms/delta.norm(dim=1, keepdim=True))
        for name, control in zip(("random", "rank_one"), fit_controls(axes["frozen"])[:2]):
            delta = steps @ control.T
            changes[name] = delta*(norms/delta.norm(dim=1, keepdim=True))
        for name, delta in changes.items():
            if name.startswith("matched_") or name in ("random", "rank_one"):
                torch.testing.assert_close(delta.norm(dim=1, keepdim=True), norms, rtol=1e-4, atol=.001)
    receiver = exp.runner(image, [prompts[0]]*BATCH)
    baseline, trace = exp.trace(receiver)
    q0 = exp.queries(trace)
    del trace
    torch.testing.assert_close(baseline, baseline[:1].expand_as(baseline), rtol=0, atol=0)
    all_delta = torch.cat(list(changes.values())).to(q0.device)
    # First rows replay native target queries. Last row in every batch checks identity.
    sources = torch.cat((native[1:], q0[:1]+all_delta.reshape(-1, *q0.shape[1:])))
    mask = torch.tensor(masks, device=q0.device, dtype=torch.float32)
    collected = []
    for chunk in sources.split(BATCH-1):
        source = q0.clone()
        source[:len(chunk)] = chunk
        logits, trace = exp.trace(receiver, exp.source(source), record_attention=True)
        torch.testing.assert_close(logits[-1], baseline[-1], rtol=0, atol=0)
        masses = torch.stack([trace[l]["attention"] @ mask.T for l in exp.layers], dim=1)
        actual = (source.bfloat16().float()-q0).flatten(1).norm(dim=1)
        collected.extend(zip(logits[:len(chunk)].tolist(), masses[:len(chunk)].tolist(),
                             actual[:len(chunk)].tolist()))
        del trace
    edits = {}
    for j, name in enumerate(["full_q", *changes]):
        scores, masses, norms = zip(*collected[j*n:(j+1)*n])
        edits[name] = dict(logits=scores, attention=masses, realized_norm=norms)
    return dict(scene=index, slots=slots.tolist(), objects=objects, background=bg,
                natural=natural.tolist(), baseline=baseline[0].tolist(), edits=edits)


@app.function(**{**gpu_options, "volumes": READ_ONLY})
def assess(binary, followup=False):
    import numpy as np
    import torch
    start = perf_counter()
    exp = QueryExperiment()
    with np.load(io.BytesIO(binary)) as archive:
        options = candidates({k: torch.tensor(archive[k]) for k in archive.files})
    if followup:
        validation, selection, scores = [], {}, {}
        fitted = {f"{name}_{scale}": options[f"{name}/0/{scale}"]
                  for name in ("original", "fisher") for scale in (2, 2.5)}
    else:
        validation = [evaluate(exp, i, "validation", options) for i in range(16)]
        fitted, selection, scores = choose(validation, options)
    print("Frozen calibration", selection, flush=True)
    rows = {}
    for layout in ("reference", "shifted"):
        rows[layout] = []
        for i in range(48):
            rows[layout].append(evaluate(exp, i, layout, fitted, followup=followup))
            if i % 8 == 7:
                print(layout, i+1, flush=True)
    payload = dict(validation=validation, selection=selection, scores=scores, rows=rows,
                   candidates=COLORS_LIST, seed=SEED, **environment(start))
    return gzip.compress(json.dumps(payload, allow_nan=False).encode())


@app.local_entrypoint()
def test_axes(followup: bool = False):
    binary = (ROOT/"axes.npz").read_bytes()
    meta = json.loads((ROOT/"train.json").read_text())
    assert meta["axes_sha256"] == hashlib.sha256(binary).hexdigest()
    assert meta["revision"] == model_args(SEED).revision and meta["seed"] == SEED
    path = ROOT/("followup.json.gz" if followup else "results.json.gz")
    path.write_bytes(assess.remote(binary, followup))
