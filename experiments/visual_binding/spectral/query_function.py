"""Probe the spatial SVD bands with dense position, footprint and competition edits."""
import hashlib
import io
import json
from types import SimpleNamespace
from time import perf_counter

import modal

from experiments.visual_binding.dataset import COLORS
from experiments.visual_binding.modal_app import gpu_options, model_args
from experiments.visual_binding.spectral.native_query_rank import SOURCE, basis, increments, read_archive
from experiments.visual_binding.steering.native_query_translation import OUTPUT
from experiments.visual_binding.binding.readout_closure import bind_attention
from experiments.visual_binding.binding.selection_readout import READ_ONLY
from experiments.visual_binding.steering.spatial_axes import COLORS_LIST, QueryExperiment

app = modal.App("visual-binding-query-function")
ROOT = OUTPUT/"query-function"
SEED = 2026121403
OFFSETS = tuple(range(-84, 85, 21))
RADII = (18, 26, 34)
SHAPES = ("round", "horizontal", "vertical", "down", "up")
PROMPT = "What color is the oval? Answer with one word."
BANDS = ((0, 2), (2, 4), (4, 8), (8, 16), (16, None))


def fit_basis():
    import numpy as np

    meta, q, hashes = read_archive()
    x = increments(q[:, :, :, 0]).reshape(384, -1)
    s, v = basis(x, 17)
    return v[:16].astype(np.float32), dict(source=hashes, revision=meta["revision"],
        singular=s[:17].tolist(), seed=SEED, candidates=COLORS_LIST, shape=meta["shape"])


def palette(group):
    import numpy as np

    rng = np.random.default_rng([SEED, group])
    colors = list(COLORS_LIST)
    target = colors.pop(group % len(colors))
    return [target, *rng.permutation(colors).tolist()], ("#fafafa", "#ededed", "#fff", "#f3f3f3")[group%4]


def render(items, bg):
    """Coordinates are pixels from image center. Positive y points down."""
    import numpy as np
    from PIL import Image

    image = Image.new("RGB", (448, 448), bg)
    occupied = np.zeros((448, 448), bool)
    masks = []
    for x, y, r, kind, color in items:
        x, y = x+224, y+224
        extent = int(np.ceil(1.5*r)) if kind in SHAPES else r
        assert extent <= min(x, y, 448-x, 448-y)
        a = np.arange(-extent, extent)+.5
        u, v = np.meshgrid(a, a)
        if kind == "square":
            inside = np.maximum(abs(u), abs(v)) <= r
        elif kind == "diamond":
            inside = abs(u)+abs(v) <= r
        elif kind == "triangle":
            inside = (v+r) >= 2*abs(u)
        else:
            angle = np.deg2rad(dict(round=0, horizontal=0, vertical=90, down=45, up=-45)[kind])
            t = 1 if kind == "round" else 1.5
            inside = ((np.cos(angle)*u+np.sin(angle)*v)/t)**2 + ((np.cos(angle)*v-np.sin(angle)*u)*t)**2 <= r*r
        mask = np.zeros((448,448), bool)
        mask[y-extent:y+extent,x-extent:x+extent] = inside
        assert not (mask & occupied).any()
        occupied |= mask
        image.paste(COLORS[color], mask=Image.fromarray(mask))
        masks.append(mask.reshape(16,28,16,28).mean((1,3)).ravel())
    return image, np.stack(masks)


def footprint(group, x, y, r, kind):
    colors, bg = palette(group)
    return render([(x,y,r,kind,colors[0]), (-158,158,24,"square",colors[1]),
                   (158,-158,24,"triangle",colors[2])], bg)


def forward(exp, images, prompts, source=None):
    """Use the original visual-edge hook on batches of different images."""
    import torch

    backend = exp.backend
    texts = [backend.processor.apply_chat_template([{"role":"user","content":[
        {"type":"image"}, {"type":"text","text":prompt}]}], tokenize=False, add_generation_prompt=True)
        for prompt in prompts]
    batch = backend.processor(text=texts, images=images, padding=True, return_tensors="pt")
    batch = {k:v.to(backend.device) for k,v in batch.items()}
    assert batch["attention_mask"].all()
    vis = batch["input_ids"] == backend.model.config.image_token_id
    start = int(vis[0].nonzero().min())
    assert vis[:,start:start+256].all() and int(vis.sum()) == len(images)*256
    runner = SimpleNamespace(start=start, end=start+256)
    handles, traces = [], {}
    src = exp.source(source.reshape(-1,len(exp.layers),*exp.shape)) if source is not None else None
    try:
        for layer in exp.layers:
            traces[layer] = dict(regions=[exp.placeholder]*2, capture_attention=True)
            edits = [] if src is None else [("q_image_raw", "last", list(range(exp.shape[0])),
                                             exp.placeholder, src[layer], "all")]
            bind_attention(backend.model.model.language_model.layers[layer].self_attn,
                           runner, traces[layer], edits, handles)
        ids = backend.candidate_ids(list(COLORS_LIST))
        assert all(len(i)==1 for i in ids)
        logits = backend.forward(batch, logit_start=-1)[0][:,-1,[i[0] for i in ids]].float()
        attention = torch.stack([traces[l]["attention"] for l in exp.layers], 1)
        q = exp.queries(traces).flatten(1)
        return q, logits, attention
    finally:
        for handle in handles:
            handle.remove()


def pack(**arrays):
    import numpy as np

    buf = io.BytesIO()
    np.savez_compressed(buf, **arrays)
    return buf.getvalue()


def environment(start):
    import torch
    import transformers
    return dict(seconds=perf_counter()-start, gpu=torch.cuda.get_device_name(), peak=torch.cuda.max_memory_allocated(),
                torch=str(torch.__version__), transformers=transformers.__version__)


@app.function(**{**gpu_options, "volumes": READ_ONLY})
def dense_gpu(groups):
    import numpy as np
    import torch

    start = perf_counter()
    exp = QueryExperiment()
    for group in groups:
        # A single reference batch checks the mixed-image path and the legacy receiver.
        specs = [(x,y,r,k) for y in OFFSETS for x in OFFSETS for r in RADII for k in SHAPES]
        qs, scores, maps = [], [], []
        for j in range(0,len(specs),15):
            images = [footprint(group,*s)[0] for s in specs[j:j+15]]
            prompts = [PROMPT]*len(images)
            q, logits, attention = forward(exp, images, prompts)
            if not j:
                control, output, _ = forward(exp, [images[0]]*len(images), prompts)
                legacy, traces = exp.trace(exp.runner(images[0], prompts))
                torch.testing.assert_close(output.cpu(), legacy, atol=0, rtol=0)
                torch.testing.assert_close(control, exp.queries(traces).flatten(1), atol=0, rtol=0)
                del traces
            qs.append(q.bfloat16().view(torch.int16).cpu().numpy())
            scores.append(logits.cpu().numpy())
            maps.append(attention.mean(1).cpu().numpy())
            if j % 300 == 0:
                print("Dense", group, j, environment(start), flush=True)
        yield group, pack(q=np.concatenate(qs), logits=np.concatenate(scores), attention=np.concatenate(maps)), environment(start)


@app.local_entrypoint()
def dense():
    import numpy as np

    ROOT.mkdir(parents=True, exist_ok=True)
    axes, meta = fit_basis()
    np.save(ROOT/"basis.npy", axes)
    meta.update(offsets=OFFSETS, radii=RADII, shapes=SHAPES, prompt=PROMPT, groups=list(range(4)))
    (ROOT/"manifest.json").write_text(json.dumps(meta, indent=2))
    todo = [g for g in meta["groups"] if not (ROOT/f"dense-{g}.npz").exists()]
    if todo:
        for i, binary, env in dense_gpu.remote_gen(todo):
            (ROOT/f"dense-{i}.npz").write_bytes(binary)
            (ROOT/f"dense-{i}.json").write_text(json.dumps(env))
            print("Saved", i, flush=True)


COMP = ("absent", "far", "column", "row", "both")
FACTORS = ("size", "aspect", "tilt")
NAMES = ("base", "end", "rank2", "rank4", "rank8", "rank16",
         *[f"{mode}_{j}" for mode in ("only", "remove", "control") for j in range(5)],
         "reference", "adapt2", "adapt16", "repeat")


def location(i):
    import numpy as np

    rng = np.random.default_rng([SEED, 10, i])
    return tuple(rng.choice((-63,-42,-21,0,21,42,63), size=2).tolist())


def competition(i, condition):
    x, y = location(i)
    colors, bg = palette(i+20)
    a = 1 if i%4 < 2 else -1
    b = 1 if (i//4)%2 == 0 else -1
    horizontal = i%2 == 0
    origin = (x-a*112,y) if horizontal else (x,y-b*112)
    items = [(x,y,26,"round",colors[0]), (*origin,26,"square",colors[1])]
    if condition == "far":
        items.append((x+128*a,y+128*b,26,"triangle",colors[2]))
    if condition in ("column","both"):
        items.append((x,y+84*b,26,"triangle",colors[2]))
    if condition in ("row","both"):
        items.append((x+84*a,y,26,"diamond" if condition=="both" else "triangle",
                      colors[3] if condition=="both" else colors[2]))
    return render(items, bg)


def make_edits(q0, q1, reference, axes, seed):
    import torch

    d = q1-q0
    parts = (axes @ d)[:, None]*axes
    accum = parts.cumsum(0)[[1,3,7,15]]
    bands = [accum[0], *(accum[1:]-accum[:-1]), d-accum[-1]]
    random = torch.randn((5,len(d)), generator=torch.Generator().manual_seed(seed)).to(d.device)
    random -= (random @ axes.T) @ axes
    random -= ((random @ bands[-1])/bands[-1].square().sum().clamp_min(1e-9))[:,None]*bands[-1]
    controls = random*(torch.stack(bands).norm(dim=1)/random.norm(dim=1))[:,None]
    extra = (axes @ (q1-reference))[:,None]*axes
    source = torch.stack([q0, q1, *(q0+accum), *(q0+torch.stack(bands)), *(q1-torch.stack(bands)),
                          *(q1-controls), reference, reference+extra[:2].sum(0), reference+extra.sum(0), q1])
    assert len(source) == len(NAMES)
    energy = torch.stack(bands).square().sum(1)
    torch.testing.assert_close(energy.sum(), d.square().sum(), rtol=1e-4, atol=1e-4)
    return source, energy


def group_jobs(i):
    x,y = location(i)
    origin = "What color is the square? Answer with one word."
    target = "What color is the circle? Answer with one word."
    jobs = []
    for c in COMP:
        image, masks = competition(i, c)
        jobs.append((c, image, masks, origin, image, origin, image, target))
    medium, masks = footprint(i+20,x,y,26,"round")
    for factor, before, after in (("size",(18,"round"),(34,"round")),
                                  ("aspect",(26,"vertical"),(26,"horizontal")),
                                  ("tilt",(26,"up"),(26,"down"))):
        first = footprint(i+20,x,y,*before)[0]
        last = footprint(i+20,x,y,*after)[0]
        jobs.append((factor,medium,masks,PROMPT,first,PROMPT,last,PROMPT))
    return jobs


@app.function(**{**gpu_options, "volumes": READ_ONLY})
def intervene_gpu(groups, basis_array):
    import numpy as np
    import torch

    start = perf_counter()
    exp = QueryExperiment()
    axes = torch.tensor(basis_array, device=exp.backend.device)
    for i in groups:
        jobs = group_jobs(i)
        images = [img for _,_,_,_,a,_,b,_ in jobs for img in (a,b)]
        prompts = [p for _,_,_,_,_,a,_,b in jobs for p in (a,b)]
        q, natural, maps = forward(exp, images, prompts)
        data = dict(natural=natural.cpu().numpy(), native_maps=maps.mean(1).cpu().numpy(),
                    q=q.bfloat16().view(torch.int16).cpu().numpy())
        outputs = []
        for j, (key, receiver, masks, prompt, *_) in enumerate(jobs):
            before, after = q[2*j:2*j+2]
            ref = q[1] if key in COMP else before
            source, energy = make_edits(before, after, ref, axes, SEED+100*i+j)
            runner = exp.runner(receiver,[prompt]*(len(source)+1))
            baseline, trace = exp.trace(runner)
            self_q = exp.queries(trace)[:1].flatten(1)
            del trace
            raw = torch.cat([self_q,source]).reshape(-1,len(exp.layers),*exp.shape)
            logits, trace = exp.trace(runner,exp.source(raw),record_attention=True)
            torch.testing.assert_close(logits[0], baseline[0], atol=0,rtol=0)
            torch.testing.assert_close(logits[2], logits[-1], atol=0,rtol=0)
            weights = torch.stack([trace[l]["attention"] for l in exp.layers],1).mean(1)
            del trace
            outputs.append((logits.numpy(),weights.cpu().numpy(),energy.cpu().numpy(),
                            np.pad(masks,((0,4-len(masks)),(0,0)))))
        for k, v in zip(("logits","maps","energy","masks"),zip(*outputs)):
            data[k] = np.stack(v)
        print("Intervention",i,environment(start),flush=True)
        yield i, pack(**data), environment(start)


@app.local_entrypoint()
def intervene():
    import numpy as np

    axes = np.load(ROOT/"basis.npy")
    meta = json.loads((ROOT/"manifest.json").read_text())
    assert meta["revision"] == model_args(SEED).revision and meta["seed"] == SEED
    cfg = dict(groups=list(range(24)), jobs=COMP+FACTORS, edits=("self",*NAMES), bands=BANDS,
               sha256=hashlib.sha256((ROOT/"basis.npy").read_bytes()).hexdigest())
    (ROOT/"interventions.json").write_text(json.dumps(cfg,indent=2))
    todo = [i for i in cfg["groups"] if not (ROOT/f"case-{i}.npz").exists()]
    if todo:
        for i, binary, env in intervene_gpu.remote_gen(todo,axes):
            (ROOT/f"case-{i}.npz").write_bytes(binary)
            (ROOT/f"case-{i}.json").write_text(json.dumps(env))


CROSS = ("size", "aspect", "tilt", "far_column", "far_row")
SWAPS = ("first", "second", "rank2", "rank16", "only_3_16", "remove_3_16", "matched")


@app.function(**{**gpu_options, "volumes": READ_ONLY})
def cross_gpu(axes_array):
    import numpy as np
    import torch

    start = perf_counter()
    exp = QueryExperiment()
    axes = torch.tensor(axes_array,device=exp.backend.device)
    for i in range(24):
        jobs = group_jobs(i)
        target = jobs[1][-1]
        pairs = [(job[4],job[6],PROMPT) for job in jobs[5:]]
        pairs += [(jobs[1][1],jobs[k][1],target) for k in (2,3)]
        images = [img for a,b,_ in pairs for img in (a,b)]
        prompts = [p for _,_,p in pairs for _ in range(2)]
        raw, native, _ = forward(exp, images, prompts)
        outputs = []
        for j,(first,second,prompt) in enumerate(pairs):
            a,b = raw[2*j:2*j+2]
            d = b-a
            projected = (axes @ d)[:,None]*axes
            low = projected[:2].sum(0)
            high = projected[2:].sum(0)
            noise = torch.randn(len(a), generator=torch.Generator().manual_seed(SEED+1000+i*10+j)).to(a.device)
            noise -= (axes @ noise) @ axes
            noise *= high.norm()/noise.norm()
            conditions = torch.stack([a,b,a+low,a+low+high,a+high,b-high,b-noise])
            n = len(conditions)+1
            batch = [first]*n+[second]*n
            q, base, _ = forward(exp,batch,[prompt]*(2*n))
            source = torch.cat((q[:1],conditions,q[n:n+1],conditions))
            _, logits, maps = forward(exp,batch,[prompt]*(2*n),source)
            torch.testing.assert_close(logits[::n],base[::n],atol=0,rtol=0)
            outputs.append((logits.reshape(2,n,6).cpu().numpy(),maps.mean(1).reshape(2,n,256).cpu().numpy()))
        print("Cross",i,environment(start),flush=True)
        yield i,pack(logits=np.stack([v[0] for v in outputs]),maps=np.stack([v[1] for v in outputs]),
                     natural=native.cpu().numpy()),environment(start)


@app.local_entrypoint()
def cross():
    import numpy as np

    for i,binary,env in cross_gpu.remote_gen(np.load(ROOT/"basis.npy")):
        (ROOT/f"cross-{i}.npz").write_bytes(binary)
        (ROOT/f"cross-{i}.json").write_text(json.dumps(env))
