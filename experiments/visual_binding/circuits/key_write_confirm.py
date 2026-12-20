"""Independent scenes for contrast specificity and removal from native transplants."""

import hashlib
import json
from pathlib import Path
from time import perf_counter
from experiments.visual_binding.circuits.key_write import (
    SEED,
    ROOT,
    DEV,
    app,
    gpu_options,
    READ_ONLY,
    model_args,
    QueryExperiment,
    receiver_scene,
    render_grid,
    questions,
    positions_by_site,
    capture,
    fields,
    pullback,
    local_inverse,
    unit,
    replay,
)


def verify(exp, i, budgets):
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
    assert torch.equal(receiver.inputs_base["input_ids"], native.inputs_base["input_ids"][:1])
    mask = torch.tensor(masks, device=base["q"].device, dtype=torch.float32)
    v, _, _ = fields(base["q"][0], base["k"], mask, slice(native.start, native.end))
    a = {"contrast": v["contrast"]}
    b, c, diff = pullback(exp, base, ref, a)
    row = dict(index=i, objects=objects, slots=slots, bg=bg, trace_error=diff, native=base["logits"].tolist())
    for site, vecs, l in [("A", a, None), ("B", b, 21), ("C", c, 15)]:
        h = base["q"] if not l else base["h"][l]
        d = h[1:] - h[0]
        u = unit(vecs["contrast"])
        wrong = u.roll(1, 0)

        def inner(x, y):
            return (x * y).flatten(1).sum(1).reshape(-1, *([1] * (d.ndim - 1)))

        def project(x):
            return u * inner(u, x)

        proj = project(d)
        gen = torch.Generator(device=u.device).manual_seed(SEED + 10 * i + ord(site))
        noise = torch.randn(d.shape, device=u.device, generator=gen)
        noise = unit(noise - project(noise)) * proj.flatten(1).norm(dim=1).reshape(-1, *([1] * (d.ndim - 1)))
        fixed = u * budgets[site]
        edits = dict(
            zero=torch.zeros_like(d),
            native=d,
            contrast_fixed=fixed,
            wrong_fixed=wrong * budgets[site],
            reverse_fixed=-fixed,
            half=0.5 * fixed,
            double=2 * fixed,
            projection=proj,
            remove=d - proj,
            remove_random=d - noise,
            random=noise,
        )
        logs = {}
        if l:
            prev = base["h"][l - 1]
            update = d - (prev[1:] - prev[0])
            edits.update(update=update, remove_update=d - project(update), update_only=project(update))
            logs.update(
                update=inner(u, unit(update)).flatten().tolist(),
                wrong_update=inner(wrong, unit(update)).flatten().tolist(),
            )
        if site == "B":
            tr, ls = local_inverse(receiver.blocks[22], h[0], a["contrast"][:, 6])
            for key, x in [("transpose", tr), ("ridge", ls)]:
                edits[key] = unit(x) * budgets[site]
                logs[key] = inner(unit(x), unit(d)).flatten().tolist()
        logs.update(
            native=inner(u, unit(d)).flatten().tolist(), wrong=inner(wrong, unit(d)).flatten().tolist()
        )
        row[site] = dict(cosines=logs, logits=replay(receiver, base, ref, site, edits))
    return row


@app.function(**{**gpu_options, "volumes": READ_ONLY})
def confirm(budgets):
    import torch

    start = perf_counter()
    exp = QueryExperiment(model_args(SEED))
    exp.backend.model.requires_grad_(False)
    for i in range(28, 52):
        row = verify(exp, i, budgets)
        print("Confirm", i, flush=True)
        yield dict(row=row, budgets=budgets, seconds=perf_counter() - start, gpu=torch.cuda.get_device_name())


@app.local_entrypoint()
def verify_all():
    budgets = json.loads((ROOT / f"group-{DEV}.json").read_text())["budgets"]
    for obj in confirm.remote_gen(budgets):
        obj.update(
            seed=SEED,
            revision=model_args(SEED).revision,
            code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            base=hashlib.sha256(Path(__file__).with_name("key_write.py").read_bytes()).hexdigest(),
        )
        (ROOT / f"confirm-{obj['row']['index']}.json").write_text(json.dumps(obj, allow_nan=False))
