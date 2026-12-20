"""Matched natural trajectories from hidden states to visual attention."""

from time import perf_counter
import json
import modal
import numpy as np
from experiments.visual_binding.geometry.address_alignment import nd, dw, f, ad, IDS, FIT, TEST
from experiments.visual_binding.circuits.key_write import rotate

app = modal.App("binding-functional-geometry")
OUT = nd.OUT.parent / "functional-geometry"
CACHE = nd.CACHE.parent / "functional-geometry"
P = np.array([(x, y) for y in range(-4, 5) for x in range(-4, 5)])
SEED = 2026122301


def reference():
    root = nd.CACHE.parent / "balanced-key-fields"
    return np.mean(
        [np.load(root / f"block{i}.npz")["mean"] for i in range(2)], 0
    ).astype("f")


@app.function(**{**f.opts, "gpu": ["H100", "H200", "A100"], "memory": 49152})
def get(ref, t, paired=None):
    import torch

    start = perf_counter()
    if paired:
        from pathlib import Path
        from experiments.visual_binding.geometry.address_alignment import build

        backend, audit = build(paired)
        root = Path("/runs/functional-geometry")
        root.mkdir(exist_ok=True, parents=True)
        volume = f.opts["volumes"][Path("/runs")]
        compact = []
        torch.set_num_threads(3)
    else:
        exp = f.QueryExperiment(f.model_args(SEED))
        backend = exp.backend
    backend.model.requires_grad_(False)
    proc = backend.processor
    blocks = backend.model.model.language_model.layers
    ids = [a[0] for a in backend.candidate_ids(list(f.COLORS_LIST))]
    buf = {}
    hooks = []

    def tables(m, args, kw):
        buf["rot"] = []
        for x in kw["position_embeddings"]:
            parts = x.split([16, 24, 24] * 2, -1)
            buf["rot"].append(torch.cat([a[j % 3] for j, a in enumerate(parts)], -1))

    def key(m, args, y):
        k = y.reshape(len(y), -1, 4, 128).transpose(1, 2)
        if paired:
            buf["kpre"].append(k[:, :, buf["start"] : buf["start"] + 256].contiguous())
        k = rotate(k, [a[:, None] for a in buf["rot"]])
        if paired:
            buf["allk"].append(k)
        buf["k"].append(k[:, :, buf["start"] : buf["start"] + 256].contiguous())

    def query(m, args, y):
        q = y[:, -1].reshape(len(y), 4, 7, 128)
        if paired:
            buf["qpre"].append(q.contiguous())
        buf["q"].append(rotate(q, [a[:, None, None, -1] for a in buf["rot"]]))

    def save(name, pos):
        def read(m, args, out):
            buf[name] = out[0][:, pos].float().clone()

        return read

    hooks.extend(
        [
            blocks[15].register_forward_hook(save("word", -12)),
            blocks[21].register_forward_hook(save("last", -1)),
            blocks[16].self_attn.register_forward_pre_hook(tables, with_kwargs=True),
        ]
    )
    for block in blocks[16:]:
        hooks.extend(
            [
                block.self_attn.q_proj.register_forward_hook(query),
                block.self_attn.k_proj.register_forward_hook(key),
            ]
        )
    if not paired:
        ref = nd.tensor(ref)
    tab = nd.tensor(t)
    allrows = []
    with torch.inference_mode():
        for i in IDS:
            rows = []
            for part in np.array_split(P, 9):
                items = [dw.image(i, x, y, 1) for x, y in part]
                text = proc.apply_chat_template(
                    [
                        dict(
                            role="user",
                            content=[
                                dict(type="image"),
                                dict(type="text", text=items[0][1][0]),
                            ],
                        )
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                inp = proc(
                    text=[text] * 9,
                    images=[im for im, _, _ in items],
                    padding=True,
                    return_tensors="pt",
                ).to("cuda")
                visual = inp["input_ids"] == backend.model.config.image_token_id
                first = int(visual[0].nonzero()[0].item())
                assert visual[:, first : first + 256].all() and visual.sum() == 9 * 256
                shape = str(f.receiver_scene(i, dw.SEED)[1][0]["shape"])
                assert (
                    proc.tokenizer.decode(inp["input_ids"][0, -12:-11]).strip() == shape
                )
                buf.update(start=first, q=[], k=[], allk=[], kpre=[], qpre=[])
                y = backend.forward(inp, logit_start=-1)[0][:, -1, ids].float()
                torch.testing.assert_close(
                    torch.stack([a[0, -1] for a in buf["rot"]]).float(),
                    tab,
                    rtol=0,
                    atol=0,
                )
                k = torch.cat(buf["k"], 1).float() / 128**0.5
                q = torch.cat(buf["q"], 1).float()
                actual = q @ k.mT
                actual -= actual.mean(-1, keepdim=True)
                if paired:
                    assert inp["attention_mask"].all()
                    masks = nd.tensor(np.stack([item[2] for item in items]))
                    pre = torch.cat(buf["kpre"], 1)
                    scores = q @ torch.cat(buf["allk"], 1).float().mT / 128**0.5
                    w = scores.softmax(-1)[..., first : first + 256]
                    mass = w.sum(-1)
                    cond = actual.softmax(-1)
                    torch.testing.assert_close(
                        cond * mass[..., None], w, rtol=1e-4, atol=1e-6
                    )

                    def pool(h):
                        return torch.einsum("bi,bgid->bgd", masks, h)

                    rows.append(
                        dict(
                            word=buf["word"],
                            last=buf["last"],
                            qpre=torch.cat(buf["qpre"], 1),
                            q=torch.cat(buf["q"], 1),
                            kpre=pre,
                            k=torch.cat(buf["k"], 1),
                            mask=masks,
                            attention=cond,
                            mass=mass,
                            logits=y,
                            object_k=pool(k),
                            object_pre=pool(pre.float() / 128**0.5),
                            input_ids=inp["input_ids"],
                        )
                    )
                    continue
                fixed = q @ ref.mT
                att = actual.softmax(-1)
                rows.append(
                    dict(
                        word=buf["word"],
                        last=buf["last"],
                        q=q,
                        fixed=fixed,
                        actual=actual,
                        attention=att,
                        pooled_fixed=fixed.mean((1, 2)),
                        pooled_actual=actual.mean((1, 2)),
                        pooled_attention=att.mean((1, 2)),
                        logits=y,
                    )
                )
            if paired:
                data = {key: torch.cat([row[key] for row in rows]) for key in rows[0]}
                assert all(torch.isfinite(x).all() for x in data.values())
                scores = data["q"].float() @ data["k"].float().mT / 128**0.5
                # Slide the same target mask over each unchanged image.
                same = scores @ data["mask"].T
                diag = torch.einsum(
                    "bghd,bgd->bgh", data["q"].float(), data["object_k"]
                )
                torch.testing.assert_close(
                    same.diagonal(dim1=0, dim2=3).movedim(-1, 0),
                    diag,
                    atol=2e-4,
                    rtol=2e-4,
                )
                small = {
                    k: data[k]
                    for k in ["object_k", "object_pre", "mass", "mask", "logits"]
                }
                small.update(q=data["q"].view(torch.int16), same=same)
                compact.append({k: v.cpu().numpy() for k, v in small.items()})
                torch.save(
                    {k: v.cpu() for k, v in data.items()}, root / f"{paired}-{i}.pt"
                )
                del data, scores, same, small
            else:
                allrows.extend(rows)
            print(i, f.environment(start), flush=True)
        for h in hooks:
            h.remove()
        if paired:
            volume.commit()
            return (
                paired,
                {k: np.stack([row[k] for row in compact]) for k in compact[0]},
                dict(
                    env=f.environment(start),
                    audit=audit,
                    revision=f.model_args(nd.SEED).revision,
                ),
            )
        data = {}
        for key in list(rows[0]):
            a = torch.cat([row.pop(key) for row in allrows]).flatten(1)
            if key.startswith("pooled") or key == "logits":
                data[key + "_raw"] = a.cpu().numpy()
            if key == "logits":
                continue
            a = a.reshape(24, 81, -1)
            a -= a.mean(1, keepdim=True)
            a = a.flatten(0, 1)
            gram = a @ a.T
            assert torch.isfinite(gram).all()
            data[key] = gram.cpu().numpy()
        return data, f.environment(start)


@app.local_entrypoint()
def collect():
    OUT.mkdir(exist_ok=True, parents=True)
    CACHE.mkdir(exist_ok=True, parents=True)
    data, env = get.remote(reference(), ad.tables())
    np.savez_compressed(CACHE / "grams.npz", **data)
    (OUT / "run.json").write_text(
        json.dumps(
            dict(
                env=env,
                seed=SEED,
                model=f.model_args(SEED).model,
                revision=f.model_args(SEED).revision,
                ids=IDS,
                fit=FIT.tolist(),
                test=TEST.tolist(),
                points=P.tolist(),
            ),
            indent=2,
        )
    )
    print(env)


@app.local_entrypoint()
def paired_collect():
    from experiments.visual_binding.geometry.address_alignment import NAMES, SEEDS

    CACHE.mkdir(exist_ok=True, parents=True)
    OUT.mkdir(exist_ok=True, parents=True)
    jobs = [
        get.spawn(None, ad.tables(), n)
        for n in NAMES
        if not (CACHE / f"paired-{n}.npz").exists()
    ]
    for job in jobs:
        name, d, meta = job.get()
        meta["init_seed"] = None if name == "trained" else SEEDS[int(name[-1])]
        np.savez(CACHE / f"paired-{name}.npz", **d, meta=json.dumps(meta))
        print(name, meta, flush=True)


@app.function(
    **{**f.opts, "gpu": "H100", "cpu": 4, "memory": 12288, "max_containers": 4}
)
def verify_fields(name, i):
    import torch

    torch.set_num_threads(4)
    data = torch.load(
        f"/runs/functional-geometry/{name}-{i}.pt",
        map_location="cuda",
        weights_only=True,
    )
    assert data["q"].dtype == torch.bfloat16
    q = data["q"].float()
    k = data["k"].float() / 128**0.5
    score = torch.cat([a @ b.mT for a, b in zip(q.split(9), k.split(9))])
    score0 = score - score.mean(-1, keepdim=True)
    error = (score0.softmax(-1) - data["attention"]).abs().max().item()
    torch.testing.assert_close(
        score0.softmax(-1), data["attention"], atol=2e-5, rtol=1e-4
    )
    torch.testing.assert_close(data["attention"].sum(-1), torch.ones_like(data["mass"]))
    w = data["mask"].T
    # Hold one side at its within-trajectory mean. Subtract the constant background.
    mq = q.mean(0)
    mk = k.mean(0)
    fixed_q = mq @ k.mT @ w
    fixed_k = (q - mq) @ mk.mT @ w
    obs = score @ w
    terms = (
        torch.stack([obs, fixed_q, fixed_k, obs - fixed_q - fixed_k], 0)
        .reshape(4, 81, 336, 81)
        .transpose(1, 2)
    )

    def center(x):
        x = x - x.mean(-1, keepdim=True)
        return x - x.mean(-2, keepdim=True)

    full = center(terms.double()).flatten(2)
    return (
        name,
        i,
        dict(
            gram=(full.transpose(0, 1) @ full.transpose(0, 1).mT).cpu().numpy(),
            mean=center(terms).mean(1).cpu().numpy(),
            error=error,
            shapes={n: list(v.shape) for n, v in data.items()},
        ),
    )


@app.local_entrypoint()
def check_fields():
    from experiments.visual_binding.geometry.address_alignment import NAMES

    out = {n: {} for n in NAMES}
    for name, i, d in verify_fields.starmap(
        [(n, i) for n in NAMES for i in IDS], order_outputs=False
    ):
        out[name][str(i)] = d
        print(name, i, flush=True)
    np.savez(
        CACHE / "paired-check.npz",
        **{n: np.stack([out[n][str(i)]["gram"] for i in IDS]) for n in NAMES},
        shapes=json.dumps(d["shapes"]),
        max_error=max(x["error"] for rows in out.values() for x in rows.values()),
        means=np.stack([[out[n][str(i)]["mean"] for i in IDS] for n in NAMES]),
    )
