"""Test the word and punctuation paths with adjacent and separated question marks."""

import json, hashlib
from pathlib import Path
from time import perf_counter
from experiments.visual_binding.circuits.ov21 import (
    ROOT,
    SEED,
    READ,
    READ_ONLY,
    QueryExperiment,
    gpu_options,
    model_args,
    app,
    receiver_scene,
    render_grid,
    questions,
    positions_by_site,
    key_contrast,
    diff,
)


def probe(exp, i, extra):
    import torch
    from transformers.models.qwen2_vl.modeling_qwen2_vl import apply_multimodal_rotary_pos_emb, repeat_kv

    slots, items, bg = receiver_scene(i, SEED)
    im, masks = render_grid(slots, items, bg)
    prompts = [p.replace("?", extra + "?") for p in questions(slots, items, "shape")]
    runner = exp.runner(im, prompts)
    refs = positions_by_site(runner, prompts, [o["shape"] for o in items])["referent"][:, -1]
    assert refs.unique().numel() == 1 and runner.inputs_base["attention_mask"].all()
    ref = int(refs[0])
    tok = runner.backend.processor.tokenizer
    ids = runner.inputs_base["input_ids"]
    for j in range(1, 4):
        assert torch.equal(ids[0, ref + 1 :], ids[j, ref + 1 :])
    labels = [tok.decode([int(t)]) for t in ids[0, ref + 1 :]]
    question = ref + 1 + labels.index("?")
    keys, _, _ = key_contrast(runner, masks)
    att = runner.blocks[21].self_attn
    buf = {}

    def pre(m, args, kw):
        buf["rope"] = kw["position_embeddings"]

    def save(key):
        def hook(m, args, y):
            buf[key] = y

        return hook

    handles = [att.register_forward_pre_hook(pre, with_kwargs=True)]
    handles.extend(getattr(att, k + "_proj").register_forward_hook(save(k)) for k in "qkv")
    try:
        logits, states = runner.run(record={("res", 20), ("head", 21)})
    finally:
        for hook in handles:
            hook.remove()
    q, k, v = [buf[t].reshape(4, -1, 28 if t == "q" else 4, 128).transpose(1, 2) for t in "qkv"]
    q, k = apply_multimodal_rotary_pos_emb(q, k, *buf["rope"], att.rope_scaling["mrope_section"])
    p = ((q[:, 18:21, -1:].float() @ k[:, 2:3].float().mT) / 128**0.5).softmax(-1).squeeze(-2)
    v = v[:, 2].float()
    edits = {}
    whole = diff(states["head", 21][:, -1].reshape(4, 28, 128).float()[:, 18:21])
    edits["zero"] = torch.zeros_like(whole)
    sources = [("word", ref), ("mark", question)]
    if extra:
        sources.extend((f"after{j-ref}", j) for j in range(ref + 1, question))
    stats = {}
    for name, j in sources:
        stats[name] = p[1:, :, j].tolist()
        x = p[1:, :, j, None] * diff(v[:, None, j])
        edits[name] = x
        for h in range(3):
            t = torch.zeros_like(whole)
            t[:, h] = x[:, h]
            edits[name + str(18 + h)] = t
    edits["both"] = edits["word"] + edits["mark"]
    edits["full"] = whole
    edits["rest"] = whole - edits["both"]
    names = list(edits)
    summary = {}
    for offset in range(0, len(names), 4):
        batch = names[offset : offset + 4]

        def change(m, args):
            y = args[0].clone()
            z = y[:, -1].reshape(len(batch), 4, 28, 128)
            z[:, 1:, 18:21] = (z[:, 1:, 18:21].float() - torch.stack([edits[n] for n in batch])).to(y.dtype)
            return (y,)

        handle = att.o_proj.register_forward_pre_hook(change)
        try:
            pred, trace = runner.run(
                edits=[[] for _ in batch], prefix=(20, states["res", 20]), record={("q", l) for l in READ}
            )
        finally:
            handle.remove()
        queries = torch.stack([trace["q", l][:, -1].float() for l in READ], 1).reshape(
            len(batch), 4, 6, 28, 128
        )
        score = (queries[:, 1:] * keys).sum(-1).mean((2, 3))
        for j, n in enumerate(batch):
            summary[n] = dict(logits=pred[j].tolist(), q=score[j].tolist())
    return dict(
        objects=items,
        slots=slots,
        bg=bg,
        index=i,
        conditions=summary,
        labels=labels,
        attention=stats,
        logits=logits[0].tolist(),
        prompts=prompts,
    )


@app.function(**{**gpu_options, "volumes": READ_ONLY, "gpu": ["A10G", "L40S", "A100-40GB"]})
def test_templates(start_index):
    import gc
    import torch

    start = perf_counter()
    exp = QueryExperiment(model_args(SEED))
    exp.backend.model.requires_grad_(False)
    for i in range(start_index, 88):
        gc.collect()
        torch.cuda.empty_cache()
        data = [probe(exp, i, t) for t in ("", " shown here")]
        print("Tested", i, flush=True)
        yield dict(gpu=torch.cuda.get_device_name(), index=i, rows=data, seconds=perf_counter() - start)


@app.local_entrypoint()
def templates(start_index: int = 64):
    for obj in test_templates.remote_gen(start_index):
        dest = ROOT / f"token-{obj['index']}.json"
        if start_index > 64 and dest.exists():
            orig = json.loads(dest.read_text())
            (ROOT / "repeat-84.json").write_text(json.dumps(obj, allow_nan=False))
            assert json.loads(json.dumps(obj["rows"][0]["slots"])) == orig["rows"][0]["slots"]
            assert obj["rows"][0]["objects"] == orig["rows"][0]["objects"]
            print("Recorded overlap", obj["index"], flush=True)
            continue
        obj.update(
            seed=SEED,
            revision=model_args(SEED).revision,
            code=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        )
        (ROOT / f"token-{obj['index']}.json").write_text(json.dumps(obj, allow_nan=False))
