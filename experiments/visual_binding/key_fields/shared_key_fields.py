"""Balanced key-field collection. Run with PYTHONPATH=. modal run experiments/visual_binding/key_fields/shared_key_fields.py."""

from pathlib import Path
from time import perf_counter
import io
import json
import modal
import numpy as np
from experiments.visual_binding.modal_app import gpu_options, model_args
from experiments.visual_binding.spectral.query_function import render, environment
from experiments.visual_binding.steering.competition_audit import PROMPT, QueryExperiment

app = modal.App("balanced-key-fields")
SEED = 2026121602
ROOT = Path("output/binding_circuit/balanced-key-fields")
OUT = Path(__file__).parents[1] / "results/2026-12-16-shared-key-fields"


def design(block):
    import numpy as np

    rng = np.random.default_rng([SEED, block])
    ids = np.arange(256)

    def permute(avoid):
        while True:
            ix = rng.permutation(256)
            if all((ix != prev).all() for prev in avoid):
                return ix

    second = permute([ids])
    third = permute([ids, second])
    slots = np.stack([ids, second, third], 1)
    assert (np.sort(slots, axis=0) == ids[:, None]).all()
    return slots[rng.permutation(256)]


def scene(row):
    from PIL import Image

    bg = "#e0e0e0"
    image = Image.new("RGB", (448, 448), bg)
    for i, shape, color in zip(
        row, ["round", "square", "triangle"], ["red", "blue", "green"]
    ):
        tile, mask = render([(14, 14, 13, shape, color)], bg)
        assert (mask > 0).sum() == 1 and mask.argmax() == 136
        image.paste(
            tile.crop((224, 224, 252, 252)), (int(i % 16) * 28, int(i // 16) * 28)
        )
    return image


@app.function(**{**gpu_options, "gpu": ["L40S", "A100", "H100"]})
def collect(channel_stats=False):
    import torch
    import numpy as np
    from transformers.models.qwen2_vl.modeling_qwen2_vl import (
        apply_multimodal_rotary_pos_emb,
    )

    start = perf_counter()
    exp = QueryExperiment()
    backend = exp.backend
    processor = backend.processor
    runner = exp.runner(scene(design(0)[0]), [PROMPT])
    text = processor.apply_chat_template(
        [
            {
                "role": "user",
                "content": [{"type": "image"}, {"type": "text", "text": PROMPT}],
            }
        ],
        tokenize=False,
        add_generation_prompt=True,
    )
    span = slice(runner.start, runner.end)
    assert runner.end - runner.start == 256
    cache = {}

    def pre(module, args, kw):
        cache["tables"] = kw["position_embeddings"]

    def record(module, args, out):
        t = out[:, span].reshape(len(out), 256, 4, 128).transpose(1, 2)
        tables = [v[..., span, :] for v in cache["tables"]]
        k = apply_multimodal_rotary_pos_emb(
            t, t, *tables, attn.rope_scaling["mrope_section"]
        )[0]
        cache["keys"].append(k)

    hooks = []
    for l in range(16, 28):
        attn = runner.blocks[l].self_attn
        hooks.extend(
            [
                attn.register_forward_pre_hook(pre, with_kwargs=True),
                attn.k_proj.register_forward_hook(record),
            ]
        )
    with torch.inference_mode():
        for block in range(2):
            slots = design(block)
            total = torch.zeros(48, 256, 128, device="cuda", dtype=torch.double)
            gram = torch.zeros(48, 256, 256, device="cuda", dtype=torch.double)
            if channel_stats:
                gram = torch.zeros(48, 128, 128, device="cuda", dtype=torch.double)
            for j in range(0, 256, 16):
                images = [scene(row) for row in slots[j : j + 16]]
                batch = processor(
                    text=[text] * len(images),
                    images=images,
                    padding=True,
                    return_tensors="pt",
                )
                batch = {k: v.to(backend.device) for k, v in batch.items()}
                assert (batch["input_ids"] == runner.inputs_base["input_ids"]).all()
                cache["keys"] = []
                backend.forward(batch, logit_start=-1)
                f = (
                    torch.stack(cache["keys"], 1).reshape(16, 48, 256, 128).double()
                    / 128**0.5
                )
                f -= f.mean(-2, keepdim=True)
                total += f.sum(0)
                gram += (f.mT @ f if channel_stats else f @ f.mT).sum(0)
                if j == 0:
                    example = f[0].cpu().numpy()
            buf = io.BytesIO()
            if channel_stats:
                tables = []
                for t in cache["tables"]:
                    parts = t[:, 0, -1].split([16, 24, 24] * 2, -1)
                    tables.append(
                        torch.cat([c[i % 3] for i, c in enumerate(parts)], -1)
                        .float()
                        .cpu()
                        .numpy()
                    )
                np.savez_compressed(
                    buf,
                    mean=(total / 256).cpu().numpy(),
                    channel=(gram / 256).cpu().numpy(),
                    tables=tables,
                )
                yield block, buf.getvalue(), environment(start)
                continue
            np.savez_compressed(
                buf,
                mean=(total / 256).cpu().numpy(),
                second=(gram / 256).cpu().numpy(),
                example=example,
                slots=slots,
            )
            yield block, buf.getvalue(), environment(start)
    for h in hooks:
        h.remove()


@app.local_entrypoint()
def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    assert len(set(map(tuple, np.vstack([design(0), design(1)])))) == 512
    for block, data, env in collect.remote_gen():
        (ROOT / f"block{block}.npz").write_bytes(data)
        (OUT / f"block{block}.json").write_text(
            json.dumps(
                dict(
                    seed=SEED,
                    prompt=PROMPT,
                    revision=model_args(SEED).revision,
                    environment=env,
                    slots=design(block).tolist(),
                ),
                indent=2,
            )
        )
        print(block, env)


@app.local_entrypoint()
def channels():
    ROOT.mkdir(parents=True, exist_ok=True)
    for block, data, env in collect.remote_gen(True):
        (ROOT / f"channels{block}.npz").write_bytes(data)
        (ROOT / f"channels{block}.json").write_text(json.dumps(env))
        print(block, env)
