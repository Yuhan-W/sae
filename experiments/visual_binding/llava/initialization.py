"""LLaVA movement controls. Keep pre- and post-RoPE object keys separately."""

from pathlib import Path

import modal

from experiments.visual_binding.llava.collect import (
    MODEL,
    REV,
    models,
    panel_image,
    runs,
)

app = modal.App("binding-llava-init")
ROOT = Path("/runs/llava-init-v1")
SEEDS = [2026122201, 2026122202, 2026122203]


@app.function(
    image=panel_image.add_local_file(
        "experiments/visual_binding/llava/collect.py",
        "/root/experiments/visual_binding/llava/collect.py",
    ),
    volumes={"/model-cache": models.with_mount_options(read_only=True), "/runs": runs},
    gpu="L40S",
    max_containers=1,
    timeout=3600,
    memory=32768,
    cpu=3,
    scaledown_window=2,
    env={"HF_HUB_OFFLINE": "1"},
)
def collect():
    import gc
    import hashlib
    import io
    import json
    import time
    import zipfile

    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoProcessor, LlavaConfig, LlavaForConditionalGeneration
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

    torch.set_num_threads(3)
    torch.set_grad_enabled(False)
    start = time.monotonic()
    z = zipfile.ZipFile("/panels.zip")
    meta = json.loads(z.read("meta.json"))
    masks = torch.from_numpy(np.load(io.BytesIO(z.read("weights.npy")))).cuda()
    sha = hashlib.sha256(z.read("meta.json") + z.read("weights.npy")).hexdigest()
    proc = AutoProcessor.from_pretrained(MODEL, revision=REV)
    ids = [
        proc.tokenizer.encode(c, add_special_tokens=False)[0] for c in meta["colors"]
    ]
    ROOT.mkdir(exist_ok=True, parents=True)
    batches = []
    for i in range(24):
        for j in range(0, 81, 9):
            names = [f"A{i}_{k}" for k in range(j, j + 9)]
            images = [Image.open(io.BytesIO(z.read(n))).convert("RGB") for n in names]
            prompts = [
                "USER: <image>\n" + meta["rows"][n]["questions"][0] + " ASSISTANT:"
                for n in names
            ]
            batches.append(proc(text=prompts, images=images, return_tensors="pt"))

    def one(seed):
        name = "trained" if seed is None else f"init{SEEDS.index(seed)}"
        dest = ROOT / (name + ".npz")
        if dest.exists():
            return
        torch.manual_seed(seed or 2026122301)
        if seed is None:
            model = LlavaForConditionalGeneration.from_pretrained(
                MODEL, revision=REV, dtype=torch.bfloat16, attn_implementation="sdpa"
            ).cuda()
        else:
            config = LlavaConfig.from_pretrained(MODEL, revision=REV)
            config._attn_implementation = "sdpa"
            with torch.device("cuda"):
                model = LlavaForConditionalGeneration(config)
            for param in model.parameters():
                param.data = param.data.bfloat16()
        model.eval()
        blocks = model.model.language_model.layers
        assert len(blocks) == 32
        audit = {
            n: float(p.flatten()[:65536].float().std())
            for n, p in model.named_parameters()
            if any(
                n.endswith(s)
                for s in (
                    "patch_embedding.weight",
                    "linear_1.weight",
                    "layers.20.self_attn.q_proj.weight",
                    "layers.20.self_attn.k_proj.weight",
                    "lm_head.weight",
                )
            )
        }
        assert len(audit) >= 5 and min(audit.values()) > 0
        info = {
            "seed": seed,
            "revision": REV,
            "model": MODEL,
            "gpu": torch.cuda.get_device_name(),
            "panel_sha": sha,
            "first_layer": 20,
            "audit": audit,
            "attention": model.config.text_config._attn_implementation,
            "torch": str(torch.__version__),
        }
        print(name, info, flush=True)
        buf = {}

        def hook(module, args, kw, out):
            h = kw["hidden_states"] if "hidden_states" in kw else args[0]

            def heads(x):
                return x.view(9, -1, 32, 128).transpose(1, 2)

            raw = heads(module.k_proj(h))
            q, k = apply_rotary_pos_emb(
                heads(module.q_proj(h)), raw, *kw["position_embeddings"]
            )
            buf["q"].append(q[:, :, -1].contiguous())
            for field, keys in [("pre", raw), ("obj", k)]:
                buf[field].append(
                    torch.einsum(
                        "bn,bhnd->bhd",
                        buf["w"],
                        keys[:, :, buf["sl"]].float() / 128**0.5,
                    )
                )

        for layer in blocks[-12:]:
            layer.self_attn.register_forward_hook(hook, with_kwargs=True)
        rows = []
        for ix, batch in enumerate(batches):
            i, j = divmod(ix, 9)
            x = {n: v.cuda() for n, v in batch.items()}
            vis = x["input_ids"] == model.config.image_token_index
            first = int(vis[0].nonzero()[0].item())
            sl = slice(first, first + 576)
            assert (
                vis[:, sl].all()
                and (vis.sum(1) == 576).all()
                and x["attention_mask"].all()
            )
            buf.update(q=[], pre=[], obj=[], w=masks[i, 9 * j : 9 * j + 9], sl=sl)
            logits = (
                model(**x, use_cache=False, logits_to_keep=1).logits[:, -1, ids].float()
            )
            row = [torch.cat(buf[n], 1) for n in ("q", "pre", "obj")] + [logits]
            assert all(v.isfinite().all() for v in row)
            row[0] = row[0].view(torch.uint16)
            rows.append([v.cpu().numpy() for v in row])
            if j == 8 and (i == 0 or i % 6 == 5):
                print(name, i + 1, round(time.monotonic() - start, 1), flush=True)
        temp = dest.with_suffix(".part.npz")
        np.savez(
            temp,
            run=json.dumps(info),
            **{
                n: np.stack(v).reshape(24, 81, *v[0].shape[1:])
                for n, v in zip(["q", "pre", "obj", "logits"], zip(*rows))
            },
        )
        temp.replace(dest)
        runs.commit()

    for seed in [*SEEDS, None]:
        one(seed)
        gc.collect()
        torch.cuda.empty_cache()
