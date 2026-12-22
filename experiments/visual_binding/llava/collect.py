"""Matched LLaVA panels. One L40S, resumable by assignment or layout."""

from pathlib import Path

import modal

MODEL = "llava-hf/llava-1.5-7b-hf"
REV = "b234b804b114d9e37bb655e11cbbb5f5e971b7a9"
app = modal.App("binding-llava-ab")
models = modal.Volume.from_name("sae-visual-binding-models")
runs = modal.Volume.from_name("sae-visual-binding-runs")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.8.0",
        "torchvision==0.23.0",
        index_url="https://download.pytorch.org/whl/cu128",
    )
    .pip_install(
        "transformers==4.57.1",
        "huggingface-hub==0.36.2",
        "numpy==2.3.4",
        "Pillow==12.0.0",
        "scikit-learn==1.7.2",
    )
    .env({"HF_HOME": "/model-cache"})
)


@app.function(image=image, volumes={"/model-cache": models}, timeout=1500)
def prefetch():
    from huggingface_hub import snapshot_download

    print(
        snapshot_download(
            MODEL, revision=REV, ignore_patterns=["README.md", ".gitattributes"]
        )
    )
    models.commit()


ROOT = Path("/runs/llava-ab-v1")
LAYERS = 12
panel_image = image.add_local_file("tmp/llava/panels.zip", "/panels.zip")


@app.function(
    image=panel_image,
    volumes={"/model-cache": models.with_mount_options(read_only=True), "/runs": runs},
    gpu="L40S",
    max_containers=1,
    timeout=3600,
    memory=32768,
    cpu=3,
    scaledown_window=2,
    env={"HF_HUB_OFFLINE": "1"},
)
def collect(smoke: bool = True):
    import hashlib
    import io
    import json
    import time
    import zipfile

    import numpy as np
    import torch
    from PIL import Image
    from transformers import AutoProcessor, LlavaForConditionalGeneration
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

    start = time.perf_counter()
    torch.set_num_threads(3)
    torch.manual_seed(2026122301)
    torch.set_grad_enabled(False)
    z = zipfile.ZipFile("/panels.zip")
    meta = json.loads(z.read("meta.json"))
    rows = meta["rows"]
    masks = np.load(io.BytesIO(z.read("weights.npy")))
    proc = AutoProcessor.from_pretrained(MODEL, revision=REV)
    tokens = [
        proc.tokenizer.encode(c, add_special_tokens=False) for c in meta["colors"]
    ]
    ids = [t[0] for t in tokens]
    print("Candidate tokens", tokens, flush=True)
    assert len(set(ids)) == 6
    model = (
        LlavaForConditionalGeneration.from_pretrained(
            MODEL, revision=REV, dtype=torch.bfloat16, attn_implementation="sdpa"
        )
        .eval()
        .cuda()
    )
    blocks = model.model.language_model.layers
    assert len(blocks) == 32
    ROOT.mkdir(exist_ok=True, parents=True)
    run = dict(
        model=MODEL,
        revision=REV,
        gpu=torch.cuda.get_device_name(),
        first_layer=len(blocks) - LAYERS,
        candidate_tokens=tokens,
        panel_sha=hashlib.sha256(
            z.read("meta.json") + z.read("weights.npy")
        ).hexdigest(),
    )
    buf = {}

    def capture(module, args, kw, out):
        h = kw["hidden_states"] if "hidden_states" in kw else args[0]
        b, n = h.shape[:2]

        def heads(x):
            return x.view(b, n, 32, 128).transpose(1, 2)

        q, k = apply_rotary_pos_emb(
            heads(module.q_proj(h)), heads(module.k_proj(h)), *kw["position_embeddings"]
        )
        q = q[:, :, -1].contiguous()
        sl = buf["sl"]
        s = (q.float().unsqueeze(2) @ k.float().mT).squeeze(2) / 128**0.5
        if smoke:
            v = heads(module.v_proj(h))
            a = s.softmax(-1).to(v.dtype)
            o = module.o_proj((a.unsqueeze(2) @ v).reshape(b, 1, -1))
            ref = out[0][:, -1:]
            buf["err"].append(float((o - ref).float().norm() / ref.float().norm()))
        buf["q"].append(q)
        buf["k"].append(k[:, :, sl].contiguous())
        buf["t"].append(
            torch.cat([s[:, :, : sl.start], s[:, :, sl.stop :]], -1).logsumexp(-1)
        )
        buf["mass"].append(s.softmax(-1)[:, :, sl].sum(-1))

    for layer in blocks[-LAYERS:]:
        layer.self_attn.register_forward_hook(capture, with_kwargs=True)

    def forward(keys):
        images, prompts = [], []
        for name in keys:
            im = Image.open(io.BytesIO(z.read(name))).convert("RGB")
            for question in rows[name]["questions"]:
                images.append(im)
                prompts.append("USER: <image>\n" + question + " ASSISTANT:")
        x = proc(text=prompts, images=images, return_tensors="pt").to("cuda")
        visual = x.input_ids == model.config.image_token_index
        first = int(visual[0].nonzero()[0].item())
        sl = slice(first, first + 576)
        assert (
            visual[:, sl].all()
            and (visual.sum(1) == 576).all()
            and x.attention_mask.all()
        )
        buf.update(sl=sl, q=[], k=[], t=[], mass=[], err=[])
        logits = (
            model(**x, use_cache=False, logits_to_keep=1).logits[:, -1, ids].float()
        )
        q, k, t, mass = [torch.cat(buf[a], 1) for a in ["q", "k", "t", "mass"]]
        if smoke:
            print("output relative error", max(buf["err"]), flush=True)
            assert max(buf["err"]) < 0.03
        s = (q.float().unsqueeze(2) @ k.float().mT).squeeze(2) / 128**0.5
        torch.testing.assert_close(
            (s.logsumexp(-1) - t).sigmoid(), mass, atol=3e-6, rtol=2e-5
        )
        return q, k, t, mass, logits, s

    ready = time.perf_counter()
    if smoke:
        for keys in [[f"A0_{j}" for j in range(9)], ["B0", "B1"]]:
            q, k, t, mass, logits, s = forward(keys)
            print(
                keys,
                q.shape,
                logits.argmax(1).tolist(),
                [rows[n]["labels"] for n in keys],
                "max within-image K difference",
                float((k[0] - k[1]).abs().max()),
                flush=True,
            )
            if keys[0][0] == "B":
                assert torch.equal(k[0], k[1])
        print(
            run,
            "setup",
            ready - start,
            "seconds",
            time.perf_counter() - ready,
            "peak GB",
            torch.cuda.max_memory_allocated() / 1e9,
        )
        return

    def save(name, **arrays):
        dest = ROOT / name
        tmp = dest.with_suffix(".part")
        with tmp.open("wb") as out:
            np.savez(out, run=json.dumps(run), **arrays)
        tmp.replace(dest)
        runs.commit()
        print(
            name,
            round(time.perf_counter() - ready, 1),
            "seconds, peak GB",
            round(torch.cuda.max_memory_allocated() / 1e9, 2),
            flush=True,
        )

    def cpu(t):
        return t.cpu().numpy()

    def pack(t):
        return cpu(t.contiguous().view(torch.uint16))

    # One fixed-image K per receiver. Save Q separately for CPU cross-fitting.
    for l in range(24):
        if (ROOT / f"B{l:02d}.npz").exists():
            continue
        results = []
        keys = []
        for j in range(4 * l, 4 * l + 4, 2):
            q, k, t, mass, logits, s = forward([f"B{j}", f"B{j + 1}"])
            k = k.unflatten(0, (2, 4))
            assert torch.equal(k, k[:, :1].expand_as(k))
            keys.append(pack(k[:, 0]))
            results.append((pack(q), cpu(t), cpu(mass), cpu(logits)))
        save(f"K{l:02d}.npz", k=np.concatenate(keys))
        save(
            f"B{l:02d}.npz",
            **{
                n: np.concatenate(v).reshape(4, 4, *v[0].shape[1:])
                for n, v in zip(["q", "text", "mass", "logits"], zip(*results))
            },
        )

    order = meta["fit"] + [i for i in range(24) if i not in meta["fit"]]
    for group in range(3):
        name = f"moments{group}.npz"
        if (ROOT / name).exists():
            continue
        totals = {}

        def add(key, x):
            if key not in totals:
                totals[key] = torch.zeros_like(x, dtype=torch.float64)
            totals[key].add_(x)

        for j in order[8 * group : 8 * group + 8]:
            results = []
            for n in range(0, 81, 9):
                q, k, t, mass, logits, s = forward(
                    [f"A{j}_{p}" for p in range(n, n + 9)]
                )
                w = torch.from_numpy(masks[j, n : n + 9]).cuda()
                x = k.float() / 128**0.5
                obj = torch.einsum("bn,bhnd->bhd", w, x)
                results.append((pack(q), cpu(obj), cpu(logits), cpu(mass)))
                x -= x.mean(-2, keepdim=True)
                add("mean", x.sum(0))
                add("G", (x.mT @ x).sum(0))
                if group == 0:
                    grid = x.unflatten(2, (24, 24))
                    for axis in (2, 3):
                        d = grid.diff(dim=axis).flatten(2, 3)
                        add("R", (d.mT @ d).sum(0) * (576 / 1104))
                        del d
                else:
                    pi = s.softmax(-1).unsqueeze(-2)
                    mu = pi @ x
                    add("H", (x.mT @ (pi.mT * x) - mu.mT @ mu).sum(0))
                del x, k
            save(
                f"A{j:02d}.npz",
                **{
                    n: np.concatenate(v)
                    for n, v in zip(["q", "obj", "logits", "mass"], zip(*results))
                },
            )
        save(name, **{key: cpu((v / 648).float()) for key, v in totals.items()})
    print(
        run, "setup", ready - start, "elapsed", time.perf_counter() - ready, flush=True
    )
