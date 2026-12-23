"""One L40S at a time. Cache shared visual keys and both complete last-token queries."""

import os
from pathlib import Path

import modal

from experiments.visual_binding.spectral.direct_run import Receiver, image, models

app = modal.App("binding-natural-pilot")
runs = modal.Volume.from_name("sae-visual-binding-runs")
ROOT = Path("tmp/p2" if os.getenv("NATURAL_PANEL") == "p2" else "tmp/natural")
image = image.add_local_file(
    "experiments/visual_binding/spectral/direct_run.py",
    "/root/experiments/visual_binding/spectral/direct_run.py",
).add_local_file(str(ROOT / "pilot.zip"), "/pilot.zip")


@app.function(
    image=image,
    gpu="L40S",
    max_containers=1,
    timeout=1200,
    scaledown_window=2,
    cpu=3,
    memory=32768,
    env={"HF_HUB_OFFLINE": "1"},
    volumes={"/model-cache": models.with_mount_options(read_only=True), "/runs": runs},
)
def collect(name):
    import hashlib
    import io
    import json
    import zipfile

    import numpy as np
    import torch
    import transformers
    from PIL import Image

    assert "L40S" in torch.cuda.get_device_name()
    torch.set_num_threads(3)
    torch.manual_seed(20261231)
    torch.set_grad_enabled(False)
    z = zipfile.ZipFile("/pilot.zip")
    meta = json.loads(z.read("meta.json"))
    sha = hashlib.sha256(Path("/pilot.zip").read_bytes()).hexdigest()
    dest = Path("/runs/natural-pilot-v1") / sha[:12] / name
    dest.mkdir(parents=True, exist_ok=True)
    r = Receiver(name, meta, z)
    ll = name == "llava"
    buf = []

    def hook(m, args, kw, out):
        h = kw["hidden_states"] if "hidden_states" in kw else args[0]
        b, n = h.shape[:2]
        cs = kw["position_embeddings"]
        if not ll:
            cs = [
                torch.cat(
                    [p[j % 3] for j, p in enumerate(t.split([16, 24, 24] * 2, -1))], -1
                )
                for t in cs
            ]
        c, s = [x.reshape(-1, n, 1, 128) for x in cs]
        q = r.rotate(m.q_proj(h[:, -1:]).view(b, 1, -1, 128), c[:, -1:], s[:, -1:])[
            :, 0
        ]
        k = r.rotate(m.k_proj(h).reshape(b, n, -1, 128), c, s).transpose(1, 2)
        assert torch.equal(k[0, :, sl], k[1, :, sl])
        rep = r.heads // k.shape[1]
        score = (
            q.float().unsqueeze(2) @ k.repeat_interleave(rep, 1).float().mT
        ).squeeze(2) / 128**0.5
        t = torch.cat((score[:, :, : sl.start], score[:, :, sl.stop :]), -1).logsumexp(
            -1
        )
        att = score.softmax(-1)
        mass = att[:, :, sl].sum(-1)
        v = m.v_proj(h).reshape(b, n, -1, 128).transpose(1, 2).repeat_interleave(rep, 1)
        got = m.o_proj((att.to(v.dtype).unsqueeze(2) @ v).reshape(b, 1, -1))
        actual = out[0][:, -1:]
        err = float((actual - got).float().norm() / actual.float().norm())
        buf.append((q, k[0, :, sl], t, mass, err))

    for block in r.blocks:
        block.self_attn.register_forward_hook(hook, with_kwargs=True)
    manifest = {}
    for key, row in meta["rows"].items():
        f = dest / (key + ".npz")
        if not f.exists():
            im = Image.open(io.BytesIO(z.read(key))).convert("RGB")
            texts = [
                "USER: <image>\n" + q + " ASSISTANT:"
                if ll
                else r.proc.apply_chat_template(
                    [
                        dict(
                            role="user",
                            content=[dict(type="image"), dict(type="text", text=q)],
                        )
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for q in row["prompts"]
            ]
            inp = r.proc(
                text=texts, images=[im, im], return_tensors="pt", padding=True
            ).to("cuda")
            assert inp.attention_mask.all(), texts
            vmask = inp.input_ids == r.image_id
            first = int(vmask[0].nonzero()[0].item())
            sl = slice(first, first + r.n)
            assert vmask[:, sl].all() and (vmask.sum(1) == r.n).all()
            buf.clear()
            logits = (
                r.model(**inp, use_cache=False, **({"logits_to_keep": 1} if ll else {}))
                .logits[:, -1]
                .float()
            )
            assert len(buf) == 12
            err = max(a[-1] for a in buf)
            assert err < 0.04, (key, err)
            q, k, t, mass = [
                torch.cat(a, dim).contiguous()
                for a, dim in zip(zip(*buf), [1, 0, 1, 1])
            ]
            assert q.dtype == k.dtype == torch.bfloat16
            run = dict(
                panel=sha,
                model=meta["models"][name],
                gpu=torch.cuda.get_device_name(),
                index=key,
                scene=row["id"],
                error=err,
                layers=list(range(20 if ll else 16, 32 if ll else 28)),
                torch=str(torch.__version__),
                transformers=transformers.__version__,
                sl=[first, sl.stop],
                answers=r.proc.tokenizer.batch_decode(logits.argmax(-1)[:, None]),
            )
            with f.with_suffix(".part").open("wb") as stream:
                np.savez(
                    stream,
                    q=q.view(torch.uint16).cpu().numpy(),
                    k=k.view(torch.uint16).cpu().numpy(),
                    text=t.cpu().numpy(),
                    mass=mass.cpu().numpy(),
                    tokens=inp.input_ids.cpu().numpy(),
                    colors=logits[:, r.ids].cpu().numpy(),
                    run=json.dumps(run),
                )
            f.with_suffix(".part").rename(f)
            if int(key) % 8 == 0:
                print(name, key, run, flush=True)
                runs.commit()
        manifest[key] = hashlib.sha256(f.read_bytes()).hexdigest()
    runs.commit()
    return str(dest.relative_to("/runs")), manifest


@app.local_entrypoint()
def main(model: str = "both"):
    import json

    for name in ["qwen", "llava"] if model == "both" else [model]:
        result = collect.remote(name)
        (ROOT / (name + ".json")).write_text(json.dumps(result))
        print("Saved", name, result[0], flush=True)
