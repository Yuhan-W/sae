"""Visual-edge replay at the last prompt token. Single L40S, no GPU fallback."""

import io
import json
import time
import zipfile
from pathlib import Path

import modal
import numpy as np

app = modal.App("binding-direct-spectrum")
models = modal.Volume.from_name("sae-visual-binding-models")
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
image = image.add_local_dir("tmp/direct", "/panels")
BATCH = 128
OUT = Path("experiments/visual_binding/results/direct-spectrum")


class Receiver:
    record = None  # set to a list to keep each block's visual attention during replay

    def __init__(self, name, meta, z):
        import torch
        from transformers import (
            AutoProcessor,
            LlavaForConditionalGeneration,
            Qwen2VLForConditionalGeneration,
            Qwen2VLImageProcessor,
        )

        self.name = name
        self.z = z
        self.rows = meta["rows"]
        model, rev = meta["models"][name]
        ll = name == "llava"
        self.proc = AutoProcessor.from_pretrained(
            model, revision=rev, **({} if ll else {"use_fast": True})
        )
        if not ll:
            self.proc.image_processor = Qwen2VLImageProcessor.from_pretrained(
                model, revision=rev, min_pixels=448**2, max_pixels=448**2
            )
        self.model = (
            (LlavaForConditionalGeneration if ll else Qwen2VLForConditionalGeneration)
            .from_pretrained(
                model, revision=rev, dtype=torch.bfloat16, attn_implementation="sdpa"
            )
            .eval()
            .cuda()
        )
        self.lm = self.model.model.language_model
        self.blocks = self.lm.layers[-12:]
        self.tokens = [
            self.proc.tokenizer.encode(c, add_special_tokens=False)
            for c in meta["colors"]
        ]
        self.ids = [a[0] for a in self.tokens]
        assert len(set(self.ids)) == 6
        self.heads = 32 if ll else 28
        self.n = 576 if ll else 256
        self.image_id = (
            self.model.config.image_token_index
            if ll
            else self.model.config.image_token_id
        )
        self.out_weight = self.model.lm_head.weight[self.ids].contiguous()
        print(name, self.tokens, flush=True)

    def forward(self, key, task="prompts", capture=True):
        import torch
        from PIL import Image

        im = Image.open(io.BytesIO(self.z.read(key))).convert("RGB")
        questions = self.rows[key][task]
        if self.name == "llava":
            texts = ["USER: <image>\n" + q + " ASSISTANT:" for q in questions]
        else:
            texts = [
                self.proc.apply_chat_template(
                    [
                        dict(
                            role="user",
                            content=[dict(type="image"), dict(type="text", text=q)],
                        )
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for q in questions
            ]
        inp = self.proc(
            text=texts, images=[im] * len(texts), return_tensors="pt", padding=True
        ).to("cuda")
        assert inp.attention_mask.all()
        mask = inp.input_ids == self.image_id
        a = int(mask[0].nonzero()[0].item())
        self.sl = slice(a, a + self.n)
        assert mask[:, self.sl].all() and (mask.sum(1) == self.n).all()
        self.kv = []
        qlist = []
        handles = []

        def start(m, args, kw):
            self.h = (
                args[0][0, -1].clone() if args else kw["hidden_states"][0, -1].clone()
            )

        def take(m, args, kw):
            h = kw["hidden_states"] if "hidden_states" in kw else args[0]
            qlist.append(m.q_proj(h)[:, -1].clone())
            if not capture:
                return
            cs = kw["position_embeddings"]
            if self.name == "qwen":
                cs = [
                    torch.cat(
                        [p[j % 3] for j, p in enumerate(t.split([16, 24, 24] * 2, -1))],
                        -1,
                    )
                    for t in cs
                ]
            c, s = [t[0, :, None, :] for t in cs]
            self.cs = (c[-1], s[-1])
            k, v = [
                proj(h)[0].reshape(len(c), -1, 128) for proj in [m.k_proj, m.v_proj]
            ]
            k = self.rotate(k, c, s)
            if len(texts) > 1:
                raw = m.k_proj(h)[:, self.sl]
                assert torch.equal(raw, raw[:1].expand_as(raw))
            self.kv.append(
                tuple(
                    t[:-1]
                    .transpose(0, 1)
                    .repeat_interleave(self.heads // t.shape[1], 0)
                    .float()
                    .contiguous()
                    for t in [k, v]
                )
            )

        handles.append(
            self.blocks[0].register_forward_pre_hook(start, with_kwargs=True)
        )
        for b in self.blocks:
            handles.append(
                b.self_attn.register_forward_pre_hook(take, with_kwargs=True)
            )
        try:
            kwargs = dict(logits_to_keep=1) if self.name == "llava" else {}
            self.native = (
                self.model(**inp, use_cache=False, **kwargs)
                .logits[:, -1, self.ids]
                .float()
            )
        finally:
            for h in handles:
                h.remove()
        return torch.stack(qlist, 1).flatten(1).float()

    @staticmethod
    def rotate(x, c, s):
        import torch

        a, b = x.chunk(2, -1)
        return x * c + torch.cat([-b, a], -1) * s

    def replay(self, commands, raw=False):
        # Prefix K,V are invariant. Row zero supplies the live unedited reference
        # for visual edges. Other rows recompute their own text and self edges.
        import torch

        answers = []
        base = None
        for part in commands.split(BATCH - 2):
            h = self.h.expand(BATCH, -1)
            delta = part.new_zeros((BATCH, 12, self.heads, 128))
            delta[2 : 2 + len(part)] = part.reshape(-1, 12, self.heads, 128)
            for i, (block, (k, v)) in enumerate(zip(self.blocks, self.kv)):
                m = block.self_attn
                norm = block.input_layernorm(h)
                q = m.q_proj(norm).view(BATCH, self.heads, 128)
                kt, vt = [
                    p(norm)
                    .view(BATCH, -1, 128)
                    .repeat_interleave(self.heads // kcount, 1)
                    for p, kcount in [
                        (m.k_proj, m.k_proj.out_features // 128),
                        (m.v_proj, m.v_proj.out_features // 128),
                    ]
                ]
                qt = self.rotate(q, *self.cs).float()
                kt = self.rotate(kt, *self.cs).float()
                last = (qt * kt).sum(-1, keepdim=True)
                scores = (qt.transpose(0, 1) @ k.mT).transpose(0, 1)
                if raw:
                    visual = self.rotate(
                        (q[:1].float() + delta[:, i]).bfloat16(), *self.cs
                    ).float()
                else:
                    visual = qt[:1] + delta[:, i]
                scores[:, :, self.sl] = (
                    visual.transpose(0, 1) @ k[:, self.sl].mT
                ).transpose(0, 1)
                a = (
                    (torch.cat([scores, last], -1) * (128**-0.5))
                    .softmax(-1)
                    .bfloat16()
                    .float()
                )
                if self.record is not None:
                    self.record.append(a[: 2 + len(part), :, self.sl].clone())
                o = (a[:, :, :-1].transpose(0, 1) @ v).transpose(0, 1) + a[
                    :, :, -1:
                ] * vt.float()
                h = h + m.o_proj(o.flatten(1).bfloat16())
                h = h + block.mlp(block.post_attention_layernorm(h))
            logits = torch.nn.functional.linear(
                self.lm.norm(h), self.out_weight
            ).float()
            torch.testing.assert_close(logits[0], logits[1], atol=0, rtol=0)
            if base is not None:
                torch.testing.assert_close(base, logits[0], atol=0, rtol=0)
            base = logits[0].clone()
            answers.append(logits[2 : 2 + len(part)])
        return base, torch.cat(answers)


@app.function(
    image=image,
    gpu="L40S",
    max_containers=1,
    scaledown_window=2,
    cpu=3,
    memory=32768,
    timeout=1800,
    env={"HF_HUB_OFFLINE": "1"},
    volumes={"/model-cache": models.with_mount_options(read_only=True)},
)
def run(name, smoke=True):
    import torch

    start = time.perf_counter()
    torch.set_num_threads(3)
    torch.set_grad_enabled(False)
    torch.manual_seed(20261205)
    z = zipfile.ZipFile("/panels/images.zip")
    meta = json.loads(z.read("meta.json"))
    r = Receiver(name, meta, z)
    ready = time.perf_counter()
    if smoke:
        for key in ["cal-0", "test-0-0", "corners-0"]:
            q = r.forward(key)
            d = torch.as_tensor(
                np.load("/panels/" + name + ".npz")["motion/smooth/128"], device="cuda"
            )
            base, y = r.replay(torch.cat([d, -d]))
            print(
                key,
                base.tolist(),
                r.native[0].tolist(),
                (base - r.native[0]).abs().max().item(),
                y.argmax(1).tolist(),
                flush=True,
            )
            assert (base - r.native[0]).abs().max() < 1.0
            if name == "llava" and len(q) > 1:
                print(
                    "full interchange",
                    r.replay(q - q[:1], raw=True)[1].argmax(1).tolist(),
                    flush=True,
                )
        return {}
    return measure(r, meta, start, ready)


@app.local_entrypoint()
def main(model: str = "both", smoke: bool = True):
    for name in ["llava", "qwen"] if model == "both" else [model]:
        result = run.remote(name, smoke)
        if not smoke:
            OUT.mkdir(exist_ok=True, parents=True)
            (OUT / (name + ".json")).write_text(json.dumps(result, allow_nan=False))


def targets(logits, labels):
    idx = np.arange(len(labels))
    alt = logits.copy()
    alt[idx, labels] = -np.inf
    return int((logits.argmax(1) == labels).sum()), float(
        (logits[idx, labels] - alt.max(1)).sum()
    )


def composition(r, meta):
    import torch

    torch.manual_seed(meta["seed"] + 1)
    xs, ys, fit_hits = [], [], 0
    for i in range(24):
        q = []
        for rot in range(4):
            key = f"train-{i}-{rot}"
            row = r.rows[key]
            q.append(r.forward(key, capture=False).cpu())
            fit_hits += int(
                (r.native.argmax(1).cpu().numpy() == row["labels"][:3]).sum()
            )
        q = torch.cat(q)
        p = torch.tensor(row["pos"][:3], dtype=q.dtype).repeat(4, 1)
        xs.append(p - p.mean(0))
        ys.append(q - q.mean(0))
    axes = torch.linalg.lstsq(torch.cat(xs), torch.cat(ys)).solution.T.contiguous()
    u, s, vt = torch.linalg.svd(axes, full_matrices=False)
    random = torch.randn(
        axes.shape, generator=torch.Generator().manual_seed(meta["seed"] + 1)
    )
    random = torch.linalg.qr(random - u @ (u.T @ random))[0] @ (u.T @ axes)
    torch.testing.assert_close(random.T @ random, axes.T @ axes, atol=0.002, rtol=1e-4)
    rank = (u[:, :1] * s[:1]) @ vt[:1]
    axes, random, rank = [a.cuda() for a in (axes, random, rank)]
    scores = {a: np.zeros(2) for a in meta["scales"]}
    rows = {}
    for i in range(8):
        key = f"valid-{i}-0"
        row = r.rows[key]
        r.forward(key)
        x = torch.tensor(row["pos"][1:3], device="cuda", dtype=torch.float32)
        base, all_y = r.replay(torch.cat([a * (x @ axes.T) for a in scores]), raw=True)
        for a, y in zip(scores, all_y.view(-1, 2, 6).cpu().numpy()):
            labels = row["labels"][1:3]
            scores[a][0] += targets(y, labels)[0]
            for j, t in enumerate(labels):
                scores[a][1] += float(
                    y[j, t] - max(y[j, l] for l in row["labels"] if l != t)
                )
        rows[key] = dict(
            base=base.tolist(), native=r.native.tolist(), validation=all_y.tolist()
        )
    scale = max(scores, key=lambda a: tuple(scores[a]))
    print(
        "LLaVA composition fit",
        fit_hits,
        "calibration",
        scores,
        "scale",
        scale,
        flush=True,
    )
    for key, row in r.rows.items():
        if key.count("-") != 2 or key.startswith(("train-", "valid-")):
            continue
        for task in ["prompts", "position"] if key.startswith("test-") else ["prompts"]:
            q = r.forward(key, task)
            p = torch.tensor(row["pos"], device="cuda", dtype=q.dtype)
            x = p[1:] - p[0]
            cmd = scale * x @ axes.T
            norms = cmd.norm(dim=1, keepdim=True)

            def match(a):
                return torch.nn.functional.normalize(a, dim=1) * norms

            edits = dict(
                axis=cmd,
                full_q=q[1:] - q[0:1],
                random=match(x @ random.T),
                rank_one=scale * x @ rank.T,
                rank_matched=match(x @ rank.T),
            )
            for name, sign in dict(
                horizontal=(1, 0), vertical=(0, 1), flip_x=(-1, 1), flip_y=(1, -1)
            ).items():
                edits[name] = match((x * x.new_tensor(sign)) @ axes.T)
            base, logits = r.replay(torch.cat(list(edits.values())), raw=True)
            rows[key + ("/position" if task == "position" else "")] = dict(
                base=base.tolist(),
                native=r.native.tolist(),
                scores={n: y.tolist() for n, y in zip(edits, logits.split(3))},
            )
    return dict(
        scale=scale,
        scales={a: v.tolist() for a, v in scores.items()},
        fit_hits=fit_hits,
        singular=s.tolist(),
        gram=(axes.T @ axes).tolist(),
        rows=rows,
    )


NORMS = (50, 100, 150, 225, 300, 450, 600)
BETAS = (0, 0.25, 0.5, 1)
SOURCES = ("motion", "referent")


def commands(delta, full, beta, norm):
    # Normalize both parts using the complete basis before applying any cut.

    c = delta.clone()
    for a, w in [(0, 1.0), (2, beta)]:
        part = c[:, a : a + 2]
        part *= w / (part @ full[a : a + 2]).norm(dim=1, keepdim=True).clamp_min(1e-8)
    return c * (norm / (c @ full).norm(dim=1, keepdim=True))


def calibrate(r, basis):
    import torch

    keys = [(s, b, n) for s in SOURCES for b in BETAS for n in NORMS]
    metrics = {k: np.zeros(2) for k in keys}
    logs = []
    for i in range(24):
        key = f"cal-{i}"
        row = r.rows[key]
        r.forward(key)
        delta = torch.tensor(row["delta"], device="cuda")
        edits = []
        for s in SOURCES:
            full = basis[s + "/smooth/128"]
            for b in BETAS:
                cmd = commands(delta, full, b, 1) @ full
                edits.extend([cmd * n for n in NORMS])
        base, y = r.replay(torch.cat(edits))
        scores = y.view(-1, 4, 6).cpu().numpy()
        for k, v in zip(keys, scores):
            metrics[k] += targets(v, row["labels"][1:])
        logs.append(
            dict(
                base=base.tolist(), native=r.native[0].tolist(), scores=scores.tolist()
            )
        )
    choices = {}
    for s in SOURCES:
        for tag in ("linear", "curved"):
            opts = [k for k in keys if k[0] == s and (k[1] == 0) == (tag == "linear")]
            best = max(opts, key=lambda k: tuple(metrics[k]))
            choices[s + "/" + tag] = best[1:]
    print("Cardinal selection", choices, flush=True)
    return choices, dict(
        keys=keys, metrics=[metrics[k].tolist() for k in keys], rows=logs
    )


def field_stats(r, commands):

    # First command is the full reference. Measure a centered field for each
    # target, preserving head identity. No observed answer enters the matching.
    count, n, _ = commands.shape
    u = commands.reshape(count * n, 12, r.heads, 128)
    ss = 0
    cross = 0
    for i, (k, _) in enumerate(r.kv):
        score = (u[:, i].transpose(0, 1) @ k[:, r.sl].mT).transpose(0, 1) / 128**0.5
        score -= score.mean(-1, keepdim=True)
        score = score.reshape(count, n, -1)
        ss = ss + score.square().sum(-1)
        cross = cross + (score * score[:1]).sum(-1)
    length = ss.sqrt()
    return length, cross / (length * length[:1])


def spectral(r, choices, basis):
    import torch

    results = []
    variants = ["smooth/128"] + [
        f"{o}/{d}" for o in ["smooth", "gain"] for d in [4, 8, 16, 32, 64]
    ]
    mats = {s: torch.stack([basis[s + "/" + v] for v in variants]) for s in SOURCES}
    for layout in ["axis", "corners", "angle"]:
        for i in range(48):
            key = f"{layout}-{i}"
            row = r.rows[key]
            r.forward(key)
            delta = torch.tensor(row["delta"], device="cuda")
            labels = row["labels"][1:]
            edits = []
            records = []
            for tag, (beta, norm) in choices.items():
                mat = mats[tag.split("/")[0]]
                c = commands(delta, mat[0], beta, norm)
                direct = c @ mat
                size = direct.norm(dim=2)
                strength, cos = field_stats(r, direct)
                assert torch.isfinite(cos).all()
                for mode, ratio in [
                    ("projected", torch.ones_like(size)),
                    ("qnorm", size[:1] / size),
                    ("field", strength[:1] / strength),
                ]:
                    for j, v in enumerate(variants):
                        if not j and mode != "projected":
                            continue
                        edits.append(direct[j] * ratio[j, :, None])
                records.append(
                    dict(
                        command=tag,
                        qnorm=size.tolist(),
                        strength=strength.tolist(),
                        cos=cos.tolist(),
                    )
                )
            base, y = r.replay(torch.cat(edits))
            results.append(
                dict(
                    key=key,
                    base=base.tolist(),
                    native=r.native[0].tolist(),
                    labels=labels,
                    stats=records,
                    logits=y.view(len(records), 31, len(labels), 6).tolist(),
                )
            )
            if i % 12 == 11:
                print(layout, i + 1, flush=True)
    return dict(
        variants=variants, matching=["projected", "qnorm", "field"], rows=results
    )


def measure(r, meta, start, ready):
    import torch

    basis = {
        k: torch.tensor(a, device="cuda")
        for k, a in np.load("/panels/" + r.name + ".npz").items()
    }
    for s in SOURCES:
        assert torch.equal(basis[s + "/smooth/128"], basis[s + "/gain/128"])
    result = dict(
        model=meta["models"][r.name],
        tokens=r.tokens,
        device=torch.cuda.get_device_name(),
        setup=ready - start,
    )
    result["audit"] = audit(r, basis)
    if r.name == "llava":
        result["composition"] = composition(r, meta)
        print("Composition completed", time.perf_counter() - ready, flush=True)
    choices, cal = calibrate(r, basis)
    result.update(
        choices=choices, calibration=cal, spectrum=spectral(r, choices, basis)
    )
    result.update(
        elapsed=time.perf_counter() - ready, peak=torch.cuda.max_memory_allocated()
    )
    print("Finished", r.name, result["elapsed"], "seconds", flush=True)
    return result


def audit(r, basis):
    """Compare nonzero cached edits against full sequence forwards with attention hooks."""
    import torch

    key = "cal-0"
    r.forward(key)
    u = basis["motion/smooth/128"][:2]
    d = 225 * torch.nn.functional.normalize(torch.cat([u, -u]), dim=1)
    base, edited = r.replay(d)
    refkeys = r.kv
    cs = r.cs
    sl = r.sl
    # The reference visual query is taken from the standard, unedited forward.
    native_q = r.forward(key).reshape(12, r.heads, 128)
    reference = r.rotate(native_q.bfloat16(), *cs).float()
    rows = []
    for delta in d.reshape(-1, 12, r.heads, 128):
        hooks = []

        def hook(i):
            def replace(m, args, kw, out):
                h = kw["hidden_states"] if "hidden_states" in kw else args[0]
                q, kt, vt = [
                    p(h)[0, -1].reshape(-1, 128) for p in (m.q_proj, m.k_proj, m.v_proj)
                ]
                k, v = refkeys[i]
                kt = r.rotate(kt, *cs).repeat_interleave(len(q) // len(kt), 0)
                vt = vt.repeat_interleave(len(q) // len(vt), 0)
                kk = torch.cat([k, kt[:, None].float()], 1)
                vv = torch.cat([v, vt[:, None].float()], 1)
                s = torch.einsum("hd,hnd->hn", r.rotate(q, *cs).float(), kk)
                s[:, sl] = torch.einsum(
                    "hd,hnd->hn", reference[i] + delta[i], kk[:, sl]
                )
                a = (s / 128**0.5).softmax(-1).bfloat16().float()
                z = torch.einsum("hn,hnd->hd", a, vv)
                out[0][0, -1] = m.o_proj(z.flatten().bfloat16())
                return out

            return replace

        for i, b in enumerate(r.blocks):
            hooks.append(b.self_attn.register_forward_hook(hook(i), with_kwargs=True))
        try:
            r.forward(key, capture=False)
            rows.append(r.native[0])
        finally:
            for h in hooks:
                h.remove()
    full = torch.stack(rows)
    err = (edited - full).abs().max().item()
    print(
        "Edited replay check",
        err,
        edited.argmax(1).tolist(),
        full.argmax(1).tolist(),
        flush=True,
    )
    assert err < 1.0
    return dict(
        max_error=err,
        reference=full.tolist(),
        cached=edited.tolist(),
        base=base.tolist(),
    )
