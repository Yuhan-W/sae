"""Collect native question switches and frozen motion edits on the overview scenes.

python -m experiments.visual_binding.transfer.overview_collect   # stage inputs
modal run -m experiments.visual_binding.transfer.overview_collect --smoke
modal run -m experiments.visual_binding.transfer.overview_collect

The motion basis, quadratic weight and command norm are the frozen direct-spectrum choices.
No strength is selected on these scenes. Scene 00 was fixed as the display example beforehand.
"""

import io
import json
import zipfile
from pathlib import Path

import modal
import numpy as np

from experiments.visual_binding.spectral.direct_run import (
    Receiver,
    commands,
    image as runtime,
    models,
)

ROOT = Path("output/binding_circuit/overview-scenes")
STAGE = Path("tmp/overview")
SPECTRUM = Path("experiments/visual_binding/results/direct-spectrum")
SHAPES = ("cube", "sphere", "cylinder", "pyramid")
TASKS = SHAPES[::-1]  # the cube goes last: its state receives the edits
SEED = 2026122110
app = modal.App("binding-overview-scenes")
image = runtime.add_local_dir("tmp/overview", "/overview")


def stage():
    from PIL import Image

    from experiments.visual_binding.spectral.basis_intervention import features

    STAGE.mkdir(parents=True, exist_ok=True)
    source = json.loads(zipfile.ZipFile("tmp/direct/images.zip").read("meta.json"))
    rows = {}
    with zipfile.ZipFile(STAGE / "scenes.zip", "w") as f:
        for path in sorted(ROOT.glob("[0-9][0-9].json")):
            spec = json.loads(path.read_text())
            im = Image.open(path.with_suffix(".png")).convert("RGB")
            b = io.BytesIO()
            im.resize((448, 448), Image.Resampling.LANCZOS).save(b, format="PNG")
            f.writestr(path.stem, b.getvalue())
            # Slots are in units of 448 / 3 pixels; the basis uses 28-pixel tokens.
            points = np.array([o["slot"] for o in spec["objects"]]) * 16 / 3
            pos = features(points)
            rows[path.stem] = dict(
                points=points.tolist(),
                labels=[source["colors"].index(o["color"]) for o in spec["objects"]],
                delta=(pos[1:] - pos[0]).tolist(),
                **{s: [f"What color is the {s}? Answer with one word."] for s in SHAPES},
            )
        choices = {
            m: json.loads((SPECTRUM / f"{m}-summary.json").read_text())["choices"][
                "motion/curved"
            ]
            for m in source["models"]
        }
        f.writestr(
            "meta.json",
            json.dumps(
                dict(rows=rows, colors=source["colors"], models=source["models"],
                     choices=choices, seed=SEED)
            ),
        )
    print(len(rows), choices)


def bits(x):
    """Store float32 values that came from bfloat16 without loss."""
    import torch

    x = x.bfloat16()
    return x.contiguous().view(torch.uint16).cpu().numpy()


@app.function(
    image=image, gpu="L40S", max_containers=2, scaledown_window=2, cpu=3, memory=32768,
    timeout=1800, env={"HF_HUB_OFFLINE": "1"},
    volumes={"/model-cache": models.with_mount_options(read_only=True)},
)
def collect(name, smoke):
    import torch

    torch.set_grad_enabled(False)
    z = zipfile.ZipFile("/overview/scenes.zip")
    meta = json.loads(z.read("meta.json"))
    r = Receiver(name, meta, z)
    basis = torch.tensor(np.load(f"/panels/{name}.npz")["motion/smooth/128"], device="cuda")
    beta, norm = meta["choices"][name]
    noise = torch.randn(3, basis.shape[1], generator=torch.Generator().manual_seed(SEED)).cuda()
    span = torch.linalg.qr(basis.T)[0]
    noise -= (noise @ span) @ span.T
    noise *= norm / noise.norm(dim=1, keepdim=True)
    out, error = {}, 0.0
    for key in list(meta["rows"])[: 1 if smoke else None]:
        delta = torch.tensor(meta["rows"][key]["delta"], device="cuda")
        native, attention, scores, raw = [], [], [], {}
        for task in TASKS:
            raw[task] = r.forward(key, task)
            q = r.rotate(raw[task].reshape(12, r.heads, 128).bfloat16(), *r.cs).float()
            keys = torch.stack([k[:, r.sl] for k, _ in r.kv])
            scores.append(torch.einsum("bhd,bhnd->bhn", q, keys) / 128**0.5)
            native.append(r.native[0].clone())
            r.record = []
            base, _ = r.replay(torch.zeros(1, basis.shape[1], device="cuda"))
            attention.append(torch.stack([a[0] for a in r.record]))
            error = max(error, (base - r.native[0]).abs().max().item())
        edits = dict(
            motion=commands(delta, basis, beta, norm) @ basis,
            exchange=commands(delta[:, [1, 0, 3, 2]], basis, beta, norm) @ basis,
            random=noise,
        )
        r.record = []
        _, logits = r.replay(torch.cat(list(edits.values())))
        steered = torch.stack([a[2:] for a in r.record], 1)
        full = torch.cat([raw[s] - raw["cube"] for s in SHAPES[1:]])
        r.record = None
        _, swapped = r.replay(full, raw=True)
        fields = torch.einsum(
            "fbhd,bhnd->fbhn", basis.reshape(4, 12, r.heads, 128), keys
        ) / 128**0.5
        flip = lambda x: torch.stack(x[::-1]).cpu().numpy()  # back to SHAPES order
        out |= {
            f"{key}/native": flip(native),
            f"{key}/attention": flip(attention).astype("f"),
            f"{key}/scores": flip(scores).astype("f"),
            f"{key}/fields": fields.cpu().numpy(),
            f"{key}/logits": torch.cat([logits, swapped]).cpu().numpy(),
            f"{key}/steered": steered.mean(2).cpu().numpy(),
            f"{key}/steered_pyramid": steered[2].cpu().numpy(),
        }
        if key == "00":
            out["00/keys"] = bits(keys)
        print(name, key, "native", flip(native).argmax(1).tolist(),
              "labels", meta["rows"][key]["labels"],
              "edits", torch.cat([logits, swapped]).argmax(1).tolist(), flush=True)
    assert error < 1.0
    out["run"] = json.dumps(dict(
        model=meta["models"][name], beta=beta, norm=norm, seed=SEED,
        edits=[*edits, "interchange"], shapes=SHAPES, colors=meta["colors"],
        replay_error=error, gpu=torch.cuda.get_device_name()))
    b = io.BytesIO()
    np.savez_compressed(b, **out)
    return b.getvalue()


@app.local_entrypoint()
def main(smoke: bool = False):
    names = ["qwen", "llava"]
    for name, data in zip(names, list(collect.starmap([(n, smoke) for n in names]))):
        path = (STAGE if smoke else ROOT) / f"{name}.npz"
        path.write_bytes(data)
        print(path, len(data))


if __name__ == "__main__":
    stage()
