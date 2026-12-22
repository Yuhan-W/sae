"""Replay only the eight LLaVA edits displayed in Figure 6 on one L40S."""

import json
import zipfile
from pathlib import Path

import modal
import numpy as np

from experiments.visual_binding.spectral.direct_run import (
    OUT, Receiver, commands, field_stats, image, models,
)

app = modal.App("binding-axis-27-fields")
SCENE = "axis-27"
CUTS = [128, 4, 8, 16]
SLOTS = [1, 2]  # right, up


@app.function(
    image=image.add_local_file("experiments/visual_binding/spectral/direct_run.py", "/root/experiments/visual_binding/spectral/direct_run.py"), gpu="L40S", max_containers=1, scaledown_window=2,
    cpu=3, memory=32768, timeout=600, env={"HF_HUB_OFFLINE": "1"},
    volumes={"/model-cache": models.with_mount_options(read_only=True)},
)
def capture(choice):
    import torch

    device = torch.cuda.get_device_name()
    assert "L40S" in device
    torch.set_num_threads(3)
    torch.set_grad_enabled(False)
    torch.manual_seed(20261205)
    z = zipfile.ZipFile("/panels/images.zip")
    meta = json.loads(z.read("meta.json"))
    r = Receiver("llava", meta, z)
    r.forward(SCENE)
    delta = torch.tensor(r.rows[SCENE]["delta"], device="cuda")
    basis = np.load("/panels/llava.npz")
    mats = torch.tensor(np.stack([basis[f"motion/smooth/{k}"] for k in CUTS]), device="cuda")
    direct = commands(delta, mats[0], *choice) @ mats
    strength, cosine = field_stats(r, direct)
    edits = (direct * (strength[:1] / strength)[..., None])[:, SLOTS].flatten(0, 1)
    base, logits = r.replay(edits)
    u = edits.reshape(len(edits), 12, r.heads, 128)
    fields = []
    for i, (k, _) in enumerate(r.kv):
        scores = (u[:, i].transpose(0, 1) @ k[:, r.sl].mT).transpose(0, 1) / 128**0.5
        fields.append(scores - scores.mean(-1, keepdim=True))
    fields = torch.stack(fields, 1)
    norms = fields.flatten(1).norm(dim=1).reshape(len(CUTS), 2)
    torch.testing.assert_close(norms, strength[:1, SLOTS].expand_as(norms))
    return dict(device=device, model=meta["models"]["llava"], base=base.tolist(),
                logits=logits.view(len(CUTS), 2, 6).tolist(), norm=norms.tolist(),
                cosine=cosine[:, SLOTS].tolist(), strength=strength[:, SLOTS].tolist(),
                fields=fields.sum((1, 2)).reshape(len(CUTS), 2, 24, 24).cpu().numpy())


@app.local_entrypoint()
def main():
    run = json.loads((OUT / "llava.json").read_text())
    spec = run["spectrum"]
    row = next(r for r in spec["rows"] if r["key"] == SCENE)
    tag = "motion/linear"
    result = capture.remote(run["choices"][tag])
    assert result["model"] == run["model"]
    idx = [spec["variants"].index(f"smooth/{k}") for k in CUTS]
    variants = [0 if j == 0 else j + 10 * spec["matching"].index("field") for j in idx]
    expected = np.array(row["logits"])[list(run["choices"]).index(tag), variants][:, SLOTS]
    for name, key in [("strength", "strength"), ("cosine", "cos")]:
        stats = next(s for s in row["stats"] if s["command"] == tag)
        np.testing.assert_allclose(result[name], np.array(stats[key])[idx][:, SLOTS], atol=1e-5, rtol=1e-5)
    print(result["device"], "max logit difference", np.abs(expected - result["logits"]).max(), result["norm"])
    np.testing.assert_array_equal(result["base"], row["base"])
    np.testing.assert_array_equal(result["logits"], expected)
    np.savez_compressed(Path(__file__).with_name("axis-27.npz"), scene=SCENE, cuts=CUTS,
                        slots=SLOTS, choice=run["choices"][tag], **result)
