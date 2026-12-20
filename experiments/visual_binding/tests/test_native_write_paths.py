import torch
import numpy as np
from experiments.visual_binding.circuits.native_write_paths import LAYERS, decompose


def test_signed_projection_including_cancellation():
    obs = {}
    x = torch.arange(4, dtype=torch.float32)[:, None, None].expand(4, 2, 4)
    for l in LAYERS:
        obs["in", l] = (l - 13) * x
        obs["mid", l] = obs["in", l] + 2 * x
        obs["out", l] = obs["mid", l] - x
        obs["paths", l] = torch.stack([x[:, 1], x[:, 1], 2 * x[:, 1]], 1)
    result = decompose(obs)
    assert np.isclose(result["last"]["attn16"][0][-1], 2 / 9)
    assert np.isclose(result["last"]["mlp16"][0][-1], -1 / 9)
    assert np.isclose(result["ref"]["mlp15"][0][-1], -1 / 3)
