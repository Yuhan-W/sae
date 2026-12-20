import numpy as np
import torch

from experiments.visual_binding.key_fields.analyze_key_geometry import evaluate


def test_exact_plane_with_shape_offsets():
    rng = np.random.default_rng(10)
    xy = rng.normal(size=(48, 8, 2))
    post = np.zeros((48, 8, 48, 128))
    post[..., :2] = xy[:, :, None]
    post[:, :, :, 2] = rng.normal(size=(48, 1, 48))
    post[:, 5:, :, 3] = 3
    data = dict(xy=xy, post=post, q=rng.normal(size=(48, 8, 48, 7, 128)))
    threads = torch.get_num_threads()
    try:
        torch.set_num_threads(3)
        metrics = evaluate(data, "post")
    finally:
        torch.set_num_threads(threads)
    for name in ("pc2", "xy_fit", "score_pc2", "score_decoder_plane", "score_xy_plane"):
        np.testing.assert_allclose(metrics[name], 1)
    assert min(metrics["transfer"]) > .999
    assert max(metrics["shuffled_transfer"]) < .5
