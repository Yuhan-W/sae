import torch

from experiments.visual_binding.spectral.analyze_query_basis import decompose, spatial


def test_score_partition():
    rng = torch.Generator().manual_seed(12)
    masks = torch.eye(256, dtype=torch.double)[[19, 83, 170]][None]
    design = spatial(masks)
    scores = design[:, None, :, [0, 1, 3, 5, 6, 14, 28]]
    scores = scores.expand(1, 2, 256, 7)
    a = torch.rand(1, 2, 256, generator=rng, dtype=torch.double)
    a = 0.3 * a / a.sum(-1, keepdim=True)
    for weighted in (True, False):
        vals = decompose(scores, a, design, weighted)
        # Each column is represented exactly by the indicated block or earlier terms.
        for i in range(7):
            assert vals[:, :, i, i + 1 :, 0].max() < 100 * torch.finfo(scores.dtype).eps
            assert vals[:, :, i, i, 0].min() > 1e-7
        if weighted:
            torch.testing.assert_close(vals[:, :, 0, 0, 0], torch.full((1, 2), 0.21, dtype=torch.double))
            # Explicit softmax Fisher with an aggregated text bin.
            prob = torch.cat([a, torch.full((1, 2, 1), 0.7, dtype=torch.double)], -1)
            fisher = torch.diag_embed(prob) - prob[..., None] * prob[..., None, :]
            diff = torch.nn.functional.pad(scores - scores[..., :1], (0, 0, 0, 1))
            expected = (diff.mT @ fisher @ diff).diagonal(dim1=-2, dim2=-1)
            torch.testing.assert_close(vals[..., 1].sum(-1), expected)
        else:
            torch.testing.assert_close(vals[..., 1:, 0].sum(-1), scores.var(-2, unbiased=False))
        rev = decompose(scores, a, spatial(masks, True), weighted, True)
        torch.testing.assert_close(rev[..., 4:6, :].sum(-2), vals[..., 4:6, :].sum(-2))
