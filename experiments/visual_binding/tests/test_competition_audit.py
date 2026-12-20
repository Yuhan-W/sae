"""Small checks for layout balance, attention path masks and crossover estimands."""

import numpy as np
import pytest

pytest.importorskip("modal")
from experiments.visual_binding.steering.competition_audit import (
    COLORS_LIST,
    DEV,
    TOTAL,
    pairs,
    plan_masks,
    scenes,
)
from experiments.visual_binding.steering.analyze_competition_audit import interact, margins


def test_controlled_geometry_and_roles():
    for ix in (range(DEV), range(DEV, TOTAL)):
        counts = np.zeros((3, 6), int)
        for i in ix:
            _, masks, meta = scenes(i)
            for j, color in enumerate(meta["colors"][:3]):
                counts[j, COLORS_LIST.index(color)] += 1
            for f, n in pairs(meta)[2:4]:
                u, v = np.array(meta["moving"])[[f, n]] - meta["target"]
                np.testing.assert_array_equal(u, 2 * v)
                assert np.linalg.norm(v) == 84
            np.testing.assert_array_equal(masks[:, 0], np.broadcast_to(masks[0, 0], masks[:, 0].shape))
            np.testing.assert_array_equal(masks[3:5, 1], np.broadcast_to(masks[0, 1], masks[3:5, 1].shape))
        assert (counts == len(ix) // 6).all()


def test_score_regions_partition_and_controls():
    _, masks, _ = scenes(DEV)
    h = np.zeros((12, 28), bool)
    h[1, 5] = True
    score, ov = plan_masks(masks, dict(chosen=h, controls=[h] * 3), DEV, 3)
    assert (ov.sum(0) == 1).all()
    assert score[4].sum() == score[2].sum()
    assert not (score[4] & score[2]).any()
    np.testing.assert_array_equal(score[-1], score[2] & score[5])


def test_crossover_cancels_common_shifts():
    rng = np.random.default_rng(41)
    z = rng.normal(size=(12, 2, 2, 6))
    s = margins(z + rng.normal(size=(12, 2, 2, 1)))
    np.testing.assert_allclose(s, margins(z))
    effect = interact(s[:, :, 1] - s[:, :, 0])
    np.testing.assert_allclose(effect[:, 0] + effect[:, 1], effect[:, 2])


def test_local_scores_and_value_writes_against_explicit_softmax():
    """Check row indexing and normalization with different live text scores per variant."""
    import torch
    from experiments.visual_binding.steering.competition_audit import bind, EDITS

    class ToyAttention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.q_proj = torch.nn.Identity()
            self.k_proj = torch.nn.Identity()
            self.v_proj = torch.nn.Identity()
            self.o_proj = torch.nn.Identity()
            self.rope_scaling = {"mrope_section": [16, 24, 24]}
            self.scaling = 128**-0.5

        def forward(self, q, k, v, position_embeddings):
            self.q_proj(q)
            self.k_proj(k)
            self.v_proj(v)
            return self.o_proj(torch.zeros_like(q))

    model = ToyAttention()
    n = len(EDITS)
    gen = torch.Generator().manual_seed(2026)
    q = torch.randn(n, 6, 3584, generator=gen)
    k, v = [torch.randn(1, 6, 512, generator=gen).repeat(n, 1, 1) for _ in range(2)]
    donors = torch.randn(2, 3584, generator=gen)
    tables = torch.ones(3, n, 6, 128)
    scores = torch.eye(4, dtype=torch.bool)
    mask = torch.zeros(10, 28, 4, dtype=torch.bool)
    mask[:4] = scores[:, None]
    mask[5, 0] = True
    handles = []
    bind(model, slice(1, 5), donors, mask, scores, handles, [])
    try:
        out = model(q, k, v, position_embeddings=(tables, torch.zeros_like(tables)))
    finally:
        for h in handles:
            h.remove()
    torch.testing.assert_close(out[0], torch.zeros_like(out[0]))
    for name in (
        "only_target",
        "remove_target",
        "only_v_target",
        "remove_v_target",
        "only_v_text",
        "remove_v_text",
        "only_heads",
        "remove_heads",
    ):
        j = EDITS.index(name)
        for head in (0, 1):
            sl = slice(head * 128, head * 128 + 128)
            live = k[j, :, :128] @ q[j, -1, sl] * model.scaling
            pair = live.repeat(2, 1)
            pair[:, 1:5] = donors[:, sl] @ k[j, 1:5, :128].T * model.scaling
            first, second = (0, 1) if name.startswith("only") else (1, 0)
            selected = [0, 5] if name.endswith("text") else [1]
            if name.endswith("heads"):
                selected = [1, 2, 3, 4] if head == 0 else []
            if "_v_" in name:
                weights = pair.softmax(-1)[first].clone()
                weights[selected] = pair.softmax(-1)[second, selected]
            else:
                logits = pair[first].clone()
                logits[selected] = pair[second, selected]
                weights = logits.softmax(-1)
            expected = (weights - live.softmax(-1)) @ v[j, :, :128]
            torch.testing.assert_close(out[j, -1, sl], expected, atol=2e-6, rtol=1e-4)


def test_mass_and_profile_swap():
    import torch
    from experiments.visual_binding.steering.competition_audit import swap_mass

    g = torch.Generator().manual_seed(23)
    vis = slice(2, 7)
    logits = torch.randn(2, 4, 10, dtype=torch.float64, generator=g)
    source = torch.randn(2, 4, 5, dtype=torch.float64, generator=g)
    other = logits.clone()
    other[:, :, vis] = source.flip(0)
    result = swap_mass(logits, source, vis)
    torch.testing.assert_close(result[:, :, vis].sum(-1), other.softmax(-1)[:, :, vis].sum(-1))
    torch.testing.assert_close(
        result[:, :, vis] / result[:, :, vis].sum(-1, keepdims=True), source.softmax(-1)
    )
    torch.testing.assert_close(result.sum(-1), torch.ones_like(logits[:, :, 0]))
