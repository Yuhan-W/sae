"""CPU checks for the query-axis comparison."""
import pytest
import torch

pytest.importorskip("modal")
from experiments.visual_binding.spectral.query_axis_audit import COLORS_LIST, candidates, choose, fisher


def test_fisher_includes_text_mass():
    rng = torch.Generator().manual_seed(19)
    keys = torch.randn(3, 7, 5, dtype=torch.double, generator=rng)
    p = torch.randn(3, 10, dtype=torch.double, generator=rng).softmax(-1)
    padded = torch.cat((keys, keys.new_zeros(3, 3, 5)), 1)
    full = padded.mT @ (torch.diag_embed(p) - p.unsqueeze(-1)*p.unsqueeze(-2)) @ padded
    torch.testing.assert_close(fisher(keys, p[:, :7]), full)


def test_axis_selection_preserves_frozen_reference():
    original = torch.tensor([[3., 0.], [0., 4.]])
    options = candidates({"original": original})
    row = dict(objects=[dict(color=c) for c in COLORS_LIST[:4]], edits={})
    for key, value in options.items():
        scale = float(key.split("/")[-1])
        torch.testing.assert_close(value.norm(dim=0), original.norm(dim=0)*scale)
        logits = torch.zeros((2, 6))
        logits[:, 0] = 1
        logits[0, 1] = 2 if key == "original/0/3" else 0
        logits[1, 2] = 2 if key == "original/-0.25/1.5" else 0
        row["edits"][key] = dict(logits=logits.tolist())
    fitted, selection, _ = choose([row], options)
    torch.testing.assert_close(fitted["frozen"], 2*original)
    assert selection["mixed"] == ["original/0/3", "original/-0.25/1.5"]
    assert selection["original"][1].split("/")[1] == "0"


def test_scene_overlap_matches_report():
    from PIL import ImageColor
    from experiments.visual_binding.spectral.query_axis_audit import SEED, receiver_scene, scene

    def signature(slots, objects, background):
        return tuple(slots), tuple((o["shape"], o["color"]) for o in objects), ImageColor.getrgb(background)

    seen = {}
    for i in range(24):
        slots, objects, bg = scene(i, 0)
        for r in range(4):
            seen[signature(slots, objects[r:]+objects[:r], bg)] = ("train", i, r)
    overlaps = []
    for split, n in ((1, 16), (2, 48), (4, 48)):
        for i in range(n):
            key = signature(*receiver_scene(i, SEED+split))
            if key in seen:
                overlaps.append((split, i, seen[key]))
            seen[key] = (split, i)
    assert overlaps == [(4, 40, ("train", 8, 2))]
