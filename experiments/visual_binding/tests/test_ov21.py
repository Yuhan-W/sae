import torch
from experiments.visual_binding.circuits.ov21 import decompose, fit, project


def test_realized_ov_partition_and_gate_order():
    rng = torch.Generator().manual_seed(6)
    p = torch.randn(4, 7, 12, generator=rng).softmax(-1)
    v = torch.randn(4, 12, 8, generator=rng)
    terms = decompose(p, v, 9, slice(1, 6))
    torch.testing.assert_close(terms["word"], terms["content"] + terms["gate"])
    torch.testing.assert_close(terms["total"], terms["word"] + terms["image"] + terms["other"])
    torch.testing.assert_close(terms["unit"] * p[1:, :, 9, None], terms["content"])
    fixed = decompose(p, v[:1].expand_as(v), 9, slice(1, 6))
    assert fixed["content"].abs().max() == 0


def test_position_and_activation_spaces():
    rng = torch.Generator().manual_seed(7)
    x = torch.randn(48, 2, generator=rng)
    z = x @ torch.randn(2, 32, generator=rng)
    delta = torch.randn(48, 32, generator=rng)
    b = fit([dict(xy=x, swap=z, delta=delta)])
    torch.testing.assert_close(project(z, b["space"]), z)
    torch.testing.assert_close(x @ b["reg"], z)
    v = torch.linalg.svd(delta, full_matrices=False).Vh[:16]
    torch.testing.assert_close(project(delta, b["svd"]), project(delta, v), atol=5e-5, rtol=2e-5)


def test_operator_right_singular_vectors():
    from types import SimpleNamespace
    from experiments.visual_binding.circuits.ov21 import operator

    # Embed a diagonal rank-128 map in one real-size GQA projection.
    v = torch.zeros(512, 3584)
    v[256:384, :128] = torch.eye(128)
    o = torch.zeros(3584, 3584)
    spectrum = torch.arange(128, 0, -1).float()
    for h in range(14, 21):
        o[:128, 128 * h : 128 * (h + 1)] = torch.diag(spectrum)
    node = SimpleNamespace
    block = node(self_attn=node(v_proj=node(weight=v), o_proj=node(weight=o)))
    exp = node(backend=node(model=node(model=node(language_model=node(layers={21: block})))))
    spaces, mass = operator(exp)
    torch.testing.assert_close(spaces[8][:, :8, :].abs(), torch.eye(8).expand(7, -1, -1))
    torch.testing.assert_close(
        torch.tensor(mass)[:, 2], (spectrum[:8].square().sum() / spectrum.square().sum()).expand(7)
    )
