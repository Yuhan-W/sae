import torch

from experiments.visual_binding.key_fields.analyze_key_basis import bases, contrasts, fit


def test_basis_recovery_and_offsets():
    rng = torch.Generator().manual_seed(23)
    xy = torch.randint(-190, 190, (48, 8, 2), generator=rng)
    features = bases(xy)
    assert [features[n].shape[-1] for n in ["P2", "D4", "F1", "F2", "axis6"]] == [5, 14, 8, 24, 12]
    target = features["P2"] @ torch.randn(5, 4, generator=rng, dtype=torch.double)
    target[:, :5] += 5
    target[:, 5:] -= 7
    near = torch.arange(48) % 2 + 1
    a, b = contrasts(target, "shape", near)
    x, y = contrasts(features["P2"], "shape", near)
    coeff = fit(x[:36].flatten(0, 1), a[:36].flatten(0, 1), 0)
    torch.testing.assert_close(y[36:] @ coeff, b[36:])


def test_midpoint_has_no_training_leakage():
    v = torch.tensor(
        [
            [
                [0.0, 0.0],
                [84.0, 0.0],
                [0.0, 84.0],
                [168.0, 0.0],
                [126.0, 0.0],
                [168.0, 0.0],
                [126.0, 0.0],
                [84.0, 0.0],
            ]
        ]
    )
    near = torch.tensor([1])
    train, test = contrasts(v, "midpoint", near)
    assert (test == 0).all()
    v[:, [4, 6]] += 7
    new_train, new_test = contrasts(v, "midpoint", near)
    torch.testing.assert_close(train, new_train)
    assert (new_test == 7).all()
