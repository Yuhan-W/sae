"""Closed-family identification from natural, centered scores without weight access."""

import json
import torch
from .benchmark import OUT, positions, centered, SEEDS
from .model import P, DT, N, MIX, Binding, scenes, FREQ, DROP


def predict(model):
    # Fit only on axial referents in one scene bank. Test off both axes in fresh banks.
    data = []
    for i, seed in enumerate(SEEDS):
        p = positions(seed)
        x, _, k = scenes(p, seed + 100)
        target = P[p]
        keep = (target == 0).any(-1)
        keep = keep if i == 0 else ~keep
        delta = target[:, :, None] - P[k][:, None]
        b = torch.stack(
            [
                -delta.square().sum(-1),
                (delta[..., None] * FREQ).cos().sum((-1, -2)) / DROP,
                (delta == 0).all(-1).double(),
            ],
            -1,
        )
        # Ignore finite leakage in the shape lookup. Only positions enter the predictors.
        b = (b - b.mean(2, keepdim=True))[keep].reshape(-1, 3)
        y = centered(model(x)[2]["score"])[keep].flatten()
        data.append((b, y))
    a, y = data[0]
    test = torch.cat([b for b, _ in data[1:]])
    ref = torch.cat([z for _, z in data[1:]])

    def fit(cols):
        coef = torch.linalg.lstsq(a[:, cols], y).solution
        pred = test[:, cols] @ coef
        return dict(
            relative_error=float((pred - ref).norm() / ref.norm()),
            coefficients=coef.tolist(),
            top1=int(
                (pred.reshape(-1, N).argmax(1) == ref.reshape(-1, N).argmax(1)).sum()
            ),
        )

    return dict(
        train=len(y) // N,
        test=len(ref) // N,
        coordinate=fit([0]),
        fourier=fit([1]),
        id=fit([2]),
        joint=fit([0, 1, 2]),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    results = {k: predict(Binding(k)) for k in MIX}
    (OUT / "identify.json").write_text(json.dumps(results, indent=2))
    print(json.dumps(results, indent=1))
