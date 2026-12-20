"""CPU-only local attention geometry for the competition audit."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from experiments.visual_binding.steering.competition_audit import DEV, ROOT, SEED, TOTAL, cross_scores, pairs

RESULTS = Path(__file__).parents[1] / "results"
OUT = RESULTS / "2026-12-14-query-fisher"
NAMES = (
    "diag_row",
    "diag_col",
    "triangle",
    "square",
    "far_mid",
    "mid_near",
    "swap_far_mid",
    "swap_mid_near",
    "angle",
)


def components(a, u):
    """Visual probabilities from full attention and visual score increments, text fixed."""
    m = a.sum(-1)
    assert np.all((m > 0) & (m < 1))
    p = a / m[..., None]
    mu = (p * u).sum(-1)
    mass = m * (1 - m) * mu**2
    profile = m * (p * (u - mu[..., None]) ** 2).sum(-1)
    np.testing.assert_allclose(mass + profile, (a * u**2).sum(-1) - (m * mu) ** 2, atol=1e-12)
    peak = u.max(-1)
    log_v = peak + np.log((p * np.exp(u - peak[..., None])).sum(-1))
    log_z = np.logaddexp(np.log1p(-m), np.log(m) + log_v)
    return np.stack([mass, profile, log_z - m * log_v, m * (log_v - mu)], -1)


def collect(hashes):
    rows, near = [], []
    for i in range(DEV, TOTAL):
        path = ROOT / f"group-{i}.npz"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == hashes[path.name]
        with np.load(path) as z:
            meta = json.loads(str(z["meta"]))
            near.append(meta["near"])
            r = np.array(pairs(meta) + [(1, 2)])
            s = cross_scores(z).numpy()
            u = s[r[:, ::-1], r].astype(float) - s[r, r]
            rows.append(components(z["weights"][r].astype(float), u))
    return np.stack(rows), np.array(near)


def share(x):
    return x[..., 0] / x.sum(-1)


def summarize(x, draws, near):
    # group, pair, receiver, component
    result = {}
    for name, t in zip(("fisher", "kl"), np.split(x, 2, axis=-1)):
        mean = t.mean((0, 2))
        stats = {
            k: dict(mass=float(a), profile=float(b), share=float(a / (a + b)))
            for k, (a, b) in zip(NAMES, mean)
        }
        for label, radial, angle in [
            ("both", t[:, 2].mean(1), t[:, 8].mean(1)),
            ("shared_receiver", t[:, 2, 1], t[np.arange(len(t)), 8, near - 1]),
        ]:

            def gap(indices):
                return share(radial[indices].mean(-2)) - share(angle[indices].mean(-2))

            stats[label] = dict(
                radial=float(share(radial.mean(0))),
                angular=float(share(angle.mean(0))),
                difference=float(gap(np.arange(len(t)))),
                ci95=np.quantile(gap(draws), [0.025, 0.975]).tolist(),
                positive_groups=int((share(radial) > share(angle)).sum()),
            )
        result[name] = stats
    return result


def main():
    torch.set_num_threads(3)
    prior = json.loads((RESULTS / "2026-12-14-competition-audit/metrics.json").read_text())
    values, near = collect(prior["hashes"])
    chosen = np.array(prior["heads"]["selection"]["chosen"], bool)
    draws = np.random.default_rng(SEED).integers(0, len(values), (10000, len(values)))
    report = dict(
        seed=SEED,
        groups=list(range(DEV, TOTAL)),
        selected_heads=np.argwhere(chosen).tolist(),
        components=["fisher_mass", "fisher_profile", "kl_mass", "kl_profile"],
        pairs=NAMES,
    )
    exclude_last = np.ones_like(chosen)
    exclude_last[-1] = False
    report["head_means"] = values[:, [2, 8]].mean((0, 2)).tolist()
    for label, mask in [
        ("all", np.ones_like(chosen)),
        ("selected", chosen),
        ("remaining", ~chosen),
        ("without_last", exclude_last),
    ]:

        x = values[:, :, :, mask].mean(3)
        report[label] = summarize(x, draws, near)
        report[label]["group_means"] = x.mean(2).tolist()
        print(label, *(report[label][k][s] for k in ("fisher", "kl") for s in ("both", "shared_receiver")))
    report["layer_means"] = values.mean((0, 2, 4)).tolist()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(report, allow_nan=False) + "\n")
    cache = ROOT.parent / "query-fisher"
    cache.mkdir(exist_ok=True)
    np.savez_compressed(cache / "components.npz", values=values, near=near)


if __name__ == "__main__":
    main()
