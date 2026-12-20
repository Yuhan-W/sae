"""Predict spatial key contrasts from fixed basis families on archived competition scenes."""

import hashlib
import json

import numpy as np
import torch

from experiments.visual_binding.key_fields.analyze_key_geometry import RESULTS, ROOT, SEED, TOTAL, collect

OUT = RESULTS / "2026-12-14-key-basis"
CACHE = ROOT.parent / "key-geometry/features.npz"
RIDGE = 0.001


def bases(xy):
    """Pixel coordinates relative to image center, positive y down."""
    x, y = (xy.double() / 224).unbind(-1)
    poly, cosine = [], []
    out = {}
    for n in range(1, 7):
        for i in range(n + 1):
            j = n - i
            poly.append(x**i * y**j)
            cosine.append(torch.cos(torch.pi * i * (x + 1) / 2) * torch.cos(torch.pi * j * (y + 1) / 2))
        if n in [1, 2, 3, 4, 6]:
            out[f"P{n}"] = torch.stack(poly, -1)
            out[f"D{n}"] = torch.stack(cosine, -1)
    for n in (1, 2):
        terms = []
        for i in range(n + 1):
            for j in range(-n, n + 1):
                if i == 0 and j <= 0:
                    continue
                phase = torch.pi * (i * x + j * y)
                terms.extend([phase.sin(), phase.cos()])
        out[f"F{n}"] = torch.stack(terms, -1)
    out["P2_F1"] = torch.cat([out["P2"], out["F1"]], -1)
    out["P2_D34"] = torch.cat([out["P2"], out["D4"][..., 5:]], -1)
    out["isotropic"] = torch.stack([x, y, x * x + y * y], -1)
    for n in (2, 4, 6):
        out[f"axis{n}"] = torch.stack([v**i for i in range(1, n + 1) for v in (x, y)], -1)
    return out


def centered(v):
    return v - v.mean(1, keepdim=True)


def blocks(v):
    return torch.cat([centered(t) for t in v.split([5, 3], 1)], 1)


def radial(v, near):
    return torch.stack([v[:, 3], v[:, 4], v[torch.arange(len(v)), near]], 1)


def contrasts(v, mode, near):
    if mode == "shape":
        return centered(radial(v, near)), centered(v[:, 5:])
    if mode == "reverse":
        return centered(v[:, 5:]), centered(radial(v, near))
    if mode == "triangle":
        return (centered(radial(v, near)),) * 2
    if mode == "square":
        return (centered(v[:, 5:]),) * 2
    if mode == "midpoint":
        # No middle scene participates in the training contrasts.
        train = torch.cat([centered(v[:, :4]), centered(v[:, [5, 7]])], 1)
        a, b = radial(v, near), v[:, 5:]
        test = torch.stack([t[:, 1] - (t[:, 0] + t[:, 2]) / 2 for t in [a, b]], 1)
        return train, test
    return (blocks(v),) * 2


def fit(x, y, reg=RIDGE):
    scale = x.square().mean(0).sqrt().clamp_min(1e-10)
    z = x / scale
    if not reg:
        return (torch.linalg.pinv(z) @ y) / scale[:, None]
    return (
        torch.linalg.solve(z.T @ z + reg * len(z) * torch.eye(z.shape[1], dtype=z.dtype), z.T @ y)
        / scale[:, None]
    )


def energy(t):
    return t.reshape(len(t), -1, 48, 128).square().sum((1, 3))


def evaluate(k, features, near, folds, mode, reg=RIDGE):
    a, b = contrasts(k, mode, near)
    den = energy(b)
    errs = {}
    for label, v in features.items():
        x, y = contrasts(v, mode, near)
        err = torch.zeros_like(den)
        for f in folds.unique():
            test = folds == f
            coeff = fit(x[~test].flatten(0, 1), a[~test].flatten(0, 1), 0 if label == "P1" else reg)
            err[test] = energy(b[test] - y[test] @ coeff)
        errs[label] = err
    return den, errs


def grid_eval(k, valid, features, folds):
    # Keep entire coordinate cells out of training, across all train scenes.
    cells = torch.arange(256)
    parity = (cells % 2) + 2 * ((cells // 16) % 2)
    den = torch.zeros(4, 48, dtype=torch.double)
    errs = {key: torch.zeros_like(den) for key in features}
    for f in range(4):
        test = folds == f

        def average(mask):
            w = valid[mask].double()
            count = w.sum(0)
            mean = torch.einsum("gp,gkpd->pkd", w / count.clamp_min(1), k[mask].double())
            return mean.flatten(1), count

        a, na = average(~test)
        b, nb = average(test)
        for part in range(4):
            train = (parity != part) & (na >= 6)
            hold = (parity == part) & (nb >= 2)
            target = b[hold] - a[train].mean(0)
            den[f] += energy(target).sum(0)
            for name, v in features.items():
                mu = v[train].mean(0)
                coeff = fit(v[train] - mu, a[train] - a[train].mean(0), 0 if name == "P1" else RIDGE)
                errs[name][f] += energy(target - (v[hold] - mu) @ coeff).sum(0)
    return den, errs


def summarize(den, errs):
    return {name: (1 - e.sum(0) / den.sum(0)).numpy().tolist() for name, e in errs.items()}


def run():
    torch.set_num_threads(3)
    masks, near, colors, targets = [], [], [], []
    hashes = json.loads((RESULTS / "2026-12-14-competition-audit/metrics.json").read_text())["hashes"]
    for i in range(TOTAL):
        path = ROOT / f"group-{i}.npz"
        assert hashlib.sha256(path.read_bytes()).hexdigest() == hashes[path.name]
        with np.load(path) as z:
            m = json.loads(str(z["meta"]))
            near.append(m["near"])
            colors.append(m["colors"][2])
            targets.append(m["target"])
            masks.append(z["masks"])
    masks = torch.tensor(np.stack(masks))
    valid = masks.sum((1, 2)) == 0
    w = masks[:, :, 2]
    w = w / w.sum(-1, keepdim=True)
    near = torch.tensor(near)
    folds = torch.arange(TOTAL) // 12
    colorfold = torch.tensor(np.unique(colors, return_inverse=True)[1])
    row, col = torch.meshgrid(torch.arange(16), torch.arange(16), indexing="ij")
    grid = bases(torch.stack([col, row], -1).reshape(-1, 2) * 28 - 210)
    pooled = {n: w @ v for n, v in grid.items()}
    results = {}
    raw = {}

    def save(name, pair):
        den, errs = pair
        results[name] = summarize(den, errs)
        raw[name + "_den"] = den.numpy()
        for key, e in errs.items():
            raw[name + "_" + key] = e.numpy()
        print(name, " ".join(f"{key}={np.median(t):.3f}" for key, t in results[name].items()), flush=True)

    with np.load(CACHE) as z:
        xy = torch.tensor(z["xy"])
        assert len(torch.unique(xy[:, :5].reshape(-1, 2), dim=0)) == TOTAL * 5
        features = bases(xy)
        relative = bases(xy - torch.tensor(targets)[:, None])
        rng = torch.Generator().manual_seed(SEED)
        shuffle = torch.cat(
            [torch.rand(TOTAL, n, generator=rng).argsort(1) + start for start, n in [(0, 5), (5, 3)]], 1
        )
        shuffled = {n: v[torch.arange(TOTAL)[:, None], shuffle] for n, v in features.items()}
        for key in ("pre", "post"):
            k = torch.tensor(z[key], dtype=torch.double).flatten(2)
            save(key, evaluate(k, features, near, folds, "all"))
            save("background_" + key, grid_eval(torch.from_numpy(z["grid_" + key]), valid, grid, folds))
        for name, feats, split, mode in [
            ("shape", features, folds, "shape"),
            ("reverse", features, folds, "reverse"),
            ("triangle", features, folds, "triangle"),
            ("square", features, folds, "square"),
            ("midpoint", features, folds, "midpoint"),
            ("color", features, colorfold, "all"),
            ("relative", relative, folds, "all"),
            ("patch", pooled, folds, "all"),
            ("shuffle", shuffled, folds, "all"),
        ]:
            save(name, evaluate(k, feats, near, split, mode))
        for reg in (0.0001, 0.01):
            for mode in ("all", "shape", "midpoint"):
                save(f"{mode}_{reg}", evaluate(k, features, near, folds, mode, reg))
    draws = np.random.default_rng(SEED).multinomial(TOTAL, np.ones(TOTAL) / TOTAL, size=5000).astype(float)
    contrasts_report = {}
    for a, b in [
        ("post_P2", "post_P1"),
        ("post_P4", "post_P2"),
        ("post_P6", "post_P4"),
        ("post_P2_F1", "post_P4"),
        ("post_P4", "post_axis4"),
        ("post_P2", "post_isotropic"),
        ("post_P6", "post_axis6"),
        ("square_P4", "shape_P4"),
        ("triangle_P4", "reverse_P4"),
    ]:

        def metric(name):
            prefix = name.split("_")[0]
            return np.median(1 - (draws @ raw[name]) / (draws @ raw[prefix + "_den"]), axis=1)

        contrasts_report[a + " minus " + b] = np.quantile(metric(a) - metric(b), [0.025, 0.975]).tolist()
    OUT.mkdir(exist_ok=True, parents=True)
    report = dict(
        bootstrap95=contrasts_report,
        seed=SEED,
        ridge=RIDGE,
        widths={n: v.shape[-1] for n, v in grid.items()},
        groups=folds.tolist(),
        colors=colors,
        background_cells=[int((valid[folds == i].sum(0) >= 2).sum()) for i in range(4)],
        results=results,
    )
    (OUT / "metrics.json").write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")
    np.savez_compressed(OUT / "errors.npz", **raw)


if __name__ == "__main__":
    collect()
    run()
