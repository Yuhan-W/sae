"""Paired receiver interactions for the competition mechanism audit."""

import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.visual_binding.steering.competition_audit import (
    COLORS_LIST,
    DEV,
    EDITS,
    OV,
    REGIONS,
    ROOT,
    SEED,
    TOTAL,
    cross_scores,
    pairs,
    scenes,
)

DEST = Path(__file__).parents[1] / "results/2026-12-14-competition-audit"
N = TOTAL - DEV
BOOT = np.random.default_rng(SEED).integers(N, size=(10000, N))
OUTCOMES = ("target_fixed", "fixed_moving", "target_moving", "target_absent", "absent_moving")
ARMS = dict(diagonal=[0, 1], same_ray=[2, 3], triangle=[2], square=[3], far_mid=[4, 6], mid_near=[5, 7])


def paired(x):
    assert x.shape == (N,) and np.isfinite(x).all()
    return [float(x.mean()), *np.quantile(x[BOOT].mean(1), [0.025, 0.975]).tolist()]


def margins(scores):
    t, f, m = np.moveaxis(scores[..., :3], -1, 0)
    a = scores[..., 3:].mean(-1)
    return np.stack((t - f, f - m, t - m, t - a, a - m), -1)


def report(d):
    return {name: paired(d[:, j]) for j, name in enumerate(OUTCOMES)}


def interact(d):
    # Last two axes are receiver (far,near) and margin.
    return d[..., 1, :] - d[..., 0, :]


def endpoint(logits):
    diff = margins(logits[:, :, :, 2]) - margins(logits[:, :, :, 1])
    result = {}
    for label, ids in ARMS.items():
        d = diff[:, ids].mean(1)
        result[label] = dict(
            far=report(d[:, 0]),
            near=report(d[:, 1]),
            interaction=report(interact(d)),
            by_group=interact(d).tolist(),
        )
    result["identity_difference"] = report(interact(diff[:, 2] - diff[:, 3]))
    return result


def paths(scores):
    values = margins(scores)

    def at(name):
        return values[:, :, :, EDITS.index(name)]

    def summarize(z):
        d = z.mean(1)
        return dict(
            far=report(d[:, 0]),
            near=report(d[:, 1]),
            interaction=report(interact(d)),
            triangle=report(interact(z[:, 0])),
            square=report(interact(z[:, 1])),
        )

    result = dict(full=summarize(at("near") - at("far")))
    for op in ("only", "remove"):
        result[op] = {}
        deltas = {}
        for region in REGIONS + OV:
            z = at(op + "_" + region)
            deltas[region] = z - at("far") if op == "only" else at("near") - z
        deltas["head_control"] = np.mean([deltas[f"random{i}"] for i in range(3)], 0)
        deltas["heads_minus_control"] = deltas["heads"] - deltas["head_control"]
        deltas["moving_minus_empty"] = deltas["moving"] - deltas["empty"]
        for key, d in deltas.items():
            result[op][key] = summarize(d)
    return result


def read_edits():
    endpoints, main, maps, native, labels = [], [], [], [], []
    for i in range(DEV, TOTAL):
        with np.load(ROOT / f"edit-{i}.npz") as z:
            meta = json.loads(str(z["meta"]))
            assert meta["group"] == i
            ids = [COLORS_LIST.index(c) for c in meta["colors"]]
            rows = json.loads(str(z["logits"]))
            assert len(rows) == 16 and all(
                len(r) == (len(EDITS) if 4 <= j < 8 else 3) for j, r in enumerate(rows)
            )
            endpoints.append(np.array([r[:3] for r in rows]).reshape(8, 2, 3, 6)[..., ids])
            main.append(np.array(rows[4:8]).reshape(2, 2, len(EDITS), 6)[..., ids])
            native.append(z["native"][:, ids])
            maps.append(z["attention"].reshape(8, 2, 3, 12, 28, 256)[2:4])
            labels.append(meta)
    return np.stack(endpoints), np.stack(main), np.stack(maps), np.stack(native), labels


def audit_maps(maps, labels):
    import torch

    torch.set_num_threads(3)
    mask_mass, log_ratio, per_head, score_effect, check = [], [], [], [], []
    for i, (w, meta) in enumerate(zip(maps, labels), DEV):
        with np.load(ROOT / f"group-{i}.npz") as z:
            assert meta == json.loads(str(z["meta"]))
            indices = np.array(pairs(meta)[2:4])
            mask = z["masks"][indices]
            weights = np.einsum("prqlhk,prck->prqlhc", w, mask)
            mask_mass.append(weights.mean((3, 4)))
            log_ratio.append(np.log(np.maximum(weights, 1e-30)).mean((3, 4)))
            effect = weights[:, :, 2] - weights[:, :, 1]
            per_head.append((effect[:, 1] - effect[:, 0]).mean(0))
            scores = cross_scores(z).numpy()
            deltas = np.stack([scores[n, [f, n]] - scores[f, [f, n]] for f, n in indices])
            raw = np.einsum("prlhk,prck->prlhc", deltas, mask / mask.sum(-1, keepdims=True))
            score_effect.append((raw[:, 1] - raw[:, 0]).mean(0))
            check.append(float(np.max(abs(z["weights"][indices] - w[:, :, 0]))))
    result = dict(
        native_attention_discrepancy=max(check),
        head_mass_interaction=np.mean(per_head, 0).tolist(),
        head_score_interaction=np.mean(score_effect, 0).tolist(),
    )
    for key, arr in (("mass", mask_mass), ("mean_log_mass", log_ratio)):
        a = np.stack(arr).mean(1)
        d = a[:, :, 2] - a[:, :, 1]
        result[key] = {
            k: [paired(x[:, j]) for j in range(3)]
            for k, x in (("near", d[:, 1]), ("far", d[:, 0]), ("interaction", interact(d)))
        }
        result[key]["log_odds_or_mass_gap"] = [
            paired(interact(d)[:, u] - interact(d)[:, v]) for u, v in ((0, 1), (1, 2), (0, 2))
        ]
    return result


def verify(endpoint_logits, native, labels):
    from experiments.visual_binding.spectral.query_function import competition

    # Check exact image overlaps with the prior discovery run and across splits.
    old = set()
    for i in range(24):
        for key in ("far", "column", "row"):
            old.add(hashlib.sha256(competition(i, key)[0].tobytes()).hexdigest())
    seen = set()
    for i in range(TOTAL):
        imgs, masks, meta = scenes(i)
        for image in imgs:
            digest = hashlib.sha256(image.tobytes()).hexdigest()
            assert digest not in seen and digest not in old
            seen.add(digest)
        if i >= DEV:
            assert json.loads(json.dumps(meta)) == {k: labels[i - DEV][k] for k in meta}
    own = np.stack([native[i, np.asarray(pairs(m))] for i, m in enumerate(labels)])
    self_log = endpoint_logits[:, :, :, 0]
    assert np.isfinite(endpoint_logits).all()
    return dict(
        unique_images=len(seen),
        native_hits=int((native.argmax(-1) == 0).sum()),
        max_self_vs_cached_logit=float(abs(own - self_log).max()),
        max_own_q_vs_self_logit=float(
            abs(self_log - np.stack((endpoint_logits[:, :, 0, 1], endpoint_logits[:, :, 1, 2]), axis=2)).max()
        ),
        hits=(endpoint_logits.argmax(-1) == 0).sum(0).tolist(),
    )


def mass_results():
    rows = []
    for i in range(DEV, TOTAL):
        data = json.loads((ROOT / f"mass-{i}.json").read_text())
        ids = [COLORS_LIST.index(c) for c in data["meta"]["colors"]]
        rows.append(np.array(data["rows"]).reshape(5, 2, 8, 6)[..., ids])
    rows = np.stack(rows)
    result = dict(
        env=data["env"],
        max_own_q_vs_self=float(
            abs(rows[:, :, :, 0] - np.stack((rows[:, :, 0, 1], rows[:, :, 1, 2]), axis=2)).max()
        ),
    )
    for label, ids in (
        ("diagonal", [0, 1]),
        ("same_ray", [2, 3]),
        ("triangle", [2]),
        ("square", [3]),
        ("angle", [4]),
    ):
        full = margins(rows[:, ids]).mean(1)
        far, near, mass, profile = [full[:, :, j] for j in range(1, 5)]
        delta = near - far
        out = {}
        for k, v in dict(
            full=delta,
            mass_only=mass - far,
            profile_only=profile - far,
            mass_mean=((mass - far) + (near - profile)) / 2,
            profile_mean=((profile - far) + (near - mass)) / 2,
            nonadditive=near - profile - mass + far,
        ).items():
            out[k] = dict(near=report(v[:, 1]), far=report(v[:, 0]), interaction=report(interact(v)))
        result[label] = out
    return result


def export():
    e, s, w, native, labels = read_edits()
    check = verify(e, native, labels)
    results = dict(
        checks=check,
        endpoint=endpoint(e),
        paths=paths(s),
        maps=audit_maps(w, labels),
        mass=mass_results(),
        manifest=json.loads((ROOT / "manifest.json").read_text()),
        heads=json.loads((ROOT / "heads.json").read_text()),
        hashes={
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in [*ROOT.glob("*.npz"), *ROOT.glob("mass-*.json")]
        },
    )
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    return results


def draw(result):
    import matplotlib.pyplot as plt

    fig, axs = plt.subplots(1, 5, figsize=(11, 2.6), layout="constrained")
    images, _, meta = scenes(DEV + 1)
    for ax, r, name in zip(
        axs,
        [0, 3, 4, meta["near"], 7],
        ["Diagonal far", "Far · 168 px", "Middle · 126 px", "Near · 84 px", "Near · swapped"],
    ):
        ax.imshow(images[r])
        ax.set_title(name, fontsize=10)
        ax.set_axis_off()
    fig.savefig(DEST / "layouts.png", dpi=155)
    plt.close(fig)

    fig, panels = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True, layout="constrained")
    labels = [
        "Target",
        "Fixed reference",
        "Moving distractor",
        "Background",
        "Empty patches",
        "Selected heads",
        "Random heads",
        "Selected × moving",
    ]
    codes = ["target", "fixed", "moving", "background", "empty", "heads", "head_control", "heads_moving"]
    for ax, metric, title in zip(
        panels, OUTCOMES, ["Target over fixed reference", "Fixed over moving distractor"]
    ):
        ax.axvline(0, lw=0.8, color="#70808e")
        ax.axvline(
            result["paths"]["full"]["interaction"][metric][0],
            ls="--",
            lw=1.25,
            color="#637687",
            label="Full effect",
        )
        for method, label, offset, color in [
            ("only", "Only", -0.13, "#136174"),
            ("remove", "Loss on removal", 0.13, "#b74720"),
        ]:
            v, lo, hi = np.array([result["paths"][method][c]["interaction"][metric] for c in codes]).T
            ax.errorbar(
                v,
                np.arange(len(codes)) + offset,
                xerr=np.stack([v - lo, hi - v]),
                fmt="o",
                capsize=2.5,
                color=color,
                label=label,
                ms=4.5,
            )
        ax.set_yticks(range(len(codes)), labels)
        ax.set_ylim(len(codes) + 0.65, -0.6)
        ax.set_title(title, loc="left", weight="bold")
        ax.spines[["left", "top", "right"]].set_visible(False)
        ax.tick_params(length=0, pad=5)
        ax.set_xlabel("Query × receiver interaction (logits)")
        ax.legend(loc="lower center", ncol=3, frameon=False, fontsize=8.5)
    fig.savefig(DEST / "paths.png", dpi=160)
    plt.close(fig)

    fig, panels = plt.subplots(1, 2, figsize=(10.7, 3.9), layout="constrained")
    for ax, metric, title in zip(
        panels,
        ("target_moving", "fixed_moving"),
        ("Target over moving distractor", "Fixed over moving distractor"),
    ):
        for i, (key, label, color) in enumerate(
            (("mass_mean", "Image mass", "#165b74"), ("profile_mean", "Within-image profile", "#bb532b"))
        ):
            v, lo, hi = np.array(
                [
                    result["mass"][layout][key]["interaction"][metric]
                    for layout in ("same_ray", "diagonal", "angle")
                ]
            ).T
            ax.bar(np.arange(3) + (i - 0.5) * 0.36, v, width=0.33, color=color, label=label)
            ax.errorbar(
                np.arange(3) + (i - 0.5) * 0.36,
                v,
                yerr=np.stack([v - lo, hi - v]),
                fmt="none",
                capsize=3,
                color="#263843",
            )
        ax.set_xticks(range(3), ["Same ray", "Original layout", "Same radius"])
        ax.axhline(0, color="#6d7c8a", lw=0.8)
        ax.set_title(title, loc="left", weight="bold")
        ax.set_ylabel("Interaction (logits)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, loc="upper left")
    fig.savefig(DEST / "mass.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    draw(export())
