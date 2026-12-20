"""Compare fitted directions on paired scenes and archived fixed-identity changes."""
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path("output/binding_circuit/query-axis-audit")
DEST = Path(__file__).parents[1]/"results/2026-12-14-query-axis-audit"


def geometry(selection):
    # Reuse the Dec 6 fixed-prompt motion archive for a descriptive geometry check.
    deltas = []
    for layout in ("perimeter", "irregular"):
        for i in range(16):
            with np.load(ROOT.parent/"native-query-translation"/f"{layout}-{i:02d}.npz") as raw:
                q = raw["q"][:, 0].reshape(3, 3, -1)
            deltas.append([np.diff(q, axis=j).reshape(6, -1) for j in (1, 0)])
    delta = np.stack(deltas).transpose(1, 0, 2, 3).reshape(2, -1, q.shape[-1]).astype(float)
    with np.load(ROOT/"axes.npz") as archive:
        axes = {k: archive[k].astype(float) for k in archive}
    result = {}
    for name, keys in selection.items():
        vectors = []
        for j, key in enumerate(keys):
            base, mix, scale = key.split("/")
            v = axes[base][:, j]+float(mix)*axes[base][:, 1-j]
            vectors.append(v/np.linalg.norm(v))
        b = np.stack(vectors, 1)
        u = np.linalg.qr(b)[0]
        coord = delta @ np.linalg.pinv(b).T
        parallel = np.stack([coord[j, :, j] for j in range(2)])
        across = np.stack([coord[j, :, 1-j] for j in range(2)])
        result[name] = dict(cosine=float(b[:, 0] @ b[:, 1]),
                            energy=float(np.sum((delta@u)**2)/np.sum(delta**2)),
                            positive=int((parallel > 0).sum()),
                            leakage=float(np.linalg.norm(across)/np.linalg.norm(parallel)))
    return result


def summarize(rows, candidates, seed, reference="frozen"):
    assert len(rows) in (47, 48)
    ids = np.array([r["scene"] for r in rows])
    colors = np.array([[candidates.index(o["color"]) for o in r["objects"]] for r in rows])
    truth = colors[:, 1:]
    baseline = np.array([r["baseline"] for r in rows])
    natural = np.array([r["natural"] for r in rows])
    groups = np.random.default_rng(seed).integers(len(rows), size=(10000, len(rows)))

    def paired(diff):
        return [float(diff.mean()), *np.quantile(diff[groups].mean(1), [.025, .975]).tolist()]

    def raw(key, field):
        x = np.array([r["edits"][key][field] for r in rows])
        assert np.isfinite(x).all()
        return x

    def read(key):
        logits = raw(key, "logits")
        ans = logits.argmax(-1)
        hits = ans == truth
        margin = (np.take_along_axis(logits[:, :2], truth[:, :2, None], -1) -
                  np.take_along_axis(logits[:, :2], truth[:, 2:, None], -1))[..., 0]
        return logits, ans, hits, margin

    ref = read(reference)
    methods = {}
    frozen_norm = raw(reference, "realized_norm")
    max_relative_norm_error = 0.
    for key in rows[0]["edits"]:
        if key.startswith("equal_"):
            norms = raw(key.replace("equal_", "original_"), "realized_norm")
            error = np.max(np.abs(raw(key, "realized_norm")/norms-1))
            max_relative_norm_error = max(max_relative_norm_error, float(error))
        if key.startswith("matched_") or key in ("random", "rank_one"):
            error = np.max(np.abs(raw(key, "realized_norm")/frozen_norm-1))
            max_relative_norm_error = max(max_relative_norm_error, float(error))
    for key in rows[0]["edits"]:
        logits, ans, hits, margin = read(key)
        joint = hits.all(1)
        corner = ans[:, :2] == truth[:, 2:]
        center = ans[:, :2] == colors[:, :1]
        att = raw(key, "attention").mean(2)
        methods[key] = dict(hits=hits.sum(0).tolist(), all_three=int(joint.sum()),
            corner=int(corner.sum()), center=int(center.sum()),
            other=int((~(corner | center | hits[:, :2])).sum()),
            ties=int(((logits == logits.max(-1, keepdims=True)).sum(-1)>1).sum()),
            target_corner_margin=margin.mean(0).tolist(),
            target_corner_attention_gap=(np.diagonal(att[:, :2, 1:3], axis1=1, axis2=2)-att[:, :2, 3]).mean(0).tolist(),
            mean_realized_norm=raw(key, "realized_norm").mean(0).tolist(),
            joint_change=paired(joint.astype(float)-ref[2].all(1)),
            cardinal_change=paired((hits[:, :2].astype(float)-ref[2][:, :2]).mean(1)),
            margin_change=paired((margin-ref[3]).mean(1)),
            gains=ids[joint & ~ref[2].all(1)].tolist(),
            losses=ids[~joint & ref[2].all(1)].tolist())
        print(key, methods[key]["hits"], int(joint.sum()), int(corner.sum()), int(center.sum()),
              np.round(margin.mean(), 2), np.round(methods[key]["joint_change"], 3))
    return dict(methods=methods, max_relative_norm_error=max_relative_norm_error, native_correct=int((natural.argmax(-1)==colors).sum()),
                center_correct=int((baseline.argmax(-1)==colors[:, 0]).sum()))


def plot(result):
    import matplotlib.pyplot as plt

    names = dict(frozen="Frozen OLS", mixed="Mixed basis", paired="Paired", symmetric="Symmetric",
                 motion="Fixed identity", whitened="Whitened", fisher="Fisher")
    fig, panels = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True, layout="constrained")
    for ax, layout, title in zip(panels, ("reference", "shifted"), ("Marked grid", "Shifted, unmarked")):
        stats = result[layout]["methods"]
        for y, name in enumerate(names):
            a = stats[name]["all_three"]
            b = stats["matched_"+name]["all_three"] if name != "frozen" else a
            ax.plot([a, b], [y, y], color="#96a9b4", lw=2, zorder=1)
            ax.scatter(b, y, s=88, facecolors="white", edgecolors="#bd531c", linewidth=1.8, zorder=2)
            ax.scatter(a, y, s=28, color="#135671", zorder=3)
            ax.text(50, y, f"{a} / {b}", va="center", fontsize=9)
        ax.set(xlim=(-1, 58), xticks=range(0, 49, 8), ylim=(6.6, -.6),
               yticks=range(len(names)), yticklabels=list(names.values()), xlabel="Scenes with all three hits (of 48)")
        ax.set_title(title, loc="left", weight="bold")
        ax.grid(axis="x", color="#e0e6ec")
        ax.set_axisbelow(True)
        ax.tick_params(length=0, pad=6)
        ax.spines[["top", "left", "right"]].set_visible(False)
    fig.suptitle("Calibrated edits (blue)  /  matched to the frozen edit norm (orange ring)", fontsize=12)
    fig.savefig(DEST/"all-three.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    data = json.loads(gzip.decompress((ROOT/"results.json.gz").read_bytes()))
    train = json.loads((ROOT/"train.json").read_text())
    assert hashlib.sha256((ROOT/"axes.npz").read_bytes()).hexdigest() == train["axes_sha256"]
    print(data["selection"])
    assert len(data["validation"]) == 16
    assert all(len(e["logits"]) == 2 for r in data["validation"] for e in r["edits"].values())
    for a, b in zip(data["rows"]["reference"], data["rows"]["shifted"], strict=True):
        assert a["scene"] == b["scene"] and a["objects"] == b["objects"]
        assert np.abs(b["slots"]).max() < 1.23
    for rows in data["rows"].values():
        if data["selection"]["original"] == data["selection"]["frozen"]:
            np.testing.assert_array_equal([r["edits"]["original"]["logits"] for r in rows],
                                          [r["edits"]["frozen"]["logits"] for r in rows])
    result = dict(train=train, test={k: v for k, v in data.items() if k not in ("rows", "validation")},
                  sha256=hashlib.sha256((ROOT/"results.json.gz").read_bytes()).hexdigest(),
                  geometry=geometry(data["selection"]))
    for layout, rows in data["rows"].items():
        print(layout)
        result[layout] = summarize(rows, data["candidates"], data["seed"])
    extra = ROOT/"followup.json.gz"
    if extra.exists():
        check = json.loads(gzip.decompress(extra.read_bytes()))
        followup = {"sha256": hashlib.sha256(extra.read_bytes()).hexdigest(), "seconds": check["seconds"],
                    "peak_bytes": check["peak_bytes"], "gpu": check["gpu"]}
        for layout, rows in check["rows"].items():
            print("Follow-up", layout)
            assert len(rows) == 48
            followup[layout+"_all48"] = summarize(rows, check["candidates"], check["seed"]+4, "original_2")
            # Scene 40 duplicates the original training group 8, rotation 2.
            # Drop both paired layouts before interpreting the new comparison.
            clean = [r for r in rows if r["scene"] != 40]
            assert len(clean) == 47
            for scale in ("2", "2.5"):
                stats = summarize(clean, check["candidates"], check["seed"]+4, f"original_{scale}")
                if scale == "2":
                    followup[layout] = stats
                else:
                    followup[layout]["vs_original_2.5"] = {k: stats["methods"][k] for k in ("fisher_2.5", "equal_2.5")}
        result["followup"] = followup
    DEST.mkdir(parents=True, exist_ok=True)
    (DEST/"metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n")
    plot(result)
