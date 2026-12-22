"""Analyze cached causal edits. Bootstrap units are whole receiver scenes."""

import json
import zipfile
from pathlib import Path

import numpy as np

OUT = Path("experiments/visual_binding/results/direct-spectrum")
BOOT = np.random.default_rng(20261228).integers(48, size=(5000, 48))


def paired(a):
    diff = a.mean(-1)
    return np.r_[diff.mean(), np.percentile(diff[BOOT].mean(1), [2.5, 97.5])]


def checks(rows):
    m = np.array([np.asarray(r["native"]).reshape(-1, 6)[0] for r in rows])
    b = np.array([r["base"] for r in rows])
    return dict(
        n=len(b),
        changed=(m.argmax(-1) != b.argmax(-1)).sum(),
        max_error=abs(m - b).max(),
        mean_error=abs(m - b).mean(),
    )


def composition(data, meta):
    rows = data["rows"]
    out = {k: v for k, v in data.items() if k != "rows"}
    out["audit"] = checks(list(rows.values()))
    for layout in [
        "test",
        "position",
        "reference",
        "translated",
        "rescaled",
        "irregular",
        "combined",
        "competing_diagonals",
    ]:
        keys = [
            f"test-{i}-0" if layout == "position" else f"{layout}-{i}-0"
            for i in range(24)
        ]
        subset = [rows[k + ("/position" if layout == "position" else "")] for k in keys]
        labels = np.array([meta[k]["labels"] for k in keys])
        native = np.array([v["native"] for v in subset]).argmax(-1) == labels
        base = np.array([v["base"] for v in subset]).argmax(-1) == labels[:, 0]
        report = dict(native=native.sum(0), baseline=base.sum())
        for n in subset[0]["scores"]:
            s = np.array([v["scores"][n] for v in subset])
            pred = s.argmax(-1)
            ok = pred == labels[:, 1:]
            margin = np.take_along_axis(s, labels[:, 1:, None], axis=-1).squeeze(
                -1
            ) - np.where(np.arange(6) == labels[:, 1:, None], -np.inf, s).max(-1)
            report[n] = dict(
                hits=ok.sum(0),
                all_three=ok.all(1).sum(),
                margin=margin.mean(0),
                strict=(margin > 0).sum(0),
                center=(pred == labels[:, :1]).sum(0),
                correct_base=(ok & base[:, None]).sum(0),
            )
        if layout == "competing_diagonals":
            mirror = np.stack(
                [
                    np.array([v["scores"][n][-1] for v in subset]).argmax(-1)
                    == labels[:, j]
                    for n, j in [("flip_x", 1), ("flip_y", 2), ("axis", 3)]
                ],
                1,
            )
            report["mirror"] = dict(hits=mirror.sum(0), all_three=mirror.all(1).sum())
        print(
            layout,
            "base",
            base.sum(),
            "native",
            report["native"],
            "axis",
            report["axis"]["hits"],
            report["axis"]["all_three"],
            "full_q",
            report["full_q"]["hits"],
            "random",
            report["random"]["hits"],
            "rank1",
            report["rank_one"]["hits"],
            report.get("mirror", ""),
        )
        out[layout] = report
    return out


def summary(data, meta):
    z = data["spectrum"]
    out = {
        k: data[k]
        for k in [
            "model",
            "tokens",
            "device",
            "setup",
            "elapsed",
            "peak",
            "audit",
            "choices",
        ]
    }
    print(data["model"], "choices", data["choices"])
    if "composition" in data:
        out["composition"] = composition(data["composition"], meta)
    out["baseline_audit"] = checks(z["rows"] + data["calibration"]["rows"])
    print(out["baseline_audit"])
    changes = {}
    for panel, kind, slots in [
        ("x", "axis", [0, 1]),
        ("y", "axis", [2, 3]),
        ("corners", "corners", range(4)),
        ("angle", "angle", range(3)),
    ]:
        rows = [r for r in z["rows"] if r["key"].startswith(kind + "-")]
        assert len(rows) == 48
        labels = np.array([r["labels"] for r in rows])[:, slots]
        ct = np.array([meta[r["key"]]["labels"][0] for r in rows])
        base = np.array([r["base"] for r in rows]).argmax(-1)
        logits = np.array([r["logits"] for r in rows])[:, :, :, slots, :]
        assert np.isfinite(logits).all()
        out[panel] = dict(
            n=labels.size,
            baseline=(base == ct).sum(),
            baseline_target=(base[:, None] == labels).sum(),
        )
        for i, tag in enumerate(data["choices"]):
            assert all(r["stats"][i]["command"] == tag for r in rows)
            stats = {
                n: np.array([r["stats"][i][n] for r in rows])[:, :, slots]
                for n in ["cos", "strength", "qnorm"]
            }
            np.testing.assert_allclose(stats["cos"][:, 0], 1, atol=1e-5)
            np.testing.assert_allclose(
                stats["qnorm"][:, 0], data["choices"][tag][1], rtol=1e-4
            )
            item = {}
            for order in ["smooth", "gain"]:
                jj = [
                    z["variants"].index(f"{order}/{k}") for k in (4, 8, 16, 32, 64)
                ] + [0]
                res = {n: x[:, jj].mean((0, 2)) for n, x in stats.items()}
                res["raw_norm"] = res.pop("qnorm")
                res["strength_matched_q"] = (
                    stats["qnorm"][:, jj]
                    * stats["strength"][:, [0]]
                    / stats["strength"][:, jj]
                ).mean((0, 2))
                res["q_matched_strength"] = (
                    stats["strength"][:, jj]
                    * stats["qnorm"][:, [0]]
                    / stats["qnorm"][:, jj]
                ).mean((0, 2))
                for j, mode in enumerate(z["matching"]):
                    index = [v + 10 * j if v else 0 for v in jj]
                    y = logits[:, i, index]
                    pred = y.argmax(-1)
                    win = (pred == labels[:, None]).astype(int)
                    margin = np.take_along_axis(
                        y, labels[:, None, :, None], -1
                    ).squeeze(-1) - np.where(
                        np.arange(6) == labels[:, None, :, None], -np.inf, y
                    ).max(-1)
                    changes[panel, tag, order, mode] = win[:, 2] - win[:, 1]
                    res[mode] = dict(
                        hits=win.sum((0, 2)),
                        strict=(margin > 0).sum((0, 2)),
                        margin=margin.mean((0, 2)),
                        all_targets=win.all(-1).sum(0),
                        correct_base=win[base == ct].sum((0, 2)),
                        delta_16_8=paired(win[:, 2] - win[:, 1]),
                        center=(pred == ct[:, None, None]).sum((0, 2)),
                    )
                item[order] = res
            out[panel][tag] = item
            if (panel in ["x", "y"] and tag.endswith("linear")) or (
                panel in ["corners", "angle"] and tag.endswith("curved")
            ):
                print(
                    panel,
                    tag,
                    "smooth",
                    item["smooth"]["projected"]["hits"],
                    "gain",
                    item["gain"]["projected"]["hits"],
                    "qnorm",
                    item["smooth"]["qnorm"]["hits"],
                    "field",
                    item["smooth"]["field"]["hits"],
                )
    out["paired_horizontal_minus_vertical"] = {
        f"{tag}/{order}/{mode}": paired(a - changes["y", tag, order, mode])
        for (panel, tag, order, mode), a in changes.items()
        if panel == "x"
    }
    return out


def main():
    meta = json.loads(zipfile.ZipFile("tmp/direct/images.zip").read("meta.json"))[
        "rows"
    ]
    for n in ["llava", "qwen"]:
        if (OUT / (n + ".json")).exists():
            d = summary(json.loads((OUT / (n + ".json")).read_text()), meta)
            (OUT / (n + "-summary.json")).write_text(
                json.dumps(d, indent=2, default=lambda x: x.tolist(), allow_nan=False)
                + "\n"
            )


if __name__ == "__main__":
    main()
