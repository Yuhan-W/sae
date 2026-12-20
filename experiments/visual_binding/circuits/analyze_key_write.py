"""Paired scene summaries of key-based writes. Resample scenes, not destinations."""

import gzip
from experiments.visual_binding.circuits.driver_hashes import driver_hashes
import json
from pathlib import Path
import numpy as np
from experiments.visual_binding.circuits.key_write import ROOT, SEED, DEV, COLORS_LIST

OUT = Path(__file__).parents[1] / "results/2026-12-15-key-write"
DRAWS = np.random.default_rng(SEED).integers(0, 24, (10000, 24))


def interval(x):
    means = np.asarray(x).reshape(24, -1).mean(1)
    return [float(means.mean()), *np.quantile(means[DRAWS].mean(1), [0.025, 0.975]).tolist()]


def summarize(rows, confirm):
    answers = np.array([[COLORS_LIST.index(o["color"]) for o in r["objects"]] for r in rows])
    native = np.array([r["native"] for r in rows])
    ans = answers[:, 1:]
    result = dict(
        native_hits=int((native.argmax(2) == answers).sum()),
        max_trace_error=max(r["trace_error"] for r in rows),
    )
    if not confirm:
        result["swap_hits"] = int((np.argmax([r["swapped"] for r in rows], 2) == ans).sum())
    for site in "ABC":
        arr = {name: np.array([r[site]["logits"][name] for r in rows]) for name in rows[0][site]["logits"]}
        assert all(np.isfinite(t).all() for t in arr.values())

        def margin(t):
            return (
                t[np.arange(24)[:, None], np.arange(3), ans]
                - t[np.arange(24)[:, None], np.arange(3), answers[:, :1]]
            )

        base = margin(arr["zero"])
        stats = dict(max_zero_logit_error=float(abs(arr["zero"] - native[:, :1]).max()))
        for name, t in arr.items():
            hit = t.argmax(2) == ans
            stats[name] = dict(
                hits=int(hit.sum()),
                axes=hit.sum(0).tolist(),
                hit_rate=interval(hit),
                center=int((t.argmax(2) == answers[:, :1]).sum()),
                margin=interval(margin(t)),
                gain=interval(margin(t) - base),
                ties=int(((t == t.max(2, keepdims=True)).sum(2) > 1).sum()),
            )
        if confirm:
            cs = {n: np.array([r[site]["cosines"][n] for r in rows]) for n in rows[0][site]["cosines"]}
            stats["cosines"] = {n: interval(c) for n, c in cs.items()}
            stats["cosine_advantage"] = interval(cs["native"] - cs["wrong"])
            stats["energy"] = interval(cs["native"] ** 2)
            stats["wrong_destination_hits"] = int(
                (arr["wrong_fixed"].argmax(2) == np.roll(ans, 1, axis=1)).sum()
            )
            stats["remove_cost"] = interval(margin(arr["remove_random"]) - margin(arr["remove"]))
            stats["specificity"] = interval(margin(arr["contrast_fixed"]) - margin(arr["wrong_fixed"]))
        else:
            stats["alignment"] = {
                k: {m: interval([r[site]["alignment"][k][m] for r in rows]) for m in v}
                for k, v in rows[0][site]["alignment"].items()
            }
            stats["energy"] = interval(
                np.array([r[site]["alignment"]["contrast"]["native"] for r in rows]) ** 2
            )
            if site == "A":
                stats["native_kl"] = interval([r["kl"] for r in rows])
                stats["coordinate_advantage"] = interval(
                    margin(arr["contrast_fixed"]) - margin(arr["coordinate_fixed"])
                )
        result[site] = stats
    return result


def main():
    raw = [
        json.loads((ROOT / (f"group-{i}.json" if i < 28 else f"confirm-{i}.json")).read_text())
        for i in range(52)
    ]
    for i, r in enumerate(raw):
        assert r["row"]["index"] == i and r["seed"] == SEED and r["revision"] == raw[0]["revision"]
        file = "key_write.py" if i < 28 else "key_write_confirm.py"
        assert r["code"] in driver_hashes(file)
        if i >= 28:
            assert r["base"] == raw[0]["code"]
        if i >= DEV:
            assert r["budgets"] == raw[DEV]["budgets"]
    rows = [r["row"] for r in raw]
    report = dict(
        budgets=raw[DEV]["budgets"],
        initial=summarize(rows[DEV:28], False),
        confirm=summarize(rows[28:], True),
    )
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    (OUT / "rows.json.gz").write_bytes(gzip.compress(json.dumps(raw, allow_nan=False).encode(), mtime=0))


if __name__ == "__main__":
    main()
