"""Validate splits, selected commands, paired effects and the layout of saved results."""

import hashlib
import json
import zipfile

import numpy as np

from .direct_analysis import OUT, paired


def verify(name, meta):
    data = json.loads((OUT / (name + ".json")).read_text())
    assert data["model"] == meta["models"][name] and "L40S" in data["device"]
    rows = meta["rows"]
    cal = data["calibration"]
    keys = cal["keys"]
    logits = np.stack([row["scores"] for row in cal["rows"]])
    labels = np.array([rows[f"cal-{i}"]["labels"][1:] for i in range(24)])
    win = logits.argmax(-1) == labels[:, None]
    mask = np.arange(6) == labels[:, None, :, None]
    margins = (logits * mask).sum(-1) - np.where(mask, -np.inf, logits).max(-1)
    stats = np.stack([win.sum((0, 2)), margins.sum((0, 2))], 1)
    np.testing.assert_allclose(stats, cal["metrics"])
    for key, (beta, norm) in data["choices"].items():
        source, family = key.split("/")
        candidates = [
            i
            for i, k in enumerate(keys)
            if k[0] == source and (k[1] == 0) == (family == "linear")
        ]
        assert keys[max(candidates, key=lambda j: tuple(stats[j]))] == [
            source,
            beta,
            norm,
        ]
    test = data["spectrum"]["rows"]
    assert len({r["key"] for r in test}) == len(test) == 144
    assert {rows[r["key"]]["i"] for r in test} == set(range(1824, 1872))
    assert {rows[f"cal-{i}"]["i"] for i in range(24)} == set(range(1800, 1824))
    for r in test:
        assert r["labels"] == rows[r["key"]]["labels"][1:]
        assert [a["command"] for a in r["stats"]] == list(data["choices"])
    for j in range(24):
        assert all(len(rows[f"train-{j}-{rot}"]["prompts"]) == 3 for rot in range(4))
    assert all(len(rows[f"valid-{j}-0"]["prompts"]) == 3 for j in range(8))
    ids = [r for r in test if r["key"].startswith("axis-")]
    target = np.array([r["labels"] for r in ids])
    base = np.array([rows[r["key"]]["labels"][0] for r in ids])
    good = np.array([np.argmax(r["native"]) for r in ids]) == base
    matched = np.array([np.argmax(r["base"]) for r in ids]) == base
    assert all(
        rows[r["key"]]["pos"][1:] == [[-149, 0], [149, 0], [0, -149], [0, 149]]
        for r in ids
    )
    out = dict(
        native_center_hits=good.sum(),
        replay_center_hits=matched.sum(),
        both=(matched & good).sum(),
    )
    effects = {}
    for j, tag in enumerate(data["choices"]):
        if not tag.endswith("linear"):
            continue
        for mode, offset in [("projected", 0), ("qnorm", 10), ("field", 20)]:
            s = np.stack(
                [np.asarray(r["logits"][j])[offset + 2 : offset + 4] for r in ids]
            )
            hit = (s.argmax(-1) == target[:, None]).astype(int)
            delta = hit[:, 1] - hit[:, 0]
            contrast = delta[:, :2] - delta[:, 2:]
            effects[f"{tag}/{mode}"] = contrast
            out[f"{tag}/{mode}"] = dict(
                x=paired(delta[:, :2]),
                y=paired(delta[:, 2:]),
                contrast=paired(contrast),
                x_correct_both=hit[good & matched, :, :2].sum((0, 2)),
                y_correct_both=hit[good & matched, :, 2:].sum((0, 2)),
            )
    return out, effects


def main():
    with zipfile.ZipFile("tmp/direct/images.zip") as z:
        meta = json.loads(z.read("meta.json"))
        hashes = {k: hashlib.sha256(z.read(k)).hexdigest() for k in meta["rows"]}
    assert not set(v for k, v in hashes.items() if k.startswith("cal-")) & set(
        v for k, v in hashes.items() if k.startswith(("axis-", "angle-", "corners-"))
    )
    assert not set(
        v for k, v in hashes.items() if k.startswith(("train-", "valid-"))
    ) & set(
        v
        for k, v in hashes.items()
        if k.startswith(
            (
                "test-",
                "reference-",
                "competing_diagonals-",
                "combined-",
                "rescaled-",
                "translated-",
                "irregular-",
            )
        )
    )
    a, u = verify("llava", meta)
    b, v = verify("qwen", meta)
    results = dict(llava=a, qwen=b, interaction={k: paired(u[k] - v[k]) for k in u})
    print(a, results["interaction"])
    (OUT / "checks.json").write_text(
        json.dumps(results, default=lambda a: a.tolist(), indent=2) + "\n"
    )
    (OUT / "panels.json").write_text(
        json.dumps(dict(**meta, image_sha256=hashes), default=lambda a: a.tolist())
        + "\n"
    )


if __name__ == "__main__":
    main()
