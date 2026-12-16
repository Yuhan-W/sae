"""Paired summaries of real L21 OV transport, with scene bootstrap intervals."""

import gzip
import hashlib
import json
from pathlib import Path
import numpy as np
from experiments.visual_binding.ov21 import ROOT, SEED, DEV, TOTAL, HEADS, COLORS_LIST

OUT = Path(__file__).parent / "results/2026-12-15-ov21"
WEIGHTS = np.random.default_rng(SEED).multinomial(24, np.ones(24) / 24, size=10000) / 24


def ci(x):
    a = np.asarray(x, dtype=float)
    assert len(a) == 24
    return np.stack([a.mean(0), *np.quantile(WEIGHTS @ a, [0.025, 0.975], axis=0)], axis=-1).tolist()


def summarize(rows):
    def geo(*names):
        result = []
        for r in rows:
            v = r["geo"]
            for n in names:
                v = v[n]
            result.append(v)
        return np.array(result)

    ans = np.array([[COLORS_LIST.index(o["color"]) for o in r["objects"]] for r in rows])
    native = np.array([r["logits"] for r in rows])
    metrics = dict(
        seed=SEED,
        heads=HEADS,
        native=int((native.argmax(-1) == ans).sum()),
        operator_spectrum=rows[0]["spectrum"],
        attention=ci(geo("attention")[:, 1:].mean(1)),
        source_attention=ci(geo("attention")[:, 0]),
        checks=dict(max_rebuild=max(r["rebuild"] for r in rows), max_value_error=geo("value_error").max()),
    )
    for key in ["early_cos", "raw_cos", "before_cos"]:
        metrics[key] = ci(geo(key).mean(1))
    geometry = {}
    for name in rows[0]["geo"]["geometry"]:

        def get(k):
            return geo("geometry", name, k)

        dot = get("dot").mean(2)
        gap = dot[:, 0] - dot[:, 1:].mean(1)
        geometry[name] = dict(
            per_head=ci(dot[:, 0]),
            per_head_specific=ci(gap),
            matched=ci(dot[:, 0, 4:].sum(1)),
            specificity=ci(gap[:, 4:].sum(1)),
            cos=ci(get("cos").mean(1)),
            combined_cos=ci(get("combined_cos").mean(1)),
            output_r2=1 - get("error").sum() / geo("output_energy").sum(),
        )
        if name in rows[0]["geo"]["inputs"]:
            geometry[name].update(
                input_r2=1 - geo("inputs", name, "error").sum() / (geo("norm") ** 2).sum(),
                value_r2=1 - geo("inputs", name, "value_error").sum() / geo("value_energy").sum(),
            )
    metrics["geometry"] = geometry
    unit = geo("geometry", "unit", "dot")[:, 0].mean(1)
    metrics["unit_advantage"] = ci(unit[:, 4:].mean(1) - unit[:, :4].mean(1))
    cur = geo("geometry", "total", "dot")
    parts = sum(geo("geometry", s, "dot") for s in ("content", "gate", "image", "other"))
    np.testing.assert_allclose(cur, parts, atol=2e-5)

    def trials(k, t):
        return np.array([r["outputs"][k][t] for r in rows])

    vals = {}
    for k in rows[0]["outputs"]:
        logits = trials(k, "logits")
        reads = trials(k, "read")
        if k == "zero":
            metrics["checks"]["zero_error"] = np.abs(logits - native).max()
            metrics["checks"]["q_replay_mae"] = np.abs(reads[..., 0].mean(-1) - geo("q_gap")).mean()
        hit = logits[:, 1:].argmax(2) == ans[:, 1:]
        margin = (
            logits[np.arange(24)[:, None], np.arange(1, 4), ans[:, 1:]]
            - logits[np.arange(24)[:, None], np.arange(1, 4), ans[:, :1]]
        )
        v = np.column_stack([reads.mean((1, 2)) * [1, 100], margin.mean(1)])
        vals[k] = v
        metrics.setdefault("conditions", {})[k] = dict(
            hits=int(hit.sum()),
            axes=hit.sum(0).tolist(),
            ties=int(((logits[:, 1:] == logits[:, 1:].max(-1, keepdims=True)).sum(-1) > 1).sum()),
            means=ci(v),
            costs=ci(vals["zero"] - v),
        )
    pairs = {
        "aligned_vs_random": vals["random"] - vals["aligned"],
        "content_vs_peers": np.mean([vals[f"peer{i}"] for i in range(4)], 0) - vals["content"],
        "equal_gate_vs_peers": vals["peer_equal_gate"] - vals["equal_gate"],
    }
    for name in vals:
        if name.startswith("restore_"):
            pairs[name] = vals[name] - vals["content"]
    metrics["paired"] = dict((k, ci(v)) for k, v in pairs.items())
    return metrics


def followup(rows):
    labels = np.array([[COLORS_LIST.index(o["color"]) for o in r["objects"]] for r in rows])
    base = "native" if "tokens" in rows[0] else "zero"
    record = {}
    vals = {}
    for name in rows[0]["conditions"]:
        x = [r["conditions"][name] for r in rows]
        logits = np.array([v["logits"] for v in x])[:, 1:]
        q = np.array([v["q"] for v in x])
        m = (
            logits[np.arange(24)[:, None], np.arange(3), labels[:, 1:]]
            - logits[np.arange(24)[:, None], np.arange(3), labels[:, :1]]
        )
        vals[name] = np.column_stack([q.mean(1), m.mean(1)])
        record[name] = dict(
            means=ci(vals[name]),
            cost=ci(vals[base] - vals[name]),
            hits=int((logits.argmax(-1) == labels[:, 1:]).sum()),
            ties=int(((logits == logits.max(-1, keepdims=True)).sum(-1) > 1).sum()),
        )
    actual = np.array([r["logits"] for r in rows])
    replay = np.array([r["conditions"][base]["logits"] for r in rows])
    out = dict(
        conditions=record,
        native_hits=int((actual.argmax(2) == labels).sum()),
        replay_error=float(abs(actual - replay).max()),
    )
    if base == "native":
        out["restore"] = ci(vals["restore_path"] - vals["patch"])
        out["labels"] = rows[0]["tokens"]["labels"]
        assert all(r["tokens"]["labels"] == out["labels"] for r in rows)
        for k in ["full", "gate", "value", "mass"]:
            x = np.array([r["tokens"][k] for r in rows]).mean(1)
            out[k] = [ci(v) for v in x.transpose(1, 0, 2)]
        for k in ["through_l15", "word_v_l15", "all_v_l15"]:
            out[k] = ci(np.array([r[k] for r in rows]).mean(1))
        energy = np.array([r["value_r2"] for r in rows]).sum((0, 2))
        out["value_energy_remaining"] = energy[1] / energy[0]
    else:
        out["attention"] = {
            k: ci(np.array([r["attention"][k] for r in rows]).mean(1)) for k in rows[0]["attention"]
        }
        for k in ["word", "mark"]:
            out[k + "_18_minus_19"] = ci(vals[k + "19"] - vals[k + "18"])
        out["labels"] = rows[0]["labels"]
    return out


def extension(result):
    data = {}
    for start, prefix, driver in [(40, "source", "ov21_sources"), (64, "token", "ov21_tokens")]:
        rows = [json.loads((ROOT / f"{prefix}-{j}.json").read_text()) for j in range(start, start + 24)]
        sha = hashlib.sha256(Path(__file__).with_name(driver + ".py").read_bytes()).hexdigest()
        for i, r in enumerate(rows, start):
            # The first 21 template rows predate explicit cache cleanup and resumption.
            allowed = {sha}
            if prefix == "token" and i <= 84:
                allowed.add("30f3a9e6e92511d2c78f85fabd490838f594aac0c2720a839336d0fa7bfa0e3d")
            assert r["index"] == i and r["code"] in allowed and r["seed"] == SEED
        data[prefix] = rows
    result["relay"] = followup(data["source"])
    for j, k in enumerate(["adjacent", "separated"]):
        subset = [r["rows"][j] for r in data["token"]]
        result[k] = followup(subset)
    for pair in data["token"]:
        assert pair["rows"][0]["objects"] == pair["rows"][1]["objects"]
    result["template_gpu"] = sorted({x["gpu"] for x in data["token"]})
    return data


def main():
    rows = [json.loads((ROOT / f"group-{i}.json").read_text()) for i in range(TOTAL)]
    for i, r in enumerate(rows):
        assert r["seed"] == SEED and r["index"] == i and r["revision"] == rows[0]["revision"]
        assert r["code"] == hashlib.sha256(Path(__file__).with_name("ov21.py").read_bytes()).hexdigest()
    result = summarize(rows[DEV:])
    extra = extension(result)
    OUT.mkdir(exist_ok=True, parents=True)
    (OUT / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (OUT / "rows.json.gz").write_bytes(
        gzip.compress(json.dumps(dict(primary=rows, **extra), allow_nan=False).encode(), mtime=0)
    )


if __name__ == "__main__":
    main()
