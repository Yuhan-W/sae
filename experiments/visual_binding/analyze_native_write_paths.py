"""Whole-scene resampling for native write contrasts and paired output replacements."""

import gzip
import hashlib
import json
from pathlib import Path
import numpy as np

from experiments.visual_binding.native_write_paths import OUT, SEED, COLORS_LIST

RESULT = Path(__file__).parent / "results/2026-12-15-natural-writes"


def summarize(rows, ov=False):
    n = len(rows)
    draws = np.random.default_rng(SEED).integers(0, n, (5000, n))

    def stats(v):
        s = np.asarray(v).reshape(n, -1).mean(1)
        return [s.mean(), *np.quantile(s[draws].mean(1), [0.025, 0.975])]

    labels = np.array([[COLORS_LIST.index(o["color"]) for o in r["objects"]] for r in rows])
    natural = np.array([r["logits"] for r in rows])
    result = dict(
        hits=int((natural.argmax(-1) == labels).sum()), max_ov_error=max(r["path_error"] for r in rows)
    )
    for site in ("ref", "last"):
        tmp = result[site] = {}
        for mode in () if ov else ("native", "swap"):
            data = {key: np.array([r[mode][site][key] for r in rows])[..., 2] for key in rows[0][mode][site]}
            for group in ("attn", "mlp", "word", "vision", "sum"):
                data[group] = sum(
                    (v for key, v in data.items() if key.startswith(group)), np.zeros_like(data["end"])
                )
            np.testing.assert_allclose(data["initial"] + data["attn"] + data["mlp"], 1, atol=1e-5)
            if site == "last":
                data["other_text"] = data["sum"] - data["word"] - data["vision"]
            else:
                for key in ("word", "vision", "sum"):
                    del data[key]
            tmp[mode] = {k: stats(v) for k, v in data.items()}
        for mode in ("forward", "reverse"):
            target = labels[:, 1:]
            center = labels[:, :1]
            sign = 1 if mode == "forward" else -1
            logits = {key: np.array([r[mode][site][key] for r in rows]) for key in rows[0][mode][site]}

            def margin(t):
                return sign * (
                    t[np.arange(n)[:, None], np.arange(3), target]
                    - t[np.arange(n)[:, None], np.arange(3), center]
                )

            delta = {k: margin(t) - margin(logits["zero"]) for k, t in logits.items()}
            tmp[mode] = {
                k: dict(
                    hits=int((t.argmax(-1) == (target if sign == 1 else center)).sum()),
                    ties=int(((t == t.max(-1, keepdims=True)).sum(-1) > 1).sum()),
                    gain=stats(delta[k]),
                    margin=stats(margin(t)),
                )
                for k, t in logits.items()
            }
            if ov:
                tmp[mode]["mlp_response"] = stats(delta["all"] - delta["blocked_mlp"])
                tmp[mode]["max_reconstruction_error"] = float(
                    abs(logits["all"] - logits["reconstruct"]).max()
                )
            else:
                tmp[mode]["interaction"] = stats(delta["both"] - delta["attn"] - delta["mlp"])
            tmp[mode]["zero_error"] = float(
                np.abs(logits["zero"] - (natural[:, :1] if sign == 1 else natural[:, 1:])).max()
            )
    return result


def main():
    raw = [json.loads(gzip.decompress((OUT / f"group-{i}.json.gz").read_bytes())) for i in range(52, 76)]
    code = hashlib.sha256(Path(__file__).with_name("native_write_paths.py").read_bytes()).hexdigest()
    for i, r in enumerate(raw, 52):
        assert r["seed"] == SEED and r["row"]["index"] == i and r["code"] == code
    result = summarize([r["row"] for r in raw])
    extra = [json.loads(gzip.decompress((OUT / f"ov-{i}.json.gz").read_bytes())) for i in range(52, 76)]
    code2 = hashlib.sha256(Path(__file__).with_name("native_ov_paths.py").read_bytes()).hexdigest()
    for x, y in zip(raw, extra):
        assert y["code"] == code2 and y["revision"] == x["revision"]
        for k in ("index", "objects", "bg", "slots", "logits"):
            assert x["row"][k] == y["row"][k], k
        y["row"]["path_error"] = x["row"]["path_error"]
    result["ov"] = summarize([r["row"] for r in extra], True)
    RESULT.mkdir(exist_ok=True, parents=True)
    (RESULT / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    (RESULT / "rows.json.gz").write_bytes(
        gzip.compress(json.dumps(dict(main=raw, ov=extra), allow_nan=False).encode(), mtime=0)
    )


if __name__ == "__main__":
    main()
