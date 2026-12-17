"""Verify a complete single Burst allocation and export diagnostic predictions without model weights."""
from __future__ import annotations

from collections import Counter
import io
import json
import sys
import zipfile
import numpy as np

import polar_capture as run
import polar_raster as raster
from polar_design import (q, require, file_hash, digest, exact, read_json, HERE, NAMES, SEEDS)
from polar_capture import OUT

BUNDLE = "q4_polar480_20261217_v1.zip"
EXAMPLES = {"A00_0_0", "B00_0_0", "A14_1_0", "B14_1_0"}


def coherent(pred, scores, cache, levels):
    require(pred.shape == (levels,4,3) and scores.shape == (levels,2,6) and cache.shape == (levels,2),
            "Prediction schema")
    require(pred.dtype == scores.dtype == np.float64 and cache.dtype == np.bool_ and not cache[:-1].any(),
            "Prediction types or cache")
    require(np.isfinite(scores).all() and np.isfinite(pred).all(), "Finite predictions")
    logits = scores[:, :, :4]
    positive = np.logaddexp(logits[:,:,0],logits[:,:,1])
    negative = np.logaddexp(logits[:,:,2],logits[:,:,3])
    np.testing.assert_allclose(positive-negative, scores[:,:,4], atol=1e-9, rtol=0)
    np.testing.assert_allclose(np.exp(logits).sum(axis=-1), scores[:,:,5], atol=1e-9, rtol=0)
    require(np.all(logits <= 1e-6) and np.all((scores[:,:,5]>=0) & (scores[:,:,5]<=1.00001)),
            "Candidate probability")


def independent(x, bank, pred):
    require(x.shape==(len(pred),3584) and x.dtype==np.float32 and np.isfinite(x).all(), "Feature")
    z = np.stack([np.einsum("ij,jk->ik", x.astype(float), w, optimize=False)+b for w,b in bank], axis=1)
    error = float(np.max(np.abs(pred-z)))
    require(error < 1e-9, "Affine replay")
    return error


def check_run(job, audit, stamp):
    meta, summary, smoke, index = [read_json(OUT/(n+".json")) for n in ("run","summary","smoke","files")]
    cfg = meta["config"]
    require(meta["run_id"] == digest(cfg) == summary["run_id"] == smoke["run_id"] and
            cfg["job"]==summary["job"]==smoke["job"]==job and cfg["preregistered"]==stamp, "Run identity")
    for field, name in (("index","files"), ("metadata","run"), ("smoke","smoke")):
        require(summary[field] == file_hash(OUT/(name+".json")), "Capture index")
    require(cfg["sources"]==audit["sources"] and cfg["roster"]==run.ROSTER and cfg["weights"]==run.WEIGHT_SHA
            and cfg["archive"]==run.ZIP_SHA and cfg["keys"]==list(run.KEYS) and cfg["model"]==q.MODEL and
            cfg["revision"]==q.REV and cfg["processor"]==q.PROCESSOR and cfg["seed"]==q.SEED and
            cfg["token_schedule"]==run.previous.FROZEN["tokens.json"] and cfg["dependencies"]==q.source_hashes() and
            cfg["surfaces"]==list(run.SURFACES) and cfg["orders"]==list(q.ORDERS) and
            cfg["levels"]=={p:list(n) for p,n in NAMES.items()} and cfg["layers"]==list(q.LAYERS), "Source or schedule")
    require(cfg["historical"]["status"]=="exact" and cfg["historical"]["reference"]=="train_c02_r1" and
            run.forwards(cfg["historical"]["counts"])==42 and run.forwards(cfg["reference_pool"])==3 and
            cfg["replay"]==list(run.REPEAT) and cfg["smoke"]==smoke["groups"]==list(run.SMOKE), "Parity")
    require(run.forwards(smoke["counts"])==smoke["measured_calls"], "Smoke call count")
    estimate = run.budget(smoke["startup_s"],smoke["smoke_s"],smoke["measured_calls"])
    require(all(estimate[k]==smoke[k] for k in estimate) and estimate["projected_s"]<=3360 and
            estimate["phase1_plus_reserve_s"]<=18000, "Smoke projection")
    actual = summary["raw_counts"]
    require(summary["scheduled"]==14912 and summary["historical"]==45 and summary["prompt_replays"]==16 and
            summary["fresh_repeats"]==4 and summary["total"]==run.forwards(actual)+45==14977 and
            actual["scheduled_forwards"]==14916 and actual["extra_replay_forwards"]==16 and
            actual["blank_cache_hits"]==928 and actual.get("suffix_forwards",0)==0 and
            summary["groups"]==len(index)==480 and summary["levels"]==7920 and summary["logical"]==15840, "Counts")
    require(set(index)=={g["gid"] for g in audit["groups"]}, "Group index")
    return index


def capture_order(groups):
    by_id = {g["gid"]:g for g in groups}
    return [by_id[k] for k in run.SMOKE]+[g for g in groups if g["gid"] not in run.SMOKE]


def check_blanks(groups, values):
    # Check the exact cache sequence and every repeated score, including the first two executions.
    keys, pixels = {}, {}
    hits = Counter()
    for g in capture_order(groups):
        gid = g["gid"]
        pred, score, cache = values[gid]
        color = g["background"]
        if color in pixels:
            np.testing.assert_allclose(pred[-1], pixels[color], atol=1e-10, rtol=0)
        else:
            pixels[color] = pred[-1]
        for k, prompt in enumerate(raster.prompts(g)):
            key = (color,prompt)
            require(bool(cache[-1,k]) == (hits[key]>=2), "Blank cache chronology")
            if key in keys:
                np.testing.assert_array_equal(score[-1,k], keys[key])
            else:
                keys[key] = score[-1,k]
            hits[key] += 1
    require(len(keys)==16 and len(pixels)==2 and sum(hits.values())==960 and min(hits.values())>=2, "Blank coverage")
    return {k:x[:,0].tolist() for k,x in pixels.items()}


def export(job, stamp):
    require(job.isnumeric() and (HERE/("gpu-"+job+".code")).read_text().strip()=="0", "GPU completion")
    require(not (HERE/BUNDLE).exists(), "Preserve previous export")
    audit, bank, _ = run.load_audit(stamp)
    index = check_run(job, audit, stamp)
    groups = audit["groups"]
    arrays, values, checks = {}, {}, {}
    for g in groups:
        gid, panel = g["gid"], g["panel"]
        path = OUT/(gid+".npz")
        require(file_hash(path)==index[gid], "Output shard")
        with np.load(path, allow_pickle=False) as z:
            require(set(z.files)=={"x","prediction","scores","cache"}, "Group layout")
            x, pred, scores, cache = (z[n] for n in ("x","prediction","scores","cache"))
        coherent(pred, scores, cache, len(NAMES[panel]))
        err = independent(x, bank, pred)
        values[gid] = pred, scores, cache
        checks[gid] = dict(feature=raster.sha(x), max_abs=err)
        if gid in EXAMPLES:
            arrays["x_"+gid] = x
    blanks = check_blanks(groups, values)
    for p in SEEDS:
        gids = [g["gid"] for g in groups if g["panel"]==p]
        arrays[p+"_ids"] = np.asarray(gids)
        for i, label in enumerate(("prediction","scores","cache")):
            arrays[p+"_"+label] = np.stack([values[key][i] for key in gids])
    stream = io.BytesIO()
    np.savez_compressed(stream, **arrays)
    blob = stream.getvalue()
    verification = dict(job=job, groups=len(values), readouts=run.KEYS, examples=sorted(EXAMPLES),
                        max_abs=max(v["max_abs"] for v in checks.values()), blank_margins=blanks,
                        arrays=q.sha(blob), audit=stamp, features=checks, verifier=file_hash(__file__),
                        summary=file_hash(OUT/"summary.json"))
    with zipfile.ZipFile(HERE/BUNDLE,"x",compression=zipfile.ZIP_DEFLATED) as dest:
        dest.writestr("predictions.npz",blob)
        dest.writestr("verification.json",json.dumps(verification, sort_keys=True, allow_nan=False))
        for f in ("files.json","summary.json","run.json","smoke.json"):
            dest.write(OUT/f, f)
        for f in ("inputs.json","gpu-"+job+".code","prepare.code","sources.sha256"):
            dest.write(HERE/f, f)
    exact(HERE/"export.json", dict(job=job, name=BUNDLE, sha=file_hash(HERE/BUNDLE),
                                  bytes=(HERE/BUNDLE).stat().st_size, verified=len(checks), max_abs=verification["max_abs"]))
    print("CPU VERIFIED", len(checks), verification["max_abs"], BUNDLE, file_hash(HERE/BUNDLE), flush=True)


if __name__ == "__main__":
    require(len(sys.argv)==3, "Expected job and prescore digest")
    export(*sys.argv[1:])
