"""Single-GPU polar diagnostic. Freeze the full input audit and check parity before scoring."""
from __future__ import annotations

import hashlib
import io
import json
import os
import platform
import sys
import time
import zipfile

import numpy as np
from PIL import Image
import phase1_capture as c
from pilot_capture import parity
import polar_raster as raster
from polar_design import (q, previous, require, file_hash, digest, exact, read_json, atomic_npz, HERE, NAMES,
                          ROSTER, ZIP_NAME, ZIP_SHA, SEEDS)

OUT = HERE / "capture"
KEYS = tuple(f"n{n}_{direction}" for n in (120, 60) for direction in ("arm_to_radial", "radial_to_arm"))
WEIGHT_SHA = "a692edaf6b214a35d063313c7df1b812e162cb598064fbdea6a4a302ff890054"
SURFACES = ("yes", "Yes", "no", "No")
SMOKE = tuple(f"{p}{i:02d}_{qidx}_0" for p in SEEDS for i in (0, 14) for qidx in (0, 1))
REPEAT = ("A00_0_0", "B00_0_0")
SCHEDULED, REPLAYS, REPEATS, HISTORY = 14912, 16, 4, 45
TOTAL = SCHEDULED + REPLAYS + REPEATS + HISTORY
LOCAL_PIXELS = "2881727be91b030f022f6c218b35d4ffd64d6ef2528517e1577f70ef1e8dc92a"
LOCAL_EDGES = "a56b8b19bdbf44a2b9b71f8b35d930193387d80005779d45038d0a7ee3d45d98"


def weights(path):
    require(file_hash(path) == ZIP_SHA, "Frozen archive")
    with zipfile.ZipFile(path) as package:
        meta = json.loads(package.read("parameters.json"))
        data = package.read("weights.npz")
    require(hashlib.sha256(data).hexdigest() == meta["weights"] == WEIGHT_SHA and
            meta["model"] == "image_mean_6", "Frozen site")
    with np.load(io.BytesIO(data), allow_pickle=False) as z:
        bank = [(z[k+"_weight"], z[k+"_offset"]) for k in KEYS]
    for w, b in bank:
        require(w.shape == (3584,3) and b.shape == (3,) and np.isfinite(w).all() and np.isfinite(b).all(),
                "Invalid coefficients")
    return bank


def load_audit(stamp):
    path = HERE/"inputs.json"
    require(file_hash(path) == stamp, "Input lock")
    audit = read_json(path)
    require(audit["sources"] == raster.locked_inputs() and digest(audit["groups"]) == ROSTER, "Dependencies")
    q.source_hashes()
    groups = audit["groups"]
    summary = raster.common(groups, audit["records"], previous.PILOT/"p1_pixel_check.json")
    require(audit["summary"] == summary and audit["versions"] == ["2.5.5", "13.0.0"], "Prescore record")
    require(summary["pixels"] == LOCAL_PIXELS and summary["edge_stats"] == LOCAL_EDGES, "Rerender parity")
    require(TOTAL <= 15000 and len(SMOKE)==8 and len(set(SMOKE))==8, "Call plan")
    tokens = raster.check_schedule(groups, q.BASE/"tokens.json")
    bank = weights(previous.PILOT/ZIP_NAME)
    return audit, bank, tokens


def feature(visual):
    # Preserve the archived matrix shape, precision and first (uniform) weight row.
    unit = np.ones((3,256))
    pooled = c.pool(visual, c.visual_weights(unit, unit))
    x = pooled[q.LAYERS.index(6), c.SITES.index("image_mean")]
    require(x.shape == (3584,) and x.dtype == np.float32 and np.isfinite(x).all(), "Pooled feature")
    return x.copy()


def score_record(score, tokens):
    raw = np.array([score["surface_log_probs"][s] for s in SURFACES], dtype=np.float64)
    merged = np.logaddexp(raw[::2], raw[1::2])
    require(all(score["token_ids"][s] == tokens["candidates"][s] and score["n_tokens"][s] == 1
                for s in SURFACES), "Token surface")
    require(abs(merged[0]-merged[1]-score["margin"]) < 1e-9 and
            abs(np.exp(merged).sum()-score["candidate_mass"]) < 1e-9, "Log odds or candidate mass")
    return [*raw, score["margin"], score["candidate_mass"]]


def inputs(g, rec):
    gid = g["gid"]
    path = raster.INPUTS/(gid+".npz")
    require(rec["gid"] == gid and file_hash(path) == rec["npz"], "Group file hash")
    with np.load(path, allow_pickle=False) as z:
        rgb = z["rgb"]
    require(rgb.shape == (len(NAMES[g["panel"]]),448,448,3) and rgb.dtype == np.uint8, "RGB layout")
    require([raster.sha(x) for x in rgb] == [r[1] for r in rec["hashes"]], "Decoded image lock")
    return rgb


def capture_group(engine, tokens, g, rec, bank):
    x, scores, hits = [], [], []
    for pixels, row in zip(inputs(g, rec), rec["hashes"], strict=True):
        key, sha = row[:2]
        im = Image.fromarray(pixels)
        entry = dict(view="blank" if key == "blank" else "original", image_sha256=sha)
        orders, served = [], []
        visual = None
        for p in raster.prompts(g):
            value, hit = engine.get(im, entry, p)
            if g["gid"] in REPEAT and key == "reference":
                fresh = engine.compute(im, p)
                c.compare_cache(value, fresh)
            score, _, _, vis = value
            require(vis is not None and np.isfinite(vis).all(), "Missing visual prefix")
            if visual is None:
                visual = vis
            else:
                require(np.array_equal(visual, vis), "Unmatched prefixes")
            orders.append(score_record(score, tokens))
            served.append(hit)
        x.append(feature(visual))
        scores.append(orders)
        hits.append(served)
    x = np.stack(x)
    pred = np.stack([x.astype(np.float64) @ w + b for w,b in bank], axis=1)
    result = dict(x=x, prediction=pred, scores=np.asarray(scores), cache=np.asarray(hits, dtype=bool))
    require(all(np.isfinite(v).all() for v in result.values()), "Finite scores")
    return result


def check_reference_pool(model, tokens):
    # Independently verify the uniform pool against the archived train reference.
    gid = "train_c02_r1"
    row = next(r for r in read_json(q.BASE/"inputs/train/manifest.json")["entries"]
               if r["group_id"] == gid and r["name"] == "reference")
    im = q.read_png(previous.OLD, row["image"], row["image_sha256"], "RGB")
    native = c.Capture(model, tokens)
    p = raster.prompts(row["labels"])[0]
    _, _, _, vis = native.compute(im, p)
    with np.load(q.BASE/"captures"/"groups"/gid/"original"/"features.npz", allow_pickle=False) as z:
        target = z["visual"][0, q.LAYERS.index(6), c.SITES.index("image_mean")]
    require(np.array_equal(feature(vis), target), "Exact pooling parity")
    return dict(native.stats)


def budget(load, smoke, done):
    require(0 < done < TOTAL-HISTORY and 0 < smoke, "Smoke count")
    projected = load + smoke * (TOTAL-HISTORY)/done + 90.0
    return dict(startup_s=load, smoke_s=smoke, measured_calls=done, seconds_per_call=smoke/done,
                projected_s=projected, phase1_plus_reserve_s=9880+4543+projected)


def initial_context(audit, stamp, job):
    import torch, transformers, PIL
    from experiments.visual_binding.model import Backend, visual_geometry
    require(job.isnumeric() and torch.cuda.device_count()==1 and os.environ["HF_HUB_OFFLINE"]=="1", "Allocation")
    gpu = torch.cuda.get_device_name(0)
    software = [platform.python_version(), np.__version__, PIL.__version__, str(torch.__version__),
                str(torch.version.cuda), transformers.__version__]
    old = read_json(q.BASE/"captures/run.json")["config"]
    require(gpu==old["gpu"]=="NVIDIA A100-SXM4-40GB" and software==old["software"], "Historical setup")
    require(old["dtype"]=="bfloat16" and old["attention"]=="sdpa", "Numerics")
    torch.manual_seed(q.SEED)
    torch.cuda.manual_seed_all(q.SEED)
    torch.backends.cuda.matmul.allow_tf32=False
    print("LOADING", job, gpu, stamp, flush=True)
    model = Backend.load(q.MODEL, q.REV, "cuda", "bfloat16", list(q.LAYERS), 8, 448)
    require(digest(model.processor_spec())==q.PROCESSOR and model.processor.image_processor.merge_size==2, "Processor")
    coords = visual_geometry([1,32,32],2,448,[{"shape":"circle"},{"shape":"square"}],.05)["merged_yx"]
    require(np.array_equal(coords,np.indices((16,16)).reshape(2,-1).T), "Raster order")
    params = dict(job=job, gpu=gpu, software=software, preregistered=stamp, sources=audit["sources"],
                  archive=ZIP_SHA, weights=WEIGHT_SHA, keys=KEYS, model=q.MODEL, revision=q.REV, seed=q.SEED,
                  numerics=["bfloat16","sdpa"], processor=q.PROCESSOR, roster=ROSTER, dependencies=q.source_hashes(),
                  token_schedule=previous.FROZEN["tokens.json"], smoke=SMOKE, replay=REPEAT, surfaces=SURFACES,
                  orders=q.ORDERS, layers=q.LAYERS, levels=NAMES)
    return model, params



def forwards(values):
    return sum(values.get(k, 0) for k in ("scheduled_forwards", "extra_replay_forwards", "suffix_forwards"))


def run(stamp):
    started = time.monotonic()
    import torch
    job = os.environ["SLURM_JOB_ID"]
    require(not OUT.exists(), "Preserve any existing capture")
    audit, bank, tokens = load_audit(stamp)
    model, params = initial_context(audit, stamp, job)
    archived = parity(model, tokens)
    independent = check_reference_pool(model, tokens)
    require(archived["status"]=="exact" and forwards(archived["counts"])==42 and forwards(independent)==3,
            "Reference parity")
    params.update(historical=archived, reference_pool=independent)
    run_id = digest(params)
    OUT.mkdir(exist_ok=False)
    exact(OUT/"run.json", dict(run_id=run_id, config=params))
    print("EXACT REFERENCE", run_id, HISTORY, flush=True)
    groups = {g["gid"]:(g,r) for g,r in zip(audit["groups"], audit["records"], strict=True)}
    order = [*SMOKE, *(key for key in groups if key not in SMOKE)]
    require(len(order)==480 and set(order)==set(groups), "Sampling order")
    engine = c.Capture(model, tokens)
    files = {}
    clock = time.monotonic()
    for number, gid in enumerate(order, 1):
        g, rec = groups[gid]
        result = capture_group(engine, tokens, g, rec, bank)
        dest = OUT/(gid+".npz")
        atomic_npz(dest, **result)
        files[gid] = file_hash(dest)
        require(engine.stats["suffix_forwards"]==0 and forwards(engine.stats)+HISTORY <= TOTAL, "Extra forwards")
        if number == len(SMOKE):
            projected = budget(clock-started, time.monotonic()-clock, forwards(engine.stats))
            smoke = dict(job=job, run_id=run_id, groups=SMOKE, counts=dict(engine.stats), **projected)
            exact(OUT/"smoke.json", smoke)
            print("SMOKE", smoke, flush=True)
            require(projected["projected_s"]<=3360 and projected["phase1_plus_reserve_s"]<=18000, "Stop on cost")
        if number % 60 == 0:
            print("PROGRESS", number, forwards(engine.stats)+HISTORY, round(time.monotonic()-started,1), flush=True)
    stats = engine.stats
    require(len(files)==480 and len(engine.parity)==8 and len(engine.replayed)==16 and
            stats["scheduled_forwards"]==SCHEDULED+REPEATS and stats["extra_replay_forwards"]==REPLAYS and
            stats["blank_cache_hits"]==928 and SCHEDULED+stats["blank_cache_hits"]==audit["summary"]["scores"] and
            forwards(stats)+HISTORY==TOTAL, "Acquisition totals")
    exact(OUT/"files.json", files)
    summary = dict(job=job, run_id=run_id, seconds=time.monotonic()-started, raw_counts=dict(stats),
                   logical=15840, scheduled=SCHEDULED, fresh_repeats=REPEATS, historical=HISTORY,
                   prompt_replays=REPLAYS, total=TOTAL, groups=len(files), levels=7920,
                   peak_bytes=torch.cuda.max_memory_allocated(), index=file_hash(OUT/"files.json"),
                   metadata=file_hash(OUT/"run.json"), smoke=file_hash(OUT/"smoke.json"))
    exact(OUT/"summary.json", summary)
    print("CAPTURE COMPLETE", job, len(files), summary["total"], file_hash(OUT/"summary.json"), flush=True)


if __name__ == "__main__":
    require(len(sys.argv)==2 and len(sys.argv[1])==64, "Prescore hash required")
    run(sys.argv[1])
