"""Rebuild the fixed Q4 scene roster and check the published distance and bearing study."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np
from scipy.stats import t as student

# The frozen scientific programs import their siblings by file name.
HERE = Path(__file__).resolve().parent
RESULT = HERE.parent / "results" / "2026-12-17-distance-bearing"
sys.path[:0] = [str(HERE), str(HERE.parent / "phase1")]

import polar_capture as c
import polar_design as d
import polar_raster as raster
import polar_tables as tables
from polar_design import require


def roster():
    """Recreate the fresh panels without opening prior datasets or loading model weights."""
    groups = [d.sample(panel, cell, quadrant, rep)
              for panel in d.SEEDS for cell in range(len(d.ds.CELLS))
              for quadrant in range(len(d.SIGNS)) for rep in range(d.REPS)]
    require(d.digest(groups) == d.ROSTER, "Changed sampling frame or RNG")
    d.tally(groups)
    # The acquisition loaded a sorted JSON roster before building the design table.
    return [dict(sorted(g.items())) for g in groups]


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def compare(path, reconstructed):
    """Require identical layout, keys and text. Allow small numerical library differences."""
    with TemporaryDirectory() as tmp:
        dest = Path(tmp) / path.name
        tables.write_csv(dest, reconstructed)
        original, rebuilt = rows(path), rows(dest)
    require(len(original) == len(rebuilt), f"{path.name} row count")
    for i, (archived, current) in enumerate(zip(original, rebuilt, strict=True), 2):
        require(list(archived) == list(current), f"{path.name} columns")
        for key, a in archived.items():
            b = current[key]
            if a == b:
                continue
            try:
                equal = math.isclose(float(a), float(b), rel_tol=2e-9, abs_tol=2e-8)
            except (ValueError, TypeError):
                equal = False
            require(equal, f"{path.name} row {i} field {key}: {a!r} != {b!r}")
    return len(original) * len(original[0])


def verify_pixels(groups, workers):
    from raster_checks import inspect

    with ThreadPoolExecutor(max_workers=workers) as pool:
        records = list(pool.map(lambda g: raster.render(g, False), groups))
    pixels = d.digest([r["hashes"] for r in records])
    edges = d.digest([r["edges"] for r in records])
    require(pixels == c.LOCAL_PIXELS and edges == c.LOCAL_EDGES, "RGB, mask, centroid or edit drift")
    rgb = [h for rec in records for name, h, *_ in rec["hashes"] if name != "blank"]
    blanks = {rec["hashes"][-1][1] for rec in records}
    require(len(rgb) == len(set(rgb)) == 7440 and len(blanks) == 2 and not blanks.intersection(rgb),
            "Duplicate image or changed blank")
    edits, summary = inspect(dict(groups=groups, records=records, summary={"pixels": pixels}))
    meta = d.read_json(RESULT / "raster_steps.json")
    require(meta["roster"] == d.ROSTER and meta["rows"] == len(edits) == 4560, "Edit counts")
    compare(RESULT / "raster_steps.csv", edits)
    require(summary.keys() == meta["summary"].keys(), "Missing edit families")
    for family, metrics in summary.items():
        for key, values in metrics.items():
            for stat, value in values.items():
                numeric(value, meta["summary"][family][key][stat])
    print("Pixels verified for 7,920 levels, 8,160 single-object edits and 4,560 measured steps.")


def numeric(a,b):
    np.testing.assert_allclose(a,b,atol=2e-8,rtol=2e-10)


def primary_from_rows(values):
    # Scalar reconstruction, independent of the array contrast and clipping implementation.
    out, signed={},{}
    for g,f in values.items():
        panel=g[0]
        score={k:min(64.,max(-64.,x)) for k,x in f.items()}
        r0=score["reference"]
        radial=[score[k]-r0 for k in ("in","out")]
        if panel=="A":
            angular=[score[k]-r0 for k in ("chord_minus","chord_plus")]
            y=(sum(x*x for x in angular)-sum(x*x for x in radial))/2.
            wide=score["wide"]
            diff=[score["wide_"+k]-wide-v for k,v in zip(("in","out"),radial)]
            for i,k in enumerate(("in","out")):
                numeric(diff[i],(score["wide_"+k]-score[k])-(wide-r0))
            signed[g]=[radial,angular,diff]
        else:
            y=0.
            rpart,apart,total=[],[],[]
            for step,k,r in zip((16.,-16.),("in","out"),radial):
                natural=score["joint_"+k]-r0
                ra=score["joint_"+k]-score["beta_"+k]
                b0=score["beta_"+k]-r0
                b1=score["joint_"+k]-score[k]
                numeric([r+b1, b0+ra, (r+ra+b0+b1)/2.],[natural]*3)
                numeric(ra-r,b1-b0)
                y+=((natural-step)**2-(r-step)**2)/2.
                rpart.append((ra+r)/2.)
                apart.append((b0+b1)/2.)
                total.append(natural)
            signed[g]=[rpart,apart,total]
        out[g]=y
    return out,signed


def independent_interval(rows):
    require=d.require
    strata={}
    for gid,estimate in rows.items():
        strata.setdefault(gid.rsplit("_",1)[0],[]).append(estimate)
    require(len(strata)==60 and all(len(z)==4 for z in strata.values()),"Sampling grid")
    mean=math.fsum(rows.values())/240.
    pieces=[]
    for z in strata.values():
        # The sum of squared pair differences divided by n(n-1) equals the unbiased sample variance.
        differences=[(a-b)**2 for k,a in enumerate(z) for b in z[:k]]
        pieces.append(math.fsum(differences)/12/4/3600)
    se=math.sqrt(math.fsum(pieces))
    if se==0.:
        return {"mean":mean}
    df=3*(se**4)/math.fsum(p*p for p in pieces)
    half=student.isf(.025,df)*se
    return dict(mean=mean,mean_se=se,mean_df=df,mean_lo=mean-half,mean_hi=mean+half)


def independent(groups,obs,records):
    values={}
    for r in records["levels"]:
        d.require(r["level"] not in values.setdefault(r["gid"],{}),"Unique levels")
        values[r["gid"]][r["level"]]=float(r[tables.MAIN])
    d.require(len(values)==480,"All groups")
    y, signed=primary_from_rows(values)
    check={}
    for p in d.SEEDS:
        block=[g for g in groups if g["panel"]==p]
        idx={r["metric"]:r for r in records["all"] if r["panel"]==p and r["mode"]=="clipped"
             and r["readout"]==tables.MAIN}
        for i,g in enumerate(block):
            row=values[g["gid"]]
            numeric([row[name] for name in d.NAMES[p]],obs[p+"_prediction"][i,:,0,0])
        main="matched_ms_difference" if p=="A" else "coupled_mse_difference"
        estimate=independent_interval({g["gid"]:y[g["gid"]] for g in block})
        for k,x in estimate.items():
            numeric(x,float(idx[main][k]))
        metrics=("radial","chord","radial_interaction") if p=="A" else ("radial_component","bearing_component","coupled")
        for j,k in enumerate(metrics):
            sample=[x for g in block for x in signed[g["gid"]][j]]
            numeric(float(idx[k]["rms"]),math.sqrt(math.fsum(x*x for x in sample)/len(sample)))
            numeric(float(idx[k]["mean"]),math.fsum(sample)/len(sample))
        check[p]=estimate
    return check


def check_prompts(groups, manifest):
    trace = d.read_json(RESULT / "prompt_trace.json")
    cfg = manifest["run"]["config"]
    require(trace["run_id"] == manifest["run"]["run_id"] and
            trace["token_schedule"] == cfg["token_schedule"] and
            trace["builder_sha256"] == d.file_hash(HERE.parent / "behavior.py") and
            trace["capture_sha256"] == d.file_hash(HERE / "polar_capture.py") and
            trace["prompt_source_sha256"] == d.file_hash(HERE / "polar_raster.py"), "Prompt provenance")
    require(trace["orders"] == cfg["orders"] == list(d.q.ORDERS) == ["forward", "reverse"], "Order labels")
    expected = Counter((g["arm_fill"], g["button_fill"], i, *p)
                       for g in groups for i, p in enumerate(raster.prompts(g)))
    observed = {}
    for r in trace["records"]:
        col = r["column"]
        first, last = (("Yes", "No"), ("No", "Yes"))[col]
        require(r["first"] == first and r["text"].endswith(f"Answer {first} or {last}."), "Option text")
        key = (r["arm"], r["button"], col, r["question"], r["template"], r["order"], r["text"])
        require(key not in observed, "Duplicate prompt")
        observed[key] = r["groups"]
    require(len(expected) == 8 and observed == expected, "Prompt coverage")


def observations(groups, levels, surfaces):
    """Supply only the margin axis from each fit. No coordinates or embeddings are imputed."""
    import polar_export

    require(len(levels) * 2 == len(surfaces) == 15840, "Missing levels or orders")
    answers = d.read_json(RESULT / "additional.json")
    require(answers["order"] == list(c.KEYS), "Readout order")
    obs, blanks, offset = {}, {}, 0
    for p, names in d.NAMES.items():
        ids = [g["gid"] for g in groups if g["panel"] == p]
        n = len(ids) * len(names)
        sample = levels[offset:offset + n]
        tokens = surfaces[2 * offset:2 * (offset + n)]
        offset += n
        expected = [(gid, name) for gid in ids for name in names]
        require([(r["gid"], r["level"]) for r in sample] == expected, "Level identity")
        require([(r["gid"], r["level"], r["order"]) for r in tokens] ==
                [(gid, name, order) for gid, name in expected for order in d.q.ORDERS], "Surface order")
        pred = np.array([[float(r[k]) for k in c.KEYS] for r in sample]).reshape(240, len(names), 4, 1)
        raw = np.array([[float(r[k]) for k in ("lower_yes", "title_yes", "lower_no", "title_no")]
                        for r in tokens]).reshape(240, len(names), 2, 4)
        require(all(r["cached"] in ("0", "1") for r in tokens), "Invalid cache flag")
        cached = np.array([r["cached"] == "1" for r in tokens]).reshape(240, len(names), 2)
        require(np.isfinite(pred).all() and np.isfinite(raw).all() and raw.max() <= 0 and
                not cached[:, :-1].any(), "Invalid prediction, surface or cache")
        # Use the archive's merged columns for the table replay after checking them from log probabilities.
        merged = np.array([[[float(r[o]), float(r[o + "_mass"])] for o in d.q.ORDERS]
                           for r in sample]).reshape(240, len(names), 2, 2)
        logits = np.logaddexp(raw[..., 0], raw[..., 1]) - np.logaddexp(raw[..., 2], raw[..., 3])
        mass = np.exp(raw).sum(axis=-1)
        np.testing.assert_allclose(logits, merged[..., 0], atol=1e-9, rtol=0)
        np.testing.assert_allclose(mass, merged[..., 1], atol=1e-9, rtol=0)
        require(np.all((mass >= 0) & (mass <= 1.00001)), "Candidate mass")
        score = np.concatenate((raw, merged), axis=-1)
        for i, gid in enumerate(ids):
            blanks[gid] = pred[i], score[i], cached[i]
        obs.update({p + "_ids": ids, p + "_prediction": pred, p + "_scores": score})
        info = answers["panels"][p]
        nonblank = logits[:, :-1, :]
        for key, values in (("forward", nonblank[..., 0]), ("reverse", nonblank[..., 1]),
                            ("paired", nonblank.mean(axis=-1))):
            check_counts(info[key], values)
        numeric(mass[:, :-1].mean(), info["paired_mean_mass"])
        numeric(mass[:, :-1].min(), info["paired_min_mass"])
        reach = [float(r["truth"]) >= 0 for r in sample if r["level"] != "blank"]
        require((sum(reach), len(reach) - sum(reach)) == (info["true_yes"], info["true_no"]), "Reach counts")
    require(polar_export.check_blanks(groups, blanks) == answers["background_raw"], "Blank predictions")
    return obs


def check_counts(archived, x):
    x = np.asarray(x)
    require([archived[k] for k in ("n", "negative", "zero", "positive")] ==
            [x.size, (x < 0).sum(), (x == 0).sum(), (x > 0).sum()], "Sign counts")
    numeric([archived[k] for k in ("minimum", "median", "maximum")], [x.min(), np.median(x), x.max()])


def check_manifest(meta):
    published = meta["publication"]
    run, summary, budget = meta["run"], meta["summary"], meta["allocation"]
    cfg = run["config"]
    for root, hashes in [(HERE, published["sources"]), (RESULT, published["retained_sha256"])]:
        for name, expected in hashes.items():
            require(d.file_hash(root / name) == expected, f"Changed {name}")
    for name, sha in cfg["sources"].items():
        if name not in ("polar.sbatch", "test_polar.py"):
            require(published["sources"][name] == sha, f"Run source {name}")
    require(d.file_hash(HERE.parent / "dataset.py") == cfg["dependencies"]["affordance/dataset"], "Renderer")
    for name, expected in d.PINS.items():
        require(d.file_hash(HERE.parent / "phase1" / name) == expected, f"Parent {name}")
    require(cfg["roster"] == d.ROSTER and cfg["keys"] == list(c.KEYS) and
            cfg["levels"] == {k: list(v) for k, v in d.NAMES.items()} and
            cfg["surfaces"] == list(c.SURFACES) and d.SEEDS == meta["design"]["seeds"], "Design")
    require(summary["run_id"] == run["run_id"] == budget["run"] and
            summary["scheduled"] == summary["logical"] - summary["raw_counts"]["blank_cache_hits"] and
            summary["scheduled"] + summary["prompt_replays"] + summary["fresh_repeats"] +
            summary["historical"] == summary["total"] == c.TOTAL, "Run accounting")
    require(budget["phase1_s"] == budget["previous_phase1_s"] + budget["allocation_s"] and
            budget["phase1_room_after_reserve_s"] + budget["protected_reserve_s"] +
            budget["phase1_s"] == 3600 * budget["phase1_planning_h"], "Planning reserve")
    require(d.file_hash(RESULT / "raster_steps.csv") == d.read_json(RESULT / "raster_steps.json")["table"],
            "Raster step provenance")


def verify(workers=0):
    meta = d.read_json(RESULT / "metrics.json")
    check_manifest(meta)
    groups = roster()
    check_prompts(groups, meta)
    specs = meta["analysis"]["tables"]
    folder = RESULT / "tables"
    for key, spec in specs.items():
        require(d.file_hash(folder / (key + ".csv")) == spec["sha"], f"Table checksum {key}")
    levels = rows(folder / "levels.csv")
    surfaces = rows(RESULT / "surfaces.csv")
    require(sum(int(r["cached"]) for r in surfaces) == meta["summary"]["raw_counts"]["blank_cache_hits"],
            "Cache hit count")
    obs = observations(groups, levels, surfaces)
    regenerated = tables.table_set(groups, obs)
    require(regenerated.keys() == specs.keys(), "Table inventory")
    cells = {}
    for key, data in regenerated.items():
        require(len(data) == specs[key]["rows"], f"Row count {key}")
        cells[key] = compare(folder / (key + ".csv"), data)
    archived = meta["local_reconstruction"]
    require(cells == archived["recalculated_cells"], "Cell counts")
    print(f"Verified {len(groups)} scenes, {len(levels):,} levels, {len(surfaces):,} order scores, "
          f"{len(cells)} tables and {sum(cells.values()):,} cells.")
    check = independent(groups, obs, {"levels": levels, "all": rows(folder / "all.csv")})
    answers = d.read_json(RESULT / "additional.json")["panels"]
    for p, estimate in check.items():
        main = next(r for r in meta["analysis"]["primary"] if r["panel"] == p)
        for key, value in estimate.items():
            numeric(value, archived["main"][p][key])
            numeric(value, main[key])
        effect = answers[p]["metric"]
        require(effect == main["metric"] and main["readout"] == tables.MAIN, "Primary contrast")
        changes = [row[effect] for row in regenerated["groups"] if row["panel"] == p
                   and row["readout"] == tables.MAIN and row["mode"] == "clipped"]
        check_counts(answers[p]["scene_differences"], changes)
        print(f"{p} {effect} {estimate['mean']:.2f} px^2 "
              f"[{estimate['mean_lo']:.2f}, {estimate['mean_hi']:.2f}]")
    if workers:
        verify_pixels(groups, workers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pixels", type=int, nargs="?", const=2, default=0, metavar="WORKERS",
                        help="Also render all scenes in memory with this many CPU threads (default 2).")
    args = parser.parse_args()
    if args.pixels < 0:
        parser.error("Worker count must be nonnegative")
    verify(args.pixels)
