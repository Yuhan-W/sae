"""Secondary, prospectively specified sensitivity to the composition of 60-group training blocks."""
from __future__ import annotations

import os
for name in ("MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
from concurrent.futures import ThreadPoolExecutor
import io
import json
import sys
import zipfile
import time
import numpy as np

import pilot_data as data
import pilot_fit as fit
from pilot_data import PILOT, FAMILY, DIRECTIONS, PRIORS, require, file_hash, digest, read_json
from phase1_data import numeric, atomic_json
from experiments.visual_binding.common import atomic_npz, complete_shard, finish_shard

PLAN = "01f3c36316edf3999c9d2bca7dca64f312c81abb640fdf82ade0e33484f5d592"
SEED = 2026121715
COUNT = 32
SPLITS = {"panela": slice(0, 60), "panelb": slice(60, 120), "combined": slice(0, 120)}
INDEX = dict(models={"0": "original only", "1": "additional only", "2..65": "32 mixed pairs", "66": "all training"},
             pairs={"0": "unmixed", "1..32": "mixed complementary halves"})

def stage_requirements():
    require(os.environ.get("SLURM_JOB_ID", "").isnumeric(), "School allocation required")
    require(file_hash(data.BASE/"halves-scope.md") == PLAN, "Frozen supplemental scope")

def partitions(design, source_groups):
    cell, rep, _, _, flag = design.T
    n = len(cell)
    require(n == len(source_groups) == 120, "Training only")
    i = np.arange(n)
    require(np.array_equal(cell, (i%60)//4) and np.array_equal(rep, i%4)
            and np.array_equal(flag, rep%2), "Training layout")
    for j, g in enumerate(source_groups):
        require(g["split"] == ("train" if j < 60 else "addtrain") and g["cell"] == cell[j] and
                g["replicate"] == rep[j], "Training roster")
        if rep[j] < 2:
            h = source_groups[j + 2]
            require(g["sx"] == -h["sx"] and g["inner_width"] != h["inner_width"], "Preserve pair")
    rng = np.random.default_rng(SEED)
    stratum = 2*cell + flag
    index = [i[:60], i[60:]]
    for _ in range(COUNT):
        original = rng.permutation(30)[:15]
        mask = np.isin(stratum, original) == (i < 60)
        for half in (i[mask], i[~mask]):
            require(len(half) == 60 and np.sum(half < 60) == 30 and
                    np.all(np.bincount(stratum[half], minlength=30) == 2), "Balanced mixed half")
            index.append(half)
    out = np.stack(index)
    require(len(np.unique(out, axis=0)) == 66 and
            np.array_equal(np.sort(out.reshape(33, 120), axis=1), np.tile(i, (33, 1))),
            "Each partition complements uniquely")
    return out

def refit(x, y, penalty):
    """Retain the original SVD solution after checking the standardized dual coefficients."""
    model = fit.f.Ridge(x)
    b, w = model.original(y, penalty)
    mask = x.max(0) != x.min(0)
    use = x[:, mask]
    center = use.mean(0)
    scale = use.std(0)
    z = (use-center)/scale
    n = len(y)
    alpha = np.linalg.solve(z@z.T + n*penalty*np.eye(n), y-y.mean())
    beta = z.T@alpha
    require(not w[~mask].any(), "Constant columns")
    np.testing.assert_allclose(w[mask, 0]*scale, beta, rtol=1.e-7, atol=1.e-7)
    np.testing.assert_allclose(b[0]+center@w[mask, 0], y.mean(), rtol=0, atol=1.e-7)
    error = np.max(abs(x@w[:, 0]+b[0]-(y.mean()+z@beta)))
    require(error < 1.e-6, "Independent solution")
    return w[:, 0], b[0], error

def fitted(training, ix, d, archived, workers=4):
    ids = FAMILY[DIRECTIONS[d][0]]
    x = training.x[0][:, ids]
    y = training.y[:, ids, 0]
    penalty = PRIORS[d][0]
    def one(idx):
        return refit(x[idx].reshape(-1, x.shape[-1]), y[idx].ravel(), penalty)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(one, [*ix, np.arange(len(y))]))
    w, b, errors = (np.stack(v) for v in zip(*rows))
    for row, key in [(0, "n60_"), (-1, "n120_")]:
        original = archived[key+d+"_weight"][:, 0]
        offset = archived[key+d+"_offset"][0]
        np.testing.assert_allclose(w[row], original, rtol=1.e-8, atol=1.e-8)
        np.testing.assert_allclose(b[row], offset, rtol=1.e-8, atol=1.e-8)
        w[row], b[row] = original, offset
    return w, b, errors

def main_seal(tag, marker):
    root = PILOT/("freeze_"+tag)
    require((PILOT/("freeze_"+tag+".code")).read_text().strip() == "0" and
            file_hash(root/"complete.json") == marker, "Primary freeze")
    record = read_json(root/"parameters.json")
    require(complete_shard(root, digest(record)) and record["methods"] == data.scripts() and
            record["weights"] == file_hash(root/"weights.npz") and record["panels_scored"] == 0
            and record["model"] == data.SITE and record["tag"] == tag, "Primary coefficients")
    return root, record

def freeze(primary, marker, tag):
    start = time.monotonic()
    stage_requirements()
    root, settings = main_seal(primary, marker)
    require(not list(PILOT.glob("panel_*")) and not list(PILOT.glob("q4_p1_extension_*.zip")),
            "Composition check must be frozen before opening the diagnostic panels")
    out = PILOT/("half_freeze_"+tag)
    out.mkdir(exist_ok=False)
    original, _ = data.primary()
    _, roster = data.q.groups()
    roster = [z for z in roster if z["split"] == "train"]
    archive = data.inputs()
    require(archive.run == settings["capture"], "Same capture")
    extra = data.subset(archive, "addtrain")
    both = data.combine(original, extra)
    gs = roster + [g for g in archive.gs if g["split"] == "addtrain"]
    require(both.ids == [g["group_id"] for g in gs] == settings["original_training"] + settings["add_training"],
            "Exact 120 training IDs")
    ix = partitions(both.design, gs)
    arrays = {"halves": ix}
    dual = {}
    with np.load(root/"weights.npz", allow_pickle=False) as main:
        for d in DIRECTIONS:
            w, b, error = fitted(both, ix, d, main)
            arrays[d+"_w"], arrays[d+"_b"], arrays[d+"_error"] = w, b, error
            dual[d] = error.max()
            print("HALVES", d, w.shape, error.max(), flush=True)
    atomic_npz(out/"coefficients.npz", **arrays)
    info = numeric(dict(phase="Before panel access", panels_scored=0, plan=PLAN, program=file_hash(__file__),
        seed=SEED, n_mixed_pairs=COUNT, indices=INDEX, map_hash=digest(ix.tolist()), tag=tag, base=marker, main_tag=primary,
        capture=archive.run, ids=both.ids, coefficients=file_hash(out/"coefficients.npz"), dual_errors=dual,
        penalties={d: v[0] for d, v in PRIORS.items()}, seconds=time.monotonic()-start,
        job=os.environ["SLURM_JOB_ID"]))
    atomic_json(out/"half_fit.json", info)
    finish_shard(out, digest(info), ["half_fit.json", "coefficients.npz"])
    require(complete_shard(out, digest(info)), "Seal")
    print("HALF_SEAL", file_hash(out/"complete.json"), flush=True)

def compute(raw, y, columns):
    """raw is [fit, view, group, image]. Fit 66 is the frozen n=120 readout."""
    require(raw.shape == (67, 3, len(y), 7) and np.isfinite(raw).all(), "Aligned panel and models")
    m = np.clip(raw, -64, 64)
    a, mirror = m[:, 0], m[:, 1]
    truth = y[:, columns, 0]
    target = a[:, :, columns[1:]]
    change = target-a[:, :, :1]
    true = truth[:, 1:]-truth[:, :1]
    require(np.all(true == [-16, 16]), "Target direction")
    same = (truth[:, 1:] >= 0) == (truth[:, :1] >= 0)
    require(same.all(1).sum() == len(y)*2//5 and same.any(1).all(), "Ordering subset")
    order = (same*(.5+.5*np.sign(change*true))).sum(-1)/same.sum(-1)
    scores = dict(order=order.mean(1), gain=(change/true).mean((1, 2)))
    active = [np.median(abs(a[:, :, cols[1:]]-a[:, :, :1]), axis=(1, 2)) for cols in FAMILY.values()]
    scores["active_radial"], scores["active_arm"] = active
    scores["anchor"] = np.minimum(*active)
    for name, drift in {"arc": a[:, :, 5:6]-a[:, :, :1], "rotation": a[:, :, 6:7]-a[:, :, :1],
                        "mirror": mirror[:, :, columns[1:]]-target}.items():
        scores[name+"_q95"] = np.quantile(abs(drift), .95, axis=(1, 2))
        scores[name+"_mae"] = np.abs(drift).mean((1, 2))
    pairs, comparisons = {}, {}
    for metric, forecast, answer, scale in [("endpoint", target, truth[:, 1:], 512), ("change", change, true, 256)]:
        score = 1-np.square(forecast-answer).mean((1, 2))/scale
        scores[metric] = score
        left = forecast[:66:2]
        right = forecast[1:66:2]
        average = 1-np.square(.5*(left+right)-answer).mean((1, 2))/scale
        mean_half = (score[:66:2]+score[1:66:2])/2
        advantage = score[-1]-mean_half
        disagreement = np.square(left-right).mean((1, 2))/(4*scale)
        residual = score[-1]-average
        np.testing.assert_allclose(disagreement+residual, advantage, rtol=0, atol=1.e-12)
        pairs[metric] = dict(mean_half=mean_half, averaged_forecast=average, full_gain=advantage,
                             disagreement=disagreement, residual=residual)
        mixed = score[2:66]
        full = score[66]
        comparisons[metric] = dict(original=score[0], added=score[1], full=full,
            vs_original=full-score[0], vs_added=full-score[1], unmixed_average=average[0], unmixed_gain=advantage[0],
            unmixed_disagreement=disagreement[0], unmixed_residual=residual[0], mixed_min=mixed.min(),
            mixed_max=mixed.max(), mixed_median=np.median(mixed), mixed_mean=mixed.mean(), full_better=(full>mixed).sum(),
            full_tied=(full==mixed).sum(), full_worse=(full<mixed).sum(), positive_pairs=(advantage[1:]>0).sum(),
            mixed_pair_gain=advantage[1:].mean(), mixed_pair_disagreement=disagreement[1:].mean(),
            mixed_pair_residual=residual[1:].mean(), positive_residuals=(residual[1:]>0).sum())
    return dict(scores=scores, pairs=pairs, comparisons=comparisons)

def score(tag, stamp, panel_tag, package_digest, output):
    start = time.monotonic()
    stage_requirements()
    fp = PILOT/("half_freeze_"+tag)
    require(file_hash(fp/"complete.json") == stamp and
            (PILOT/("half_freeze_"+tag+".code")).read_text().strip() == "0", "Secondary freeze")
    info = read_json(fp/"half_fit.json")
    require(complete_shard(fp, digest(info)) and info["program"] == file_hash(__file__) and info["plan"] == PLAN
            and info["panels_scored"] == 0 and info["coefficients"] == file_hash(fp/"coefficients.npz")
            and info["tag"] == tag and info["indices"] == INDEX, "Secondary freeze contents")
    _, settings = main_seal(info["main_tag"], info["base"])
    package = PILOT/("q4_p1_extension_20261217_"+panel_tag+".zip")
    require((PILOT/("panel_"+panel_tag+".code")).read_text().strip() == "0" and file_hash(package) == package_digest,
            "Primary scoring must finish before the composition analysis")
    with zipfile.ZipFile(package) as z:
        panel = json.loads(z.read("panel.json"))
        blob = z.read("panel.npz")
        require(panel["freeze"] == info["base"] == data.q.sha(z.read("complete.json"))
                and panel["predictions"] == data.q.sha(blob) and panel["capture"] == info["capture"] == settings["capture"],
                "Sealed primary predictions")
    out = PILOT/("half_score_"+output)
    out.mkdir(exist_ok=False)
    archive = data.inputs()
    parts = [data.subset(archive, block) for block in ("panela", "panelb")]
    both = data.combine(*parts)
    require(archive.run == info["capture"] and both.ids == panel["ids"] and len(both.ids) == 120 and
            not set(both.ids) & set(info["ids"] + settings["old_dev"]), "Panel isolation")
    preds = {}
    res = {}
    with np.load(fp/"coefficients.npz", allow_pickle=False) as weights, np.load(io.BytesIO(blob), allow_pickle=False) as old:
        require(digest(weights["halves"].tolist()) == info["map_hash"], "Partition schedule")
        np.testing.assert_array_equal(old["labels"], both.y)
        for d, (_, target) in DIRECTIONS.items():
            w, b = weights[d+"_w"], weights[d+"_b"]
            raw = np.moveaxis(both.x@w.T + b, -1, 0)
            for k, key in [(0, "n60"), (-1, "n120")]:
                previous = old[key+"_"+d+"_raw"][:, :, :, 0]
                np.testing.assert_allclose(raw[k], previous, rtol=1.e-8, atol=1.e-7)
                raw[k] = previous
            preds[d] = raw
            blocks = {}
            for name, s in SPLITS.items():
                result = compute(raw[:, :, s], both.y[s], FAMILY[target])
                for j, key in [(0, "n60"), (-1, "n120")]:
                    ref = panel["results"][d][name][key]
                    for metric in ("endpoint", "change", "order", "gain"):
                        np.testing.assert_allclose(result["scores"][metric][j], ref["margin"][metric], atol=1.e-10)
                    for control in ("arc", "rotation", "mirror"):
                        np.testing.assert_allclose(result["scores"][control+"_q95"][j],
                                                   ref["drift"][control]["q95"], atol=1.e-10)
                blocks[name] = result
            res[d] = blocks
    atomic_npz(out/"half_margin.npz", **preds)
    doc = numeric(dict(program=file_hash(__file__), phase="Descriptive only", panel=package_digest, freeze=stamp,
        fit=digest(info), job=os.environ["SLURM_JOB_ID"], ids=both.ids, predictions=file_hash(out/"half_margin.npz"),
        results=res, indices=INDEX, seconds=time.monotonic()-start))
    atomic_json(out/"half_scores.json", doc)
    pieces = {key: out/key for key in ["half_scores.json", "half_margin.npz"]}
    pieces.update({key: fp/key for key in ["half_fit.json", "coefficients.npz", "complete.json"]})
    path = PILOT/("q4_p1_composition_20261217_"+output+".zip")
    with zipfile.ZipFile(path, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for k, item in pieces.items():
            z.write(item, k)
        z.writestr("hashes.json", json.dumps({k: file_hash(v) for k, v in pieces.items()}, sort_keys=True))
    with zipfile.ZipFile(path) as z:
        require(all(data.q.sha(z.read(k)) == file_hash(v) for k, v in pieces.items()), "Secondary archive")
    print("HALF_ARCHIVE", path.name, path.stat().st_size, file_hash(path), flush=True)

def synthetic():
    from types import SimpleNamespace
    import pilot_inputs as p
    _, gs = data.q.groups()
    new = p.planned()[0]
    train = gs[:60]+new[:60]
    groups = train+new[60:]
    rows = {(v, g["group_id"], k): dict(labels=data.q.transformed(g["images"][k], v))
            for g in groups for k in p.LEVELS for v in p.VIEWS}
    y, _, desc = data.level_targets(groups, rows)
    ix = partitions(desc[:120], train)
    rng = np.random.default_rng(1453)
    x = rng.normal(size=(3, 240, 7, 24))
    x[0, :, :, 0] += y[..., 0]
    x[1, :, :, 0] = x[0, :, :, 0]
    x[:, :, :, 2] = 3.
    x[2] = -8
    training = SimpleNamespace(x=x[:, :120], y=y[:120])
    for d, (src, dest) in DIRECTIONS.items():
        u = FAMILY[src]
        archive = {}
        for key, n in [("n60", 60), ("n120", 120)]:
            tr = x[0, :n][:, u].reshape(n*3, -1)
            b, w = fit.f.Ridge(tr).original(y[:n, u].reshape(n*3, 3), PRIORS[d])
            archive[key+"_"+d+"_weight"], archive[key+"_"+d+"_offset"] = w, b
        w, b, errors = fitted(training, ix, d, archive, 2)
        require(w.shape == (67, 24) and not w[:, 2].any() and errors.max() < 1.e-7, "Composition fits")
        raw = np.moveaxis(x[:, 120:]@w.T+b, -1, 0)
        for block, s in SPLITS.items():
            stats = compute(raw[:, :, s], y[120:][s], FAMILY[dest])
            require(stats["scores"]["change"].min() > .95 and stats["scores"]["order"].min() > .99,
                    "Known signal")
            anti = np.tile(y[120:][s, :, 0], (67, 3, 1, 1))
            anti[1:66:2] *= -1
            known = compute(anti, y[120:][s], FAMILY[dest])
            for name, a in known["pairs"].items():
                stored = known["comparisons"][name]
                require(stored["positive_pairs"] == stored["positive_residuals"] == 32 and
                        stored["full_better"] == stored["full_tied"] == 32 and stored["full_worse"] == 0,
                        "Exclude the unmixed pair and count ties")
                np.testing.assert_allclose(a["disagreement"], 1.)
                np.testing.assert_allclose(a["residual"], 1.)
                np.testing.assert_allclose(a["full_gain"], 2.)
            high = anti*10
            high[-1] = 0.
            clipped = compute(high, y[120:][s], FAMILY[dest])
            require(clipped["scores"]["order"][-1] == .5, "Tie handling")
            np.testing.assert_allclose(clipped["pairs"]["change"]["residual"], 0.)
    print("SYNTHETIC PASS", digest(ix.tolist()), flush=True)

if __name__ == "__main__":
    mode, *args = sys.argv[1:]
    require(all(x.isalnum() for x in args), "Version IDs or hashes")
    if mode == "check" and not args:
        synthetic()
    elif mode == "freeze" and len(args) == 3:
        freeze(*args)
    elif mode == "score" and len(args) == 5:
        score(*args)
    else:
        raise ValueError("Expected check, freeze or score mode")
