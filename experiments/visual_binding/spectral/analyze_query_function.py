"""Factor contrasts, held-out coordinate predictions and receiver interventions."""
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.visual_binding.spectral.query_function import (
    BANDS, COLORS_LIST, COMP, FACTORS, NAMES, OFFSETS, ROOT, SEED, location, palette,
)

DEST = Path(__file__).parents[1]/"results/2026-12-14-query-function"
LABELS = ("1–2","3–4","5–8","9–16","residual")
BOOT = np.random.default_rng(SEED).integers(24,size=(10000,24))
XY = np.array([(x,y) for y in OFFSETS for x in OFFSETS])
TOKENS = np.array([(x,y) for y in range(-210,211,28) for x in range(-210,211,28)])


def paired(x):
    assert x.shape == (24,)
    return [float(x.mean()), *np.quantile(x[BOOT].mean(1), [.025,.975]).tolist()]


def decode(x):
    return (x.view(np.uint16).astype(np.uint32) << 16).view(np.float32)


def moments(attention, xy, radius=84):
    """Centroid and covariance of local attention within a fixed circular aperture."""
    diff = TOKENS-xy[...,None,:]
    local = np.sum(diff**2,-1) <= radius**2
    p = attention * local
    mass = p.sum(-1)
    p = p/mass[...,None]
    center = (p[...,None]*diff).sum(-2)
    u,v = np.moveaxis(diff-center[...,None,:],-1,0)
    xx,yy,xy = [(p*f).sum(-1) for f in (u*u,v*v,u*v)]
    return dict(size=np.sqrt(xx+yy), aspect=(xx-yy)/(xx+yy), tilt=2*xy/(xx+yy),
                offset=np.linalg.norm(center,axis=-1), mass=mass)


def portion(d, axes):
    d = d.reshape(-1,axes.shape[1])
    e = np.square(d @ axes.T).sum(0,dtype=float)
    total = np.square(d).sum(dtype=float)
    return [float(e[a:b].sum()/total) for a,b in BANDS[:-1]]+[float(1-e.sum()/total)]


def turn(q, step):
    g = q.reshape(9,9,-1)
    out = []
    for grid in (g,g.swapaxes(0,1)):
        a,b = np.diff(grid[:,[4-step,4,4+step]],axis=1).transpose(1,0,2)
        cos = (a*b).sum(1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1))
        out.append(float(np.degrees(np.arccos(np.clip(cos,-1,1))).mean()))
    return out


def dense_one(group, axes):
    with np.load(ROOT/f"dense-{group}.npz") as data:
        q = decode(data["q"]).reshape(81,3,5,-1)
        pred = data["logits"].argmax(-1)
        att = data["attention"].reshape(81,3,5,256)
    assert np.isfinite(q).all()
    correct = pred == COLORS_LIST.index(palette(group)[0][0])
    coverage = {}
    for axis in (0,1):
        coverage["yx"[axis]] = portion(np.diff(q.reshape(9,9,3,5,-1),axis=axis), axes)
    contrasts = dict(size=q[:,2]-q[:,0],aspect=q[:,:,1]-q[:,:,2],tilt=q[:,:,3]-q[:,:,4])
    for k,d in contrasts.items():
        coverage[k] = portion(d,axes)
    moments_by_radius = {}
    for radius in (70,84,98):
        stats = moments(att,XY[:,None,None],radius)
        moments_by_radius[str(radius)] = dict(
            size=float((stats["size"][:,2]-stats["size"][:,0]).mean()),
            aspect=float((stats["aspect"][:,:,1]-stats["aspect"][:,:,2]).mean()),
            tilt=float((stats["tilt"][:,:,3]-stats["tilt"][:,:,4]).mean()))
    per_size = {k:v.mean(axis=(0,2)).tolist() for k,v in stats.items() if k in ("size","offset","mass")}
    return dict(correct=int(correct.sum()),count=len(pred),coverage=coverage,
                native=moments_by_radius, aperture98_by_size=per_size,
                turn={str(21*s):np.mean([turn(q[:,r,k],s) for r in range(3) for k in range(5)],0).tolist()
                      for s in (1,2,4)}), q.mean((1,2))


def position_prediction(grids):
    x,y = XY.T/84
    train = (XY%42==0).all(1)
    predictors = dict(linear=np.c_[x,y],separable=np.c_[x,y,x*x,y*y],quadratic=np.c_[x,y,x*x,y*y,x*y],
                      cubic=np.c_[x,y,x*x,y*y,x**3,y**3])
    changes = grids.astype(float)-grids[:,40:41]
    scores = {}
    for name, f in predictors.items():
        operator = f[~train] @ np.linalg.pinv(f[train])
        values = []
        for i,target in enumerate(changes):
            prediction = operator @ np.delete(changes,i,axis=0)[:,train].mean(0)
            values.append(float(1-((target[~train]-prediction)**2).sum()/(target[~train]**2).sum()))
        scores[name] = values
    return scores


def band_response(values):
    """Within the same fixed receiver, compare additions and matched subtractions."""
    def v(k):
        return values[:, ("self",*NAMES).index(k)]
    return dict(full=paired(v("end")-v("base")),
                rank={str(k):paired(v(f"rank{k}")-v("base")) for k in (2,4,8,16)},
                only=[paired(v(f"only_{j}")-v("base")) for j in range(5)],
                loss=[paired(v("end")-v(f"remove_{j}")) for j in range(5)],
                specific=[paired(v(f"control_{j}")-v(f"remove_{j}")) for j in range(5)],
                adaptation={k:paired(v(k)-v("reference")) for k in ("end","adapt2","adapt16")})


def collect_cases():
    keys = ("natural","native_maps","q","logits","maps","energy","masks")
    records = []
    for i in range(24):
        with np.load(ROOT/f"case-{i}.npz") as archive:
            records.append({k:archive[k] for k in keys})
    d = {k:np.stack([r[k] for r in records]) for k in keys}
    assert all(np.isfinite(v).all() for v in d.values())
    assert d["logits"].shape == (24,8,len(NAMES)+1,6)
    np.testing.assert_array_equal(d["logits"][:,:,2], d["logits"][:,:,-1])
    d["q"] = decode(d["q"]).reshape(24,8,2,-1)
    np.testing.assert_allclose(((d["q"][:,:,1]-d["q"][:,:,0])**2).sum(-1),
                               d["energy"].sum(-1),rtol=.0001)
    return d


def footprint_effect(d):
    points = np.array([location(i) for i in range(24)])
    out = {}
    for j,name in enumerate(FACTORS,5):
        out[name] = {}
        for radius in (70,84,98):
            # The donor endpoints have different visual keys; the replay never changes the receiver.
            native = moments(d["native_maps"][:,2*j:2*j+2],points[:,None],radius)
            edited = moments(d["maps"][:,j],points[:,None],radius)
            out[name][str(radius)] = dict(
                native=paired(native[name][:,1]-native[name][:,0]),
                response=band_response(edited[name]),
                offset=band_response(edited["offset"]),
                mass=band_response(edited["mass"]))
        out[name]["energy"] = (d["energy"][:,j].sum(0)/d["energy"][:,j].sum()).tolist()
    return out


def competition_effect(d):
    labels = ("self",*NAMES)
    colors = np.array([[COLORS_LIST.index(c) for c in palette(i+20)[0]] for i in range(24)])
    natural = d["natural"].argmax(-1)
    truth = np.column_stack([np.tile(colors[:,[1,0]],5),np.repeat(colors[:,0:1],6,axis=1)])
    correct = (natural==truth).sum(0).tolist()
    aligned = np.take_along_axis(d["logits"][:,:5],colors[:,None,None,:],-1)
    scores = aligned[...,0]-aligned[...,1]
    maps = d["maps"][:,:5]
    attention = np.einsum("gnej,gnkj->gnek",maps, d["masks"][:,:5])
    result = dict(native_correct=correct)
    basis = np.load(ROOT/"basis.npy")
    circle = d["q"][:,:5,1]
    result["near_far_energy"] = portion(circle[:,2:4]-circle[:,1:2],basis)
    result["near_far_rms_fraction"] = float(np.linalg.norm(circle[:,2:4]-circle[:,1:2]) /
        np.linalg.norm(circle[:,2:4]-d["q"][:,2:4,0]))
    for j,name in enumerate(COMP):
        pred = aligned[:,j].argmax(-1)
        item = dict(
            energy=(d["energy"][:,j].sum(0)/d["energy"][:,j].sum()).tolist(),
            hits={label:int((pred[:,k]==0).sum()) for k,label in enumerate(labels)},
            target_origin=band_response(scores[:,j]),
            target_mass=band_response(attention[:,j,:,0]),
            origin_mass=band_response(attention[:,j,:,1]))
        if j:
            nc = 2 if name=="both" else 1
            item["competitor_hits"] = {label:int(((pred[:,k]>=2)&(pred[:,k]<2+nc)).sum())
                                       for k,label in enumerate(labels)}
            item["competitor_mass"] = band_response(attention[:,j,:,2:2+nc].sum(-1))
            item["target_competitor"] = band_response(aligned[:,j,:,0]-aligned[:,j,:,2:2+nc].max(-1))
            item["competitor_logit"] = band_response(aligned[:,j,:,2:2+nc].max(-1))
        result[name] = item
    # Same target and competitor colors in the near and far single-competitor layouts.
    near = aligned[:,2:4].mean(1)
    far = aligned[:,1]
    result["near_minus_far"] = {}
    for key, val in dict(target_competitor=near[:,:,0]-near[:,:,2]-far[:,:,0]+far[:,:,2],
                          competitor_logit=near[:,:,2]-far[:,:,2],
                          target_origin=near[:,:,0]-near[:,:,1]-far[:,:,0]+far[:,:,1],
                          competitor_mass=attention[:,2:4,:,2].mean(1)-attention[:,1,:,2]).items():
        result["near_minus_far"][key] = band_response(val)
    result["all_target_origin"] = band_response(scores.mean(1))
    result["all_hits"] = {label:int((aligned[:,:,k].argmax(-1)==0).sum()) for k,label in enumerate(labels)}
    result["all_competitor"] = band_response((aligned[:,1:4,:,0]-aligned[:,1:4,:,2]).mean(1))
    return result


def factorial(values):
    """Average the counterfactual changes over both receivers or both queries."""
    from experiments.visual_binding.spectral.query_function import SWAPS

    def v(name):
        return values[:,:,1+SWAPS.index(name)]
    first, last = v("first"), v("second")
    whole = last[:,1]-first[:,0]
    query = (last-first).mean(1)
    receiver = ((first+last)[:,1]-(first+last)[:,0])/2
    np.testing.assert_allclose(query+receiver,whole,atol=1e-5)
    outside = v("matched")-v("remove_3_16")
    return dict(by_receiver={key:[paired((v(key)-first)[:,r]) for r in range(2)] for key in SWAPS[2:]},
                specific_by_receiver=[paired(outside[:,r]) for r in range(2)],
                whole=paired(whole), query=paired(query), receiver=paired(receiver),
                native=paired(values[:,1,0]-values[:,0,0]),
                interaction=paired((last-first)[:,1]-(last-first)[:,0]),
                first_query_effect=paired((last-first)[:,0]),
                second_query_effect=paired((last-first)[:,1]),
                contributions={key:paired((v(key)-first).mean(1)) for key in SWAPS[2:]},
                specific=paired((v("matched")-v("remove_3_16")).mean(1)))


def analyze_cross():
    points = np.array([location(i) for i in range(24)])
    maps, logits = [], []
    for i in range(24):
        with np.load(ROOT/f"cross-{i}.npz") as f:
            maps.append(f["maps"])
            ids = [COLORS_LIST.index(c) for c in palette(i+20)[0]]
            logits.append(f["logits"][...,ids])
    maps, logits = np.stack(maps), np.stack(logits)
    out = {}
    for j,factor in enumerate(FACTORS):
        out[factor] = {}
        for radius in (70,84,98):
            stats = moments(maps[:,j],points[:,None,None],radius)
            out[factor][str(radius)] = factorial(stats[factor])
    # Same identities, same colors, same query text. Only the triangle moves.
    for key, value in (("margin", logits[:,3:,...,0]-logits[:,3:,...,2]),
                       ("target",logits[:,3:,...,0]), ("competitor",logits[:,3:,...,2])):
        out[key] = factorial(value.mean(1))
    return out


def spatial_components(grids,axes):
    # Orthogonal projections of the mean position map on a balanced grid.
    grid = grids.astype(float)
    center = grid - grid.mean(1,keepdims=True)
    x,y = XY.T/84
    def project(columns):
        return (columns @ np.linalg.pinv(columns)) @ center
    linear = project(np.c_[x,y])
    square = project(np.c_[x*x-(x*x).mean(),y*y-(y*y).mean()])
    lattice = center.reshape(4,9,9,-1)
    additive = (lattice.mean(1,keepdims=True)+lattice.mean(2,keepdims=True)).reshape(center.shape)
    parts = dict(linear=linear, square=square, remaining_additive=additive-linear-square,
                 interaction=center-additive)
    total = float(np.sum(center**2))
    np.testing.assert_allclose(sum(np.sum(z*z) for z in parts.values()),total)
    return {name:dict(fraction=float(np.sum(z*z)/total),coverage=portion(z,axes)) for name,z in parts.items()}


def dense_summary():
    axes = np.load(ROOT/"basis.npy")
    np.testing.assert_allclose(axes @ axes.T,np.eye(16),atol=1e-5)
    rows, grids = zip(*(dense_one(i,axes) for i in range(4)))
    out = dict(groups=rows, correct=sum(r["correct"] for r in rows),
               position=position_prediction(np.stack(grids)), spatial_components=spatial_components(np.stack(grids),axes))
    out["mean_coverage"] = {k:np.mean([r["coverage"][k] for r in rows],0).tolist()
                            for k in rows[0]["coverage"]}
    out["turn"] = {k:np.mean([r["turn"][k] for r in rows],0).tolist() for k in rows[0]["turn"]}
    out["native84"] = {k:float(np.mean([r["native"]["84"][k] for r in rows])) for k in FACTORS}
    return out


def contrast_transfer(axes):
    """Test the sign of an independent factor contrast on unseen colors and positions."""
    train = (XY%42==0).all(1)
    coeffs = []
    for i in range(4):
        with np.load(ROOT/f"dense-{i}.npz") as data:
            z = (decode(data["q"]) @ axes.T).reshape(81,3,5,16)
        coeffs.append(dict(size=z[:,2]-z[:,0],aspect=z[:,:,1]-z[:,:,2],tilt=z[:,:,3]-z[:,:,4]))
    result = {}
    for name in FACTORS:
        changes = np.stack([r[name] for r in coeffs])
        out = []
        for i in range(4):
            ref = np.delete(changes,i,axis=0)[:,train].mean((0,1,2))
            test = changes[i,~train]
            out.append([float(np.mean((test[...,a:b]@ref[a:b])>0)) for a,b in (*BANDS[:-1],(0,16))])
        result[name] = out
    return result


def export():
    data = collect_cases()
    config = json.loads((ROOT/"interventions.json").read_text())
    assert config["jobs"] == list(COMP+FACTORS) and config["edits"] == ["self",*NAMES]
    assert config["sha256"] == hashlib.sha256((ROOT/"basis.npy").read_bytes()).hexdigest()
    axes = np.load(ROOT/"basis.npy")
    result = dict(dense=dense_summary(),competition=competition_effect(data), footprint=footprint_effect(data),
                  crossover=analyze_cross(), sign_transfer=contrast_transfer(axes),
                  manifest=json.loads((ROOT/"manifest.json").read_text()),
                  interventions=json.loads((ROOT/"interventions.json").read_text()),
                  hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in ROOT.glob("*.npz")})
    result["runtime"] = {k:json.loads((ROOT/f"{k}-{n}.json").read_text())
                         for k,n in (("dense",3),("case",23),("cross",23))}
    DEST.mkdir(parents=True,exist_ok=True)
    (DEST/"metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    return result


def draw(result):
    import matplotlib.pyplot as plt
    from experiments.visual_binding.spectral.query_function import competition, footprint

    fig, ax = plt.subplots(2,5,figsize=(10,4.5),layout="constrained")
    for j,key in enumerate(COMP):
        ax[0,j].imshow(competition(2,key)[0])
        ax[0,j].set_title(["Absent","Far","Same column","Same row","Both"][j])
    for j,(r,key) in enumerate(((18,"round"),(34,"round"),(26,"horizontal"),(26,"vertical"),(26,"down"))):
        ax[1,j].imshow(footprint(22,*location(2),r,key)[0])
        ax[1,j].set_title(["Small","Large","Horizontal","Vertical","Tilt +45°"][j])
    for a in ax.flat:
        a.set_axis_off()
    fig.savefig(DEST/"stimuli.png",dpi=150)
    plt.close(fig)

    fig, (ax, right) = plt.subplots(1,2,figsize=(11,4.4),layout="constrained")
    factors = ["x","y","size","aspect","tilt"]
    energy = np.array([result["dense"]["mean_coverage"][k] for k in factors])
    ax.imshow(energy, cmap="Blues", vmin=0,vmax=.6,aspect="auto")
    ax.set_xticks(range(5),["1–2","3–4","5–8","9–16",">16"])
    ax.set_yticks(range(5),["X step","Y step","Size","H vs V","±45°"])
    for i,j in np.ndindex(energy.shape):
        ax.text(j,i,f"{energy[i,j]:.1%}",va="center",ha="center",
                color="white" if energy[i,j]>.34 else "#162e40")
    ax.set_xlabel("Components of archived position increments")
    ax.set_title("A    Share of squared Q change",loc="left",weight="bold")
    c = result["competition"]
    for k,color,offset,label in [("all_target_origin","#145a73",-.11,"Target vs origin"),
                                   ("all_competitor","#b54d28",.11,"Target vs single competitor")]:
        value,lo,hi = np.array(c[k]["specific"]).T
        right.errorbar(value,np.arange(5)+offset,xerr=np.stack([value-lo,hi-value]),fmt="o",
                       capsize=3,color=color,label=label)
    right.axvline(0,color="#8d969c",lw=1)
    right.set_yticks(range(5),["1–2","3–4","5–8","9–16",">16"])
    right.set_ylim(5.6,-.6)
    right.set_xlabel("Margin loss beyond matched control (logits)")
    right.set_title("B    Removing each band from the full edit",loc="left",weight="bold")
    right.legend(loc="lower left",frameon=False,fontsize=9)
    for a in (ax,right):
        a.spines[["top","right","left"]].set_visible(False)
        a.tick_params(length=0,pad=6)
    fig.savefig(DEST/"bands.png",dpi=160)
    plt.close(fig)


    fig, panels = plt.subplots(1,3,figsize=(11,3.5),layout="constrained")
    for ax,name,title in zip(panels,FACTORS,("Radius of attention (px)","Horizontal vs vertical","Tilt (+45° vs −45°)")):
        m = result["crossover"][name]["84"]
        for i,(key,color) in enumerate(zip(("whole","receiver","query"),("#495767","#145a73","#b54d28"))):
            v,lo,hi = m[key]
            ax.bar(i,v,width=.62,color=color)
            ax.errorbar(i,v,yerr=[[v-lo],[hi-v]],color="#27394c",capsize=4)
        ax.axhline(0,color="#89969c",lw=.8)
        ax.set_xticks(range(3),["Joint","Receiver","Query"])
        ax.set_title(title,loc="left",weight="bold",fontsize=11)
        ax.spines[["top","right"]].set_visible(False)
    fig.savefig(DEST/"crossover.png",dpi=160)
    plt.close(fig)


    m = result["crossover"]["margin"]
    fig, ax = plt.subplots(figsize=(8.5,4.1),layout="constrained")
    y = np.arange(6)
    for i, color, name in ((0, "#b54d28","Far receiver"),(1,"#145a73","Near receiver")):
        full = m["first_query_effect" if i==0 else "second_query_effect"]
        v,lo,hi = np.array([full, *[m["by_receiver"][k][i] for k in
             ("rank2","only_3_16","rank16","remove_3_16","matched")]]).T
        ax.errorbar(v,y+(i-.5)*.27,xerr=np.stack([v-lo,hi-v]),fmt="o",capsize=3,color=color,label=name)
    ax.set_yticks(y,["Full change","1–2 only","3–16 only","1–16 only","Remove 3–16","Matched removal"])
    ax.invert_yaxis()
    ax.axvline(0,color="#8d969c",lw=1)
    ax.set_xlabel("Change in target minus competitor score (logits)")
    ax.spines[["top","right","left"]].set_visible(False)
    ax.legend(ncol=2,frameon=False,loc="upper center",bbox_to_anchor=(.5,1.16))
    fig.savefig(DEST/"competition.png",dpi=160)
    plt.close(fig)


if __name__=="__main__":
    draw(export())
