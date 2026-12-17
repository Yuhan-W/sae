"""CPU summaries of the complete Q4 polar diagnostic. No fitting or outcome-based selection."""
from __future__ import annotations

import csv
import io
import json
import sys
import zipfile

import numpy as np

import polar_design as design
import polar_capture as run
import polar_export as verified
import polar_metrics as stats
from polar_design import HERE, SEEDS, NAMES, require, digest, file_hash

STATS = "q4_polar480_tables_20261217_v1.zip"
MAIN = run.KEYS[0]


def write_csv(path, records):
    fields = list(dict.fromkeys(k for row in records for k in row))
    require(fields and records, "Empty table")
    with path.open("x", encoding="utf8",newline="") as f:
        output = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        output.writeheader()
        output.writerows(records)


def sampled(g):
    scene = design.positions(g,g["phi"])
    design.validate(g,scene)
    base = scene["reference"]
    row = dict(g, x_offset=g["offset"][0], y_offset=g["offset"][1], reference_degrees=base["beta"],
               separation=base["separation"], delta_rotation=scene["rotation"]["separation"]-base["separation"])
    del row["offset"]
    if g["panel"]=="A":
        row.update(delta_button=scene["wide"]["separation"]-base["separation"],
                   delta_arm=scene["turn_arm"]["separation"]-base["separation"])
        for k in ("reference","in","out"):
            dest = "wide" if k=="reference" else "wide_"+k
            row["wide_chord_"+k] = float(np.linalg.norm(np.subtract(scene[k]["button"],scene[dest]["button"])))
        row["matched_degrees"] = scene["chord_plus"]["beta"]-base["beta"]
    else:
        for k in ("in","out"):
            target = scene["beta_"+k]
            row["degrees_"+k] = target["beta"]-base["beta"]
            for stage, src, dst in (("before","reference","beta_"+k),("after",k,"joint_"+k)):
                row[f"chord_{stage}_{k}"] = float(np.linalg.norm(np.subtract(scene[src]["button"],scene[dst]["button"])))
    return row


def stratifiers(meta):
    fields = ["L","m","sx","sy","rot","inner_width","button_fill","arm_fill","background"]
    if meta[0]["panel"]=="A":
        fields.append("separation_sign")
    else:
        fields.append("dx")
    for field in fields:
        v = np.array([int(np.sign(g["delta_button"])) if field=="separation_sign" else g[field] for g in meta])
        for key in sorted(set(v)):
            yield field,str(key),v==key


def movement_sets(panel):
    base = ["radial","arm"]
    return base + (["wide_radial","wide_arm"] if panel=="A" else ["coupled"])


def move_rows(t,panel,meta,context,keep,margin):
    ms = np.asarray([g["m"] for g in meta])
    cross = (ms[:,None]>=0) != (ms[:,None]+[16,-16]>=0)
    masks = (("crossing",cross),("same_side",~cross))
    for edit in movement_sets(panel):
        for label,sel in masks:
            valid = sel & keep[:,None]
            values = {"change":t[edit],"order":stats.order_accuracy(t[edit])}
            if margin:
                values.update(error=t[edit+"_error"], gain=t[edit+"_gain"])
            for what,a in values.items():
                yield dict(**context, family=edit, region=label, metric=what,
                           unit="ratio" if what in ("gain","order") else "px" if margin else "logit",
                           **stats.describe(a,selected=valid))


def table_set(groups, obs):
    result = {k:[] for k in ("design","all","strata","crossing","clipping","answer","nuisance","groups","levels")}
    def append(k,**row):
        result[k].append(row)

    for panel in SEEDS:
        gs = [g for g in groups if g["panel"]==panel]
        meta = [sampled(g) for g in gs]
        ns = NAMES[panel]
        require(len(gs)==240 and list(obs[panel+"_ids"])==[g["gid"] for g in gs],"Order lock")
        result["design"].extend(meta)
        strata = np.asarray([g["cell"]*4+g["quadrant"] for g in gs])
        subsets = list(stratifiers(meta))
        for feature,level,mask in subsets:
            append("nuisance", panel=panel, field=feature, level=level, scenes=int(mask.sum()))
        raw = obs[panel+"_prediction"][:,:,:,0]
        data = obs[panel+"_scores"]
        score = data[:,:,:,4]
        mass = data[:,:,:,5]
        require(raw.shape==(240,len(ns),4) and score.shape==mass.shape==(240,len(ns),2), "Input dimensions")
        all_rows = np.ones(240,dtype=bool)
        # Levels track the frozen raw outputs and the two separate answer orders.
        for i,g in enumerate(gs):
            src = design.positions(g,g["phi"])
            for j,name in enumerate(ns):
                base = src["reference"] if name=="mirror" else src.get(name)
                append("levels",panel=panel,gid=g["gid"],level=name,truth=base["m"] if base else None,
                       **dict(zip(run.KEYS,raw[i,j].tolist(),strict=True)),
                       forward=score[i,j,0], reverse=score[i,j,1], mean_logit=score[i,j].mean(),
                       forward_mass=mass[i,j,0], reverse_mass=mass[i,j,1])
        for j,name in enumerate(ns):
            for k,method in enumerate(run.KEYS):
                y = raw[:,j,k]
                append("clipping",panel=panel,readout=method,level=name,scenes=len(y),low=int((y < -64).sum()),
                       high=int((y > 64).sum()),clipped=int((np.abs(y)>64).sum()),rate=float((np.abs(y)>64).mean()),
                       minimum=y.min(),maximum=y.max())
            over = score[:,j].mean(axis=1)
            append("answer",panel=panel,level=name,scenes=len(gs),mean_logit=float(over.mean()),
                   mean_forward=float(score[:,j,0].mean()),mean_reverse=float(score[:,j,1].mean()),
                   orders_opposite=int((score[:,j,0]*score[:,j,1]<0).sum()),ties=int((over==0).sum()),
                   positive=int((over>0).sum()),mean_mass=mass[:,j].mean(),min_mass=mass[:,j].min(),
                   q05_mass=np.quantile(mass[:,j],.05))
        signals = []
        for k,method in enumerate(run.KEYS):
            y = raw[:,:,k]
            clean = (np.abs(y[:,:-1])<=64).all(axis=1)
            signals.extend([(method,"clipped",y.clip(-64,64),all_rows,True),
                            (method,"raw",y,all_rows,True),(method,"complete_unclipped",y,clean,True)])
        for k,order in enumerate(("forward","reverse","paired")):
            y = score[:,:,k] if k<2 else score.mean(axis=-1)
            signals.append(("reach_pos_A",order,y,all_rows,False))
        for method,mode,y,keep,margin in signals:
            context=dict(panel=panel,readout=method,mode=mode)
            t = stats.contrasts(panel,y,margin)
            intervals = strata if mode!="complete_unclipped" else None
            result["crossing"].extend(move_rows(t,panel,meta,context,keep,margin))
            for name,z in t.items():
                desc = stats.describe(z[keep],strata=intervals)
                row = dict(**context,metric=name,unit=stats.units(name,margin))
                append("all",**row,**desc)
                if mode in ("clipped","paired"):
                    for feature,label,mask in subsets:
                        append("strata",**row,field=feature,level=label,**stats.describe(z[mask]))
            if mode in ("clipped","paired"):
                for i,g in enumerate(gs):
                    record = dict(**context,gid=g["gid"])
                    for name,z in t.items():
                        record[name] = float(z[i].mean())
                    for name in ("radial","chord","coupled","bearing_component","radial_component"):
                        if name in t:
                            record[name+"_ms"] = float(np.mean(t[name][i]**2))
                    result["groups"].append(record)
    return result



def read_verified(path):
    with zipfile.ZipFile(path) as src:
        require(len(src.namelist())==len(set(src.namelist())) and src.testzip() is None,"Archive CRC")
        audit, checks, meta, summary = (json.loads(src.read(n+".json")) for n in
                                        ("inputs","verification","run","summary"))
        data = src.read("predictions.npz")
        stamp = design.q.sha(src.read("inputs.json"))
        require(design.q.sha(data)==checks["arrays"] and checks["audit"]==stamp==meta["config"]["preregistered"],
                "Archive bindings")
        require(checks["summary"]==design.q.sha(src.read("summary.json")) and
                checks["job"]==meta["config"]["job"]==summary["job"] and
                summary["run_id"]==meta["run_id"]==digest(meta["config"]),"Job identity")
        require(src.read("gpu-"+summary["job"]+".code").strip()==src.read("prepare.code").strip()==b"0","Status")
        require(checks["groups"]==len(audit["groups"])==summary["groups"]==480 and
                summary["total"]==14977 and checks["max_abs"]<1e-9,"Completion")
        require(checks["readouts"]==list(run.KEYS)==meta["config"]["keys"] and
                audit["summary"]["pixels"]==run.LOCAL_PIXELS and audit["summary"]["edge_stats"]==run.LOCAL_EDGES
                and digest(audit["groups"])==design.ROSTER and meta["config"]["weights"]==run.WEIGHT_SHA,
                "Prescore identity")
        for n in ("polar_metrics.py","polar_tables.py","polar_export.py","polar_capture.py","protocol.md"):
            require(file_hash(HERE/n)==audit["sources"][n], "Source drift")
    with np.load(io.BytesIO(data),allow_pickle=False) as z:
        obs = {k:z[k] for k in z.files}
    return audit["groups"], obs, summary


def save_tables(groups, obs, folder):
    table = table_set(groups,obs)
    folder.mkdir(exist_ok=False)
    counts = {}
    for label,rows in table.items():
        path = folder/(label+".csv")
        write_csv(path,rows)
        counts[label] = dict(rows=len(rows),sha=file_hash(path))
    primary = [r for r in table["all"] if r["readout"]==MAIN and r["mode"]=="clipped" and r["metric"]==
               ("matched_ms_difference" if r["panel"]=="A" else "coupled_mse_difference")]
    require(len(primary)==2 and all(r["scenes"]==240 for r in primary),"Primary rows")
    return counts,primary


def main(path, output):
    groups,obs,summary = read_verified(path)
    counts,primary = save_tables(groups,obs,output)
    info = dict(source=file_hash(path), job=summary["job"], tables=counts, primary=primary,
                scripts={key:file_hash(HERE/key) for key in ("polar_metrics.py","polar_tables.py","polar_export.py")})
    with zipfile.ZipFile(output.parent/STATS,"x",compression=zipfile.ZIP_DEFLATED) as dest:
        for name in counts:
            dest.write(output/(name+".csv"),name+".csv")
        dest.writestr("tables.json",json.dumps(info,sort_keys=True,indent=2,allow_nan=False)+"\n")
    print("TABLES VERIFIED",len(counts),file_hash(output.parent/STATS), flush=True)


if __name__=="__main__":
    require(sys.argv[1:]==["analyze"], "Explicit CPU analysis mode")
    main(HERE/verified.BUNDLE,HERE/"tables")
