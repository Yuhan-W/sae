"""Isolated prospective Phase 1 training-size diagnostic. No official evaluation split."""
from __future__ import annotations
import sys,time,os,math
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
import numpy as np
import phase1_inputs as q
import phase1_capture as c
from phase1_inputs import BASE,LEVELS,VIEWS,file_hash,digest,require,read_json,exact,ds
from experiments.visual_binding.common import complete_shard

PILOT=BASE/"pilot180"
NEW=PILOT/"stimuli"
CAPTURE=PILOT/"captures"
OLD=q.ROOT/"data/affordance/v1"
SPECS={"addtrain":(2026121701,4),"panela":(2026121702,4),"panelb":(2026121703,4)}
BLOCKS=tuple(SPECS)
ROSTER="e92f04980ac3e6e80f19b852bf7e985287f3303c00d64b9ae9203f3528a384e3"
SMOKE=("addtrain_c00_r0","addtrain_c02_r1","addtrain_c04_r2","addtrain_c14_r3")
FROZEN={"phase1_inputs.py":"7234b8dd6b6a5cbe1c9806a469572248a43060000def5727bb8a7e8a5427e893",
        "phase1_capture.py":"05cf53003c3d3ea9ced32f09c07247787595476427cba10b8c542ceadff90993",
        "input_id.json":"bbe11b4dae3c118a0c7ccdeae1a2dbe6bebf24a3f7ceb99efe74be9b3980de76",
        "tokens.json":"912f3fd452e5cd0a719b3c42ba426a1f3bfe8c414847779fc003eb8b1b2b2ff3",
        "captures/run.json":"4f194528f6bf9c8bbccfda0aedc2521943409bfdd2ca949ca5cca62102882394",
        "captures/summary.json":"53206d1d4b9a061cb9d4b47616e1cdcee1da36216847fb55c9f5a58be646a0d6",
        "fit_v1/results.json":"4dd191aa8b4bc80933ce44131d55f5cfe510a856962c60d9fbcf0081b980a20b",
        "fit_v1/selected_dev.npz":"95484bed7302c21d759d159e72ebfa47401d34318da8dc4254cb9bd1e0f62529",
        "fit_v1/image_mean_6/fit.npz":"d1f9a098e29c587b6686be5934478836530747532a06485d5bc87196437dcb2a"}
def spec_file():
    path=BASE/"pilot-scope.md"
    return path if path.exists() else BASE.parents[1]/"pilot-scope.md"
@contextmanager
def generated_blocks():
    # In this process only. No official seed or path can be requested by generate.
    old=ds.SPLITS
    require(all(name not in old for name in BLOCKS),"Reserved split name")
    try:
        ds.SPLITS=dict(SPECS)
        yield
    finally:
        ds.SPLITS=old
def pin():
    q.source_hashes()
    require(all(file_hash(BASE/k)==h for k,h in FROZEN.items()),"Primary files changed")
    require(PILOT.resolve().parent==BASE.resolve() and not PILOT.is_symlink(),"Independent output path")
    require(read_json(BASE/"fit_v1/results.json")["selected"]=="image_mean_6","Frozen site")
def bind():
    # The two source modules are unchanged. Redirect their in-memory view readers for this process only.
    q.SOURCE=NEW
    q.SPLITS=BLOCKS
    q.CONTROLS=PILOT/"controls"
    c.RUNTIME_DIR=CAPTURE
def key(spec):
    return (int(spec["L"]),int(spec["d"]),*spec["pin"],*(round(v,7) for v in spec["button"]),
            int(spec["phi"])%360,spec["inner_width"],spec["button_fill"],spec["arm_fill"],spec["background"])
def validate_groups(groups):
    require(len(groups)==180,"Pilot count")
    old=ds.load_dataset(OLD,verify_images=False)
    require(old["dataset_id"]==q.DATASET,"Original public geometry metadata")
    keys={key(x) for g in old["groups"] for x in g["images"].values()}
    ids=set()
    roster=[]
    for i,g in enumerate(groups):
        block=BLOCKS[i//60]
        cell,r=divmod(i%60,4)
        gid=f"{block}_c{cell:02d}_r{r}"
        require((g["split"],g["cell"],g["replicate"],g["group_id"],int(g["disagree"]))==
                (block,cell,r,gid,r%2),"Locked pilot order")
        require((g["L0"],g["m0"])==ds.CELLS[cell] and len(g["images"])==11,"Cell targets")
        v=[g["images"][k] for k in LEVELS]
        require([e["m"]-g["m0"] for e in v]==[0,-16,16,-16,16,0,0],"Margin ordering")
        require(all(bool(e["half_disagrees"])==bool(r%2) for e in v[:5]),"Disagreement")
        for x in g["images"].values():
            stamp=key(x)
            require(stamp not in keys,"Duplicate rendered geometry")
            keys.add(stamp)
        ids.add(gid)
        # Integer-valued identifiers exclude platform-dependent tip rounding.
        roster.append([gid,g["L0"],g["m0"],g["offset"],g["sx"],g["sy"],g["phi"],g["rot_sign"],
                       g["inner_width"],g["button_fill"],g["arm_fill"],g["background"],
                       g.get("ordinary_bearing"),g.get("disagree_dx")])
    require(len(ids)==180,"Repeated group IDs")
    for i in range(0,180,4):
        z=groups[i:i+4]
        for r in (0,1):
            require(z[r]["sx"]==-z[r+2]["sx"] and z[r]["inner_width"]!=z[r+2]["inner_width"],"Mirrored assignment")
    return digest(roster)
def planned():
    q.source_hashes()
    with generated_blocks():
        groups=[g for name in BLOCKS for g in ds.plan_groups(name)]
    stamp=validate_groups(groups)
    require(stamp==ROSTER,"Locked sampling plan")
    return groups,stamp
def driver():
    return dict(source=file_hash(__file__),plan=file_hash(spec_file()),protocol=file_hash(q.__file__),
                capture=file_hash(c.__file__),seeds=SPECS,old_dataset=q.DATASET,tokens=FROZEN["tokens.json"])
def config(man,stamp):
    return dict(schema="q4_p1_180_v1",dataset=man["dataset_id"],roster=stamp,driver=driver(),
                model=q.MODEL,rev=q.REV,processor=q.PROCESSOR,seed=q.SEED,layers=q.LAYERS,
                levels=LEVELS,views=VIEWS,templates=q.TEMPLATES,orders=q.ORDERS,
                mirror="reversed columns",blank="background pixels with source masks")
def source(verify):
    man=ds.load_dataset(NEW,verify_images=verify)
    cfg,groups=man["config"],man["groups"]
    require(cfg["splits"]==list(BLOCKS) and digest(cfg["split_specs"])==digest(SPECS) and
            cfg["generator_sha256"]==q.PINNED["affordance/dataset"],"Generated split identity")
    stamp=validate_groups(groups)
    expected,roster=planned()
    require(stamp==roster,"Sampler reproducibility")
    for g,w in zip(groups,expected,strict=True):
        f=ds._frozen_group(g)
        require(all(digest(f[k])==digest(w[k]) for k in w if k not in {"edits","hybrids"}),"Geometry mismatch")
    return cfg,groups,config(man,stamp)
def path(split,v):
    require(split in BLOCKS and v in VIEWS,"Pilot only")
    return (PILOT/"inputs"/split if v=="original" else q.CONTROLS/v/split)/"manifest.json"
def generate():
    pin()
    q.checks()
    gs,stamp=planned()
    print("PLANNED",stamp,flush=True)
    require(not (PILOT/"preflight.json").exists(),"Preserve completed preparation")
    with generated_blocks():
        ds.generate(NEW,splits=BLOCKS)
    cfg,groups,meta=source(True)
    bind()
    for split in BLOCKS:
        with ThreadPoolExecutor(max_workers=5) as pool:
            made=list(pool.map(q.build_group,[g for g in groups if g["split"]==split]))
        for v in VIEWS:
            rows=[item for record in made for item in record[v]]
            exact(path(split,v),dict(config=meta,split=split,view=v,entries=rows))
        print("PREPARED",split,flush=True)
    _,_,_,preflight=verify(prepare=True)
    print("PREPARED ALL",preflight["rows"],file_hash(PILOT/"preflight.json"),flush=True)
def verify(prepare=False):
    pin()
    bind()
    cfg,groups,meta=source(False)
    tokens=read_json(BASE/"tokens.json")
    require(tokens["processor"]==q.PROCESSOR,"Processor ID")
    allowed={tuple(p[:4]) for p in tokens["prompts"]}
    require(len(allowed)==58 and all(len(v)==1 for v in tokens["candidates"].values()),"Prompt vocabulary")
    expected=set(); rows={};counts={};hashes={};unique=set()
    old_images={x["image_sha256"] for g in ds.load_dataset(OLD,False)["groups"] if g["split"] in ("train","dev")
                for x in g["images"].values()}
    old_mirrors={r["image_sha256"] for sp in ("train","dev") for r in
                 read_json(BASE/"data/affordance/controls_v1/mirror"/sp/"manifest.json")["entries"]}
    unique.update(old_images|old_mirrors)
    for split in BLOCKS:
        for v in VIEWS:
            name=f"{split}/{v}"
            p=path(split,v)
            source_data=read_json(p)
            require(digest(source_data["config"])==digest(meta) and source_data["split"]==split
                    and source_data["view"]==v,"Wrong view")
            hashes[name]=file_hash(p)
            target=[(g,k) for g in groups if g["split"]==split for k in LEVELS]
            total=0
            for row,(g,k) in zip(source_data["entries"],target,strict=True):
                label=g["images"][k]
                gid=g["group_id"]
                require((row["group_id"],row["split"],row["view"],row["name"])==(gid,split,v,k),"Scene key")
                require(digest(row["labels"])==digest(q.transformed(label,v)) and row["source_sha256"]==label["image_sha256"]
                      and row["source_masks"]=={nm:h["sha256"] for nm,h in label["masks"].items()},"Source labels")
                if v=="original":
                    require(row["image_sha256"]==label["image_sha256"] and row["masks"]==label["masks"],"Original bytes")
                if v!="blank":
                    require(row["image_sha256"] not in unique,"Repeated original or reflected image")
                    unique.add(row["image_sha256"])
                if prepare:
                    q.read_view(row)
                ps=q.prompts(row,cfg)
                expected.update(ps)
                total+=len(ps)
                rows[v,gid,k]=row
            counts[name]=total
    require(expected==allowed and len(rows)==3780 and len(hashes)==9,"Pilot completeness")
    for sp in BLOCKS:
        require(len({counts[f"{sp}/{v}"] for v in VIEWS})==1,"Eligibility mismatch")
    out=dict(config=meta,hashes=hashes,views=len(rows),groups=len(groups),counts=counts,rows=sum(counts.values()),
             prompts=len(expected),source=file_hash(NEW/"manifest.json"),frozen=FROZEN)
    if prepare:
        exact(PILOT/"preflight.json",out)
    require(digest(out)==digest(read_json(PILOT/"preflight.json")),"CPU binding")
    return cfg,groups,rows,out
if __name__=="__main__":
    require(len(sys.argv)==2 and sys.argv[1] in ("plan","generate"),"Explicit mode")
    if sys.argv[1]=="plan":
        print("ROSTER",planned()[1])
    else:
        generate()
