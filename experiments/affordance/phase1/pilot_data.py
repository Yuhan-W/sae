"""Read the locked primary and supplemental pilot archives, with separate panel access."""
from __future__ import annotations
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from collections import Counter
import math
import numpy as np
import phase1_inputs as q
import phase1_capture as c
import phase1_data as old
import pilot_inputs as p
from pilot_inputs import BASE,PILOT,CAPTURE,read_json,digest,file_hash,require,VIEWS,LEVELS
SITE="image_mean_6"
PREFLIGHT="b4e4a166bbd49323d0cad4752e007fff3be1736dfc64d1e3276a2e8054351f90"
DIAGNOSTICS="12f6ac77e6543d02b193749ac000b8f19c6f2d201f8f974cb2f69dca84c3e045"
DIRECTIONS=old.DIRECTIONS
FAMILY=old.FAMILIES
PRIORS={"radial_to_arm":np.array([.01,1.,.01]),"arm_to_radial":np.array([.1,.01,.1])}
def scripts():
    return {name:file_hash(BASE/name) for name in ("pilot_inputs.py","pilot_audit.py","pilot_capture.py","pilot.sbatch","pilot_data.py",
            "pilot_fit.py","pilot_panel.py","pilot-scope.md","phase1_inputs.py","phase1_capture.py","phase1_data.py",
            "phase1_fit.py","phase1_dual.py","phase1_diagnostics.py")}
def inputs():
    cfg,gs,rows,pre=p.verify()
    spec=read_json(CAPTURE/"run.json")
    meta=read_json(CAPTURE/"summary.json")
    smoke=read_json(CAPTURE/"smoke.json")
    run=spec["run_id"]
    require(run==digest(spec["config"])==meta["run_id"],"Pilot config")
    job=meta["job"]
    require(job.isnumeric() and (PILOT/("capture-"+job+".code")).read_text().strip()=="0","Allocation status")
    require(smoke["run_id"]==run and smoke["job"]==job and smoke["counts"]["images"]==4*3*7 and
            smoke["projected"]<=2.9*3600 and smoke["phase1_total"]<=5*3600,"Smoke identity and estimate")
    require(p.spec_file()==BASE/"pilot-scope.md" and file_hash(p.spec_file())==pre["config"]["driver"]["plan"],
            "Scope must be present beside the archived scripts")
    s=spec["config"]
    require(s["preflight"]==file_hash(PILOT/"preflight.json")==PREFLIGHT and s["code"]==file_hash(BASE/"pilot_capture.py")
            and s["launch"]==file_hash(BASE/"pilot.sbatch") and digest(s["config"])==digest(pre["config"])
            and s["source_run"]==read_json(BASE/"captures/run.json")["run_id"],"Code and input lock")
    require(s["decoded"]["program"]==file_hash(BASE/"pilot_audit.py") and
            s["decoded"]["sha256"]==file_hash(PILOT/"p1_pixel_check.json") and
            file_hash(BASE/"fit_v1/diagnostics.json")==DIAGNOSTICS,"Renderer parity and original cue settings")
    require(s["sites"]==list(c.SITES) and s["parity"]["status"]=="exact" and
            meta["parity_prompts"]==48 and meta["groups"]==180 and meta["rows"]==pre["rows"],"Pilot summary")
    require(file_hash(CAPTURE/"index.json")==meta["index"],"Shards digest")
    index=read_json(CAPTURE/"index.json")
    checks={(r["group"],r["view"]):r for r in index["checks"]}
    require(len(checks)==len(index["checks"])==len(index["markers"])==meta["view_shards"]==540 and
            digest(index["markers"])==meta["markers"],"Pilot shard count")
    require(all(r["job"]==job and r["run_id"]==run and r["prior_n"]==0 for r in checks.values()),"Single pilot job")
    total=Counter()
    for check in checks.values():
        total.update(check["counts"])
    require(total==Counter(meta["counts"]) and total["images"]==3780 and total["unequal_across_lengths"]==0
            and sum(r["rows"] for r in checks.values())==total["scheduled_forwards"]+total["blank_cache_hits"]==meta["rows"],
            "Capture statistics")
    return SimpleNamespace(cfg=cfg,gs=gs,rows=rows,pre=pre,run=run,meta=meta,markers=index["markers"],checks=checks)
def level_targets(groups,rows):
    y=np.empty((len(groups),7,3))
    cues=np.zeros((len(groups),7,7))
    design=[]
    for i,g in enumerate(groups):
        design.append([g["cell"],g["replicate"],g["L0"],g["m0"],int(g["disagree"])])
        for j,name in enumerate(LEVELS):
            for v in VIEWS:
                s=rows[v,g["group_id"],name]["labels"]
                bx,by=s["button"]
                px,py=s["pin"]
                L,d=s["L"],s["d"]
                require(math.isclose(d,math.dist((bx,by),(px,py)),rel_tol=0,abs_tol=1.e-9) and
                        L-d==s["m"] and (s["m"]>=0)==s["reach"] and bx!=px and
                        (bx>px)==(s["relative_side"]=="Right"),"Geometry")
                z=np.array([L-d,bx-224,1 if bx>px else -1])
                if v=="original":
                    y[i,j]=z
                    cues[i,j]=[d,L,bx,by,bx-px,by-py,math.dist(s["tip"],s["button"])]
                else:
                    np.testing.assert_allclose(z,y[i,j]*([1,-1,-1] if v=="mirror" else [1,1,1]),rtol=0,atol=1.e-9)
    design=np.asarray(design,dtype=int)
    require(np.all(y[:,:,0]==design[:,3:4]+[0,-16,16,-16,16,0,0]),"Target slot order")
    require(np.all((y[:,:5,1]*y[:,:5,2]<0)==design[:,4:5].astype(bool)),"Disagreement labels")
    return y,cues,design
def subset(archive,block,workers=4):
    require(block in p.BLOCKS,"Pilot block")
    groups=[g for g in archive.gs if g["split"]==block]
    require(len(groups)==60,"Block size")
    y,cues,design=level_targets(groups,archive.rows)
    x=np.empty((3,60,7,3584),dtype=float)
    area=np.empty((60,7,3))
    masks=np.empty((3,60,7,3,256))
    behavior=np.empty((3,60,7,6,2))
    mass=np.empty_like(behavior)
    site=c.SITES.index("image_mean")
    layer=q.LAYERS.index(6)
    def get(task):
        i,v=task
        g=groups[i]
        view=VIEWS[v]
        gid=g["group_id"]
        folder=c.folder(g,view)
        require(file_hash(folder/"complete.json")==archive.markers[gid+"/"+view],"Marker")
        entries=[archive.rows[view,gid,name] for name in LEVELS]
        checks=c.validate_shard(g,view,archive.run,entries,archive.cfg)
        require(checks==archive.checks[gid,view],"Shard join")
        prompts=read_json(folder/"rows.json")
        for j,name in enumerate(LEVELS):
            matches=[r for r in prompts if r["name"]==name]
            require(len(matches)>=12 and len({m["visual_sha256"] for m in matches[:12]})==1,"Visual parity")
            for k,m in enumerate(matches):
                aligned=old.recompute_score(m)
                if k<12:
                    require((m["judgment"],m["template"])==q.TEMPLATES[k//2] and m["order"]==q.ORDERS[k%2],
                            "Answer order")
                    behavior[v,i,j,k//2,k%2]=aligned
                    mass[v,i,j,k//2,k%2]=m["candidate_mass"]
            if v==0:
                for a,obj in enumerate(q.OBJECTS):
                    mask=entries[j]["masks"][obj]
                    image=q.read_png(p.NEW,mask["path"],mask["sha256"],"L")
                    area[i,j,a]=np.asarray(image,dtype=float).sum()/255.
                    masks[v,i,j,a]=q.coverage(image)
        with np.load(folder/"features.npz",allow_pickle=False) as data:
            require(set(data.files)=={"visual","final","word","masks"} and
                    checks["shapes"]["word"]==checks["shapes"]["final"]==[7,12,3,3584],"Pilot layout")
            visual=data["visual"]
            require(visual.shape==(7,3,7,3584) and np.isfinite(visual).all(),"Pilot visual data")
            x[v,i]=visual[:,layer,site]
            if v==0:
                np.testing.assert_array_equal(masks[0,i],data["masks"])
            else:
                masks[v,i]=data["masks"]
        return len(prompts)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        counts=list(pool.map(get,[(g,v) for g in range(60) for v in range(3)]))
    require(np.isfinite(behavior).all() and np.isfinite(mass).all(),"Behavior")
    require(np.array_equal(masks[2],masks[0]) and
            np.array_equal(masks[1].reshape(60,7,3,16,16),masks[0].reshape(60,7,3,16,16)[...,::-1]),"Control masks")
    require(sum(counts)==sum(archive.pre["counts"][block+"/"+v] for v in VIEWS),"Block scoring rows")
    return SimpleNamespace(x=x,y=y,cues=cues,area=area,design=design,behavior=behavior,mass=mass,
                     ids=[g["group_id"] for g in groups],rows=sum(counts))
def primary():
    # Must precede redirecting the new-process view reader to pilot data.
    require(q.SOURCE==p.OLD and c.RUNTIME_DIR==BASE/"captures","Start a fresh fitting process")
    original=old.Archive(5)
    require(not original.vary,"One visual layout")
    def part(ids):
        return SimpleNamespace(x=original.features("image_mean",6)[:,ids,: ,0,0].astype(float),
              y=original.Y[0,ids].copy(),design=original.design[ids].copy(),cues=original.cues[ids].copy(),
              area=original.area[0,ids].copy(),ids=original.ids[ids])
    return part(slice(0,60)),part(slice(60,None))
def combine(a,b):
    require(not set(a.ids)&set(b.ids),"Training overlap")
    return SimpleNamespace(x=np.concatenate([a.x,b.x],axis=1),y=np.concatenate([a.y,b.y]),
              cues=np.concatenate([a.cues,b.cues]),area=np.concatenate([a.area,b.area]),
              design=np.concatenate([a.design,b.design]),ids=a.ids+b.ids)
